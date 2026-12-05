
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

# Same source modules used by the original V10 trainer; do not edit either.
from st_bi_attention_v10 import (
    V10Config, V10LossConfig, STBiAttentionV10, v10_training_loss,
)
from train_st_bi_attention_v10_bf16_v1 import certify_data, hash_file, seed_all

SCHEMA = 'V10_CAUSAL_TRAIN_ONLY_ROUTE_MEMORY_V1'
DATA_DEFAULT = Path('data/processed/passenger/TAKT_M_V10_causal_120in_20out_assembled_v1')
ROUTE_DEFAULT = Path('data/processed/passenger/TAKT_M_V10_causal_route_memory_v1')
OUT_DEFAULT = Path('results/passenger/st_bi_attention_v10_route_aware_causal_seed42_v1')
BASELINE_DEFAULT = Path('results/passenger/st_bi_attention_v10_bf16_causal_seed42_v1')
TRAINER_SOURCE = Path(__file__).resolve()
MODEL_SOURCE = Path(__file__).with_name('st_bi_attention_v10.py')
BASE_TRAINER_SOURCE = Path(__file__).with_name('train_st_bi_attention_v10_bf16_v1.py')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    p = path.with_name(path.name + '.tmp')
    p.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + '\n', encoding='utf-8')
    os.replace(p, path)


def atomic_save(path: Path, obj: dict) -> None:
    p = path.with_name(path.name + '.tmp')
    torch.save(obj, p)
    os.replace(p, path)


def parse_utc_ns(series: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(series, utc=True, errors='raise')
    if dt.isna().any():
        raise ValueError('Missing reference/query timestamp')
    return dt.astype('int64').to_numpy()


def baseline_match(args):
    """Fail on training-setting mismatch, so only route input changes."""
    baseline_file = args.baseline_run / 'run_metadata.json'
    if not baseline_file.is_file():
        raise FileNotFoundError(f'Original V10 run metadata missing: {baseline_file}')
    baseline = json.loads(baseline_file.read_text(encoding='utf-8'))
    if baseline.get('data_manifest_sha256') != sha256(args.dataset / 'manifest.json'):
        raise ValueError('Original V10 baseline uses different dataset manifest')
    if baseline.get('model_source_sha256') != sha256(MODEL_SOURCE):
        raise ValueError('Original V10 baseline uses different model implementation')
    actual = baseline.get('training_config', {})
    needed = {
        'seed': args.seed, 'epochs': args.epochs, 'patience': args.patience,
        'batch_size': args.batch_size, 'lr': args.lr,
        'weight_decay': args.weight_decay, 'dim': args.dim,
        'modes': args.modes, 'encoder_layers': args.encoder_layers,
        'dropout': args.dropout, 'fde_weight': args.fde_weight,
    }
    differences = []
    for key, value in needed.items():
        if key not in actual or actual[key] != value:
            differences.append(f'{key}: route={value!r}, original={actual.get(key, "<missing>")!r}')
    if differences:
        raise ValueError('V10 baseline hyperparameter mismatch. Align arguments with original run:\n' + '\n'.join(differences))
    expected_cfg = asdict(V10Config(d_model=args.dim, encoder_layers=args.encoder_layers,
                                    modes=args.modes, dropout=args.dropout))
    if baseline.get('model_config') != expected_cfg:
        raise ValueError('V10 original model_config mismatches the requested architecture')
    expected_loss = asdict(V10LossConfig(fde_weight=args.fde_weight))
    if baseline.get('loss_config') != expected_loss:
        raise ValueError('V10 original loss_config differs; refusing untracked variation')
    print('Baseline V10 model, loss, schedule and hyperparameters: EXACT MATCH')
    return baseline


def verify_route_memory(args, sets):
    manifest_path = args.route / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema') != SCHEMA or manifest.get('training_only_retrieval_library') is not True:
        raise ValueError('Unexpected or non-train-only route-memory schema')
    if manifest.get('validation_labels_read') is not False or manifest.get('test_partition_accessed') is not False:
        raise ValueError('Route builder provenance failed validation/test isolation')
    if manifest.get('no_same_mmsi_train') is not True:
        raise ValueError('Training query same-vessel exclusion is not certified')
    if manifest.get('causal_availability_condition') != 'reference TARGET_SOURCE_LAST_TS <= query HISTORY_END':
        raise ValueError('Expected causal availability rule not recorded')
    if manifest.get('dataset_resolved') != str(args.dataset.resolve()):
        raise ValueError('Route-memory dataset path mismatch')
    for name, digest in manifest.get('input_sha256', {}).items():
        if sha256(args.dataset / name) != digest:
            raise ValueError(f'Changed route source dataset: {name}')
    expected_inputs = {'X_train.npy', 'X_val.npy', 'Y_train.npy',
                       'metadata_train.csv', 'metadata_val.csv'}
    if not expected_inputs.issubset(manifest.get('input_sha256', {})):
        raise ValueError('Incomplete source hashes in route manifest')
    expected_files = set()
    for role in ('train', 'val'):
        expected_files.update({f'route_prior_{role}_m.npy', f'route_valid_{role}.npy',
                               f'reference_indices_{role}.npy'})
    if not expected_files.issubset(manifest.get('output_sha256', {})):
        raise ValueError('Incomplete output route hashes')
    print('Verifying route-memory SHA256 hashes ...', flush=True)
    for name, digest in manifest['output_sha256'].items():
        if sha256(args.route / name) != digest:
            raise ValueError(f'Changed route-memory output: {name}')

    train_meta = sets['train']['metadata']
    train_mmsi = train_meta['MMSI'].astype(str).to_numpy()
    ref_time_ns = parse_utc_ns(train_meta['TARGET_SOURCE_LAST_TS'])
    if manifest['total_counts'] != {r:len(sets[r]['X']) for r in ('train','val')}:
        raise ValueError('Route memory dataset length mismatch')
    route_arrays = {}
    for role in ('train','val'):
        n = len(sets[role]['X'])
        R = np.load(args.route / f'route_prior_{role}_m.npy', mmap_mode='r', allow_pickle=False)
        raw_valid = np.load(args.route / f'route_valid_{role}.npy', mmap_mode='r', allow_pickle=False)
        refs = np.load(args.route / f'reference_indices_{role}.npy', mmap_mode='r', allow_pickle=False)
        if R.shape != (n, 20, 2) or raw_valid.shape != (n,) or raw_valid.dtype != np.bool_:
            raise ValueError(f'{role}: invalid route prior or validity shape/dtype')
        k = int(manifest['selected_neighbors'])
        if refs.shape != (n, k):
            raise ValueError(f'{role}: unexpected reference index shape')
        if not np.isfinite(R).all() or np.any(R[~raw_valid] != 0) or np.any(refs[~raw_valid] != -1):
            raise ValueError(f'{role}: invalid/infinite route priors')
        if int(raw_valid.sum()) != manifest['valid_counts'][role]:
            raise ValueError(f'{role}: valid count differs from route manifest')
        ii = np.flatnonzero(raw_valid)
        selected = np.asarray(refs[ii], dtype=np.int64)
        if selected.size:
            if np.any(selected < 0) or np.any(selected >= len(train_mmsi)):
                raise ValueError(f'{role}: out-of-range references')
            query_time_ns = parse_utc_ns(sets[role]['metadata']['HISTORY_END'])
            if np.any(ref_time_ns[selected] > query_time_ns[ii, None]):
                raise ValueError(f'{role}: route reference after query origin')
            query_mmsi = sets[role]['metadata']['MMSI'].astype(str).to_numpy()
            if role == 'train' and np.any(train_mmsi[selected] == query_mmsi[ii, None]):
                raise ValueError('Training route retrieves own vessel')
            if role == 'val' and set(train_mmsi) & set(query_mmsi):
                raise ValueError('Validation/query vessels not disjoint from route library')
        route_arrays[role] = {'prior': R, 'raw_valid': raw_valid}
        print(f'ROUTE {role.upper()}: {int(raw_valid.sum()):,}/{n:,} retrieved; all references causal and vessel-disjoint', flush=True)
    return manifest, route_arrays


def eligible_mask(X, route, raw_valid, speed_min, forward_cos_min, endpoint_min):
    """No future labels: current observed speed/heading and retrieved route only."""
    sog = np.asarray(X[:, -1, 2], dtype=np.float64)
    direction = np.asarray(X[:, -1, 3:5], dtype=np.float64)
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
    endpoint = np.asarray(route[:, -1, :], dtype=np.float64)
    length = np.linalg.norm(endpoint, axis=1)
    cosine = (endpoint*direction).sum(axis=1) / np.maximum(length, 1e-12)
    mask = np.asarray(raw_valid, dtype=bool) & (sog >= speed_min) & (cosine >= forward_cos_min) & (length >= endpoint_min)
    return mask


class RouteWindowDataset(Dataset):
    def __init__(self, arrays, route, valid):
        self.X, self.Y, self.Q = arrays['X'], arrays['Y'], arrays['Q']
        self.R = route
        self.valid = valid
        assert len(self.X) == len(self.R) == len(self.valid)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        x = np.asarray(self.X[index], dtype=np.float32)
        y = np.asarray(self.Y[index], dtype=np.float32)
        r = np.asarray(self.R[index], dtype=np.float32)
        if self.Q is None:
            q = np.ones((120,), dtype=np.float32)
        else:
            q = np.asarray(self.Q[index], dtype=np.float32)
        if not all(np.isfinite(a).all() for a in (x, y, r, q)):
            raise ValueError(f'Invalid route-model input at row {index}')
        if (q < 0).any() or (q > 1).any():
            raise ValueError('Quality vector out of range')
        if not self.valid[index]:
            r = np.zeros((20, 2), dtype=np.float32)
        return (torch.from_numpy(x.copy()), torch.from_numpy(y.copy()),
                torch.from_numpy(q.copy()), torch.from_numpy(r.copy()),
                torch.tensor(bool(self.valid[index]), dtype=torch.bool))


def make_loader(data, R, eligible, batch, shuffle, seed, device):
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(RouteWindowDataset(data, R, eligible),
                        batch_size=batch, shuffle=shuffle, num_workers=0,
                        pin_memory=(device.type=='cuda'), generator=generator)
    return loader, generator


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total = 0
    distance_sum = distance_sq_sum = final_sum = mae_coordinate_sum = 0.0
    for x, y, q, route, valid in loader:
        x, y, q, route, valid = (z.to(device, non_blocking=True) for z in (x, y, q, route, valid))
        pred = model(x, quality=q, route_prior_m=route, route_valid=valid)['prediction_m']
        diff = pred - y
        dd2 = diff.square().sum(-1)
        d = dd2.sqrt()
        total += len(x)
        distance_sum += d.sum().item()
        distance_sq_sum += dd2.sum().item()
        final_sum += d[:, -1].sum().item()
        mae_coordinate_sum += diff.abs().sum().item()
    if total == 0:
        raise ValueError('Empty validation split')
    h = model.cfg.horizon
    return {'windows': total, 'ADE_m': distance_sum/(total*h),
            'FDE_m': final_sum/total,
            'RMSE_m': (distance_sq_sum/(total*h))**0.5,
            'MAE_coordinate_m': mae_coordinate_sum/(total*h*2),
            'prediction_policy': 'top_probability_mode_not_oracle'}


def collect_rng(loader_generator):
    npstate = np.random.get_state()
    return {'python': random.getstate(),
            'numpy': [npstate[0], npstate[1].tolist(), int(npstate[2]),
                      int(npstate[3]), float(npstate[4])],
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'train_loader': loader_generator.get_state()}


def restore_rng(states, generator):
    random.setstate(states['python'])
    nps = states['numpy']
    np.random.set_state((nps[0], np.asarray(nps[1], dtype=np.uint32),
                         int(nps[2]), int(nps[3]), float(nps[4])))
    torch.set_rng_state(states['torch'].cpu())
    if torch.cuda.is_available() and states['cuda']:
        torch.cuda.set_rng_state_all([z.cpu() for z in states['cuda']])
    generator.set_state(states['train_loader'].cpu())


def write_history(path, history):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch','train_loss','val_ADE_m','val_FDE_m',
                                               'val_RMSE_m','val_MAE_coordinate_m','lr',
                                               'train_route_eligible','val_route_eligible'])
        writer.writeheader()
        writer.writerows(history)
    os.replace(tmp, path)


def preflight(args, sets, route_arrays, mask, cfg, loss_cfg, device):
    model = STBiAttentionV10(cfg).to(device)
    train_data = RouteWindowDataset(sets['train'], route_arrays['train']['prior'], mask['train'])
    eligible = np.flatnonzero(mask['train'])
    ineligible = np.flatnonzero(~mask['train'])
    indices = []
    if len(eligible):
        indices.append(int(eligible[0]))
    if len(ineligible):
        indices.append(int(ineligible[0]))
    if not indices:
        raise ValueError('No train data for preflight')
    examples = [train_data[i] for i in indices]
    x, y, q, route, valid = [torch.stack([row[i] for row in examples]).to(device)
                             for i in range(5)]
    model.train()
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
        output = model(x, quality=q, route_prior_m=route, route_valid=valid)
        loss = v10_training_loss(output, y, loss_cfg)['loss']
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('Preflight loss nonfinite')
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if not torch.isfinite(grad):
        raise FloatingPointError('Preflight gradient nonfinite')
    gates = output['prior_gates'].detach().float()
    if bool((gates[~valid, :, 2] > 1e-5).any()):
        raise AssertionError('Route gate not disabled for invalid rows')
    print(f'PREFLIGHT PASSED | loss={loss.item():.6f} grad={grad.item():.4f} '
          f'route-gate valid mean={gates[valid, :, 2].mean().item() if bool(valid.any()) else 0.:.4f}', flush=True)
    print('NO output directory created. Validation targets are read only for optional diagnostics; test split never accessed.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--train', action='store_true')
    mode.add_argument('--resume', action='store_true')
    parser.add_argument('--dataset', type=Path, default=DATA_DEFAULT)
    parser.add_argument('--route', type=Path, default=ROUTE_DEFAULT)
    parser.add_argument('--out', type=Path, default=OUT_DEFAULT)
    parser.add_argument('--baseline-run', type=Path, default=BASELINE_DEFAULT)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--patience', type=int, default=22)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--dim', type=int, default=192)
    parser.add_argument('--modes', type=int, default=5)
    parser.add_argument('--encoder-layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--fde-weight', type=float, default=1.5)
    parser.add_argument('--speed-min-kn', type=float, default=10.)
    parser.add_argument('--forward-cos-min', type=float, default=0.)
    parser.add_argument('--endpoint-min-m', type=float, default=100.)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1 or args.lr <= 0:
        parser.error('epochs, batch-size, patience and lr must be positive')
    if not (0 <= args.forward_cos_min <= 1) or args.endpoint_min_m < 0 or args.speed_min_kn < 0:
        parser.error('Invalid frozen route eligibility thresholds')
    if not all(map(np.isfinite, (args.speed_min_kn, args.forward_cos_min, args.endpoint_min_m))):
        parser.error('Nonfinite route eligibility thresholds')
    print('===== V10 ST-BI-ATTENTION CAUSAL ROUTE-AWARE TRAINER V1 =====', flush=True)
    print('Mode:', 'PREFLIGHT' if args.preflight else 'RESUME' if args.resume else 'NEW TRAINING', flush=True)
    if not MODEL_SOURCE.is_file() or not BASE_TRAINER_SOURCE.is_file():
        raise FileNotFoundError('Original V10 architecture/trainer files absent')
    baseline_match(args)
    data_manifest, sets = certify_data(args.dataset, ('train', 'val'))
    manifest, route_arrays = verify_route_memory(args, sets)
    # Dataset hashes include both X and Y, not just files used by route builder.
    frozen = data_manifest.get('dataset_file_sha256', {})
    for role in ('train', 'val'):
        for stem in ('X', 'Y'):
            name = f'{stem}_{role}.npy'
            if frozen.get(name) != sha256(args.dataset / name):
                raise ValueError(f'Frozen dataset hash mismatch: {name}')
    masks = {}
    for role in ('train', 'val'):
        masks[role] = eligible_mask(sets[role]['X'], route_arrays[role]['prior'],
                                    route_arrays[role]['raw_valid'], args.speed_min_kn,
                                    args.forward_cos_min, args.endpoint_min_m)
        print(f'{role.upper()} selective route availability: {int(masks[role].sum()):,}/'
              f'{len(masks[role]):,} ({100*masks[role].mean():.2f}%)', flush=True)
    device = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    if device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('GPU does not support BF16')
    print('Device:', device, '| BF16 autocast:', device.type == 'cuda')
    cfg = V10Config(d_model=args.dim, encoder_layers=args.encoder_layers,
                    modes=args.modes, dropout=args.dropout)
    loss_cfg = V10LossConfig(fde_weight=args.fde_weight)
    if args.preflight:
        seed_all(args.seed)
        preflight(args, sets, route_arrays, masks, cfg, loss_cfg, device)
        return

    if args.train:
        if args.out.exists():
            raise FileExistsError(f'REFUSED: route-aware run directory already exists: {args.out}')
    elif not (args.out / 'last.pt').is_file() or not (args.out / 'run_metadata.json').is_file():
        raise FileNotFoundError('RESUME requires previous run directory with last.pt and run_metadata.json')
    if (args.out / 'training_complete.json').exists():
        raise RuntimeError('Experiment already complete; refusing resume')

    seed_all(args.seed)
    model = STBiAttentionV10(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr*0.05)
    train_loader, train_generator = make_loader(sets['train'], route_arrays['train']['prior'],
                                                masks['train'], args.batch_size, True, args.seed, device)
    val_loader, _ = make_loader(sets['val'], route_arrays['val']['prior'],
                                masks['val'], args.batch_size, False, args.seed, device)
    input_hashes = {
        'data_manifest_sha256': sha256(args.dataset / 'manifest.json'),
        'route_manifest_sha256': sha256(args.route / 'manifest.json'),
        'model_source_sha256': sha256(MODEL_SOURCE),
        'original_trainer_sha256': sha256(BASE_TRAINER_SOURCE),
        'trainer_source_sha256': sha256(TRAINER_SOURCE),
        'baseline_metadata_sha256': sha256(args.baseline_run / 'run_metadata.json'),
    }
    training_config = {key: getattr(args, key) for key in (
        'seed','epochs','patience','batch_size','lr','weight_decay','dim','modes',
        'encoder_layers','dropout','fde_weight','speed_min_kn','forward_cos_min','endpoint_min_m')}
    config = {'training_config': training_config, 'model_config': asdict(cfg),
              'loss_config': asdict(loss_cfg), 'input_hashes': input_hashes,
              'dataset_path': str(args.dataset.resolve()),
              'route_path': str(args.route.resolve()),
              'baseline_path': str(args.baseline_run.resolve()),
              'route_valid_counts': {k: int(v.sum()) for k,v in masks.items()},
              'route_valid_policy': 'retrieval_valid & SOG>=10kn & forward_cos>=0 & endpoint>=100m',
              'test_set_used_during_training': False,
              'selection_metric': 'min val FDE, then min ADE; top probability mode only',
              'precision': 'bf16_autocast_no_gradient_scaling'}

    if args.resume:
        saved_meta = json.loads((args.out / 'run_metadata.json').read_text())
        for key in config:
            if saved_meta.get(key) != config[key]:
                raise ValueError(f'Resume environment/config changed: {key}')
        last = torch.load(args.out / 'last.pt', map_location='cpu', weights_only=True)
        if last['input_hashes'] != input_hashes or last['training_config'] != training_config:
            raise ValueError('Saved checkpoint provenance or config mismatch')
        model.load_state_dict(last['model_state'], strict=True)
        optimizer.load_state_dict(last['optimizer_state'])
        scheduler.load_state_dict(last['scheduler_state'])
        # Move optimizer momentum from CPU to the model device.
        for state in optimizer.state.values():
            for key, item in state.items():
                if isinstance(item, torch.Tensor):
                    state[key] = item.to(device)
        history = list(last['history'])
        best_score = tuple(last['best_score'])
        waiting = int(last['waiting'])
        start_epoch = int(last['epoch']) + 1
        restore_rng(last['rng'], train_generator)
        if start_epoch > args.epochs or waiting >= args.patience:
            raise ValueError('Resume checkpoint already at planned stopping condition')
        print(f'RESUMING from completed epoch {start_epoch-1}; best FDE={best_score[0]:.2f}m', flush=True)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        atomic_json(args.out / 'run_metadata.json', {'created_utc': utc_now(), **config})
        history = []
        best_score = (float('inf'), float('inf'))
        waiting = 0
        start_epoch = 1

    for epoch in range(start_epoch, args.epochs+1):
        model.train()
        total_loss = 0.
        samples = 0
        for x, y, q, route, valid in train_loader:
            x, y, q, route, valid = (z.to(device, non_blocking=True) for z in (x,y,q,route,valid))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type=='cuda'):
                output = model(x, quality=q, route_prior_m=route, route_valid=valid)
                loss = v10_training_loss(output, y, loss_cfg)['loss']
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite V10 route-aware training loss')
            loss.backward()  # BF16 has no GradScaler, as in original trainer.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            samples += len(x)
            total_loss += float(loss.detach().item()) * len(x)
        scheduler.step()
        val = evaluate(model, val_loader, device)
        row = {'epoch': epoch, 'train_loss': total_loss/samples,
               'val_ADE_m': val['ADE_m'], 'val_FDE_m': val['FDE_m'],
               'val_RMSE_m': val['RMSE_m'], 'val_MAE_coordinate_m': val['MAE_coordinate_m'],
               'lr': optimizer.param_groups[0]['lr'],
               'train_route_eligible': config['route_valid_counts']['train'],
               'val_route_eligible': config['route_valid_counts']['val']}
        history.append(row)
        score = (val['FDE_m'], val['ADE_m'])
        if score < best_score:
            best_score = score
            waiting = 0
            best = {'model_state': model.state_dict(), 'model_config': asdict(cfg),
                    'val_metrics': val, 'epoch': epoch, 'seed': args.seed,
                    'training_config': training_config, 'input_hashes': input_hashes,
                    'route_valid_counts': config['route_valid_counts'],
                    'route_valid_policy': config['route_valid_policy']}
            atomic_save(args.out / 'best.pt', best)
        else:
            waiting += 1
        last = {'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'epoch': epoch, 'best_score': list(best_score),
                'waiting': waiting, 'history': history,
                'rng': collect_rng(train_generator),
                'training_config': training_config, 'input_hashes': input_hashes}
        atomic_save(args.out / 'last.pt', last)
        write_history(args.out / 'training_history.csv', history)
        print(f'Epoch {epoch:03d} | train loss={row["train_loss"]:.4f} | '
              f'val FDE={val["FDE_m"]:.2f}m | ADE={val["ADE_m"]:.2f}m | '
              f'best FDE={best_score[0]:.2f}m', flush=True)
        if waiting >= args.patience:
            print(f'Early stop at epoch {epoch}: {waiting} epochs without FDE improvement', flush=True)
            break
    atomic_json(args.out / 'training_complete.json', {
        'completed_utc': utc_now(), 'last_epoch': epoch,
        'best_epoch': min(history, key=lambda z: (z['val_FDE_m'], z['val_ADE_m']))['epoch'],
        'best_FDE_m': best_score[0], 'best_ADE_m': best_score[1],
        'test_set_accessed': False, 'checkpoint': str(args.out / 'best.pt')})
    print(f'TRAINING COMPLETE | best FDE={best_score[0]:.2f}m | ADE={best_score[1]:.2f}m', flush=True)
    print('Best checkpoint:', args.out / 'best.pt', flush=True)
    print('TEST SET NOT ACCESSED', flush=True)


if __name__ == '__main__':
    main()
