
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

DEFAULT_DATA = Path('data/processed/passenger/TAKT_M_V10_causal_120in_20out_assembled_v1')
DEFAULT_OUT = Path('data/processed/passenger/TAKT_M_V10_causal_route_memory_v1')
R_EARTH_KM = 6371.0088
REQUIRED = ['MMSI', 'HISTORY_END', 'HISTORY_MAX_CONTEXT_TS',
            'TARGET_SOURCE_LAST_TS', 'TARGET_END', 'ORIGIN_LAT', 'ORIGIN_LON']
SCHEMA = 'V10_CAUSAL_TRAIN_ONLY_ROUTE_MEMORY_V1'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def ns_from_utc(series: pd.Series, name: str) -> np.ndarray:
    t = pd.to_datetime(series, utc=True, errors='raise')
    if bool(t.isna().any()):
        raise ValueError(f'{name}: missing timestamps')
    return t.astype('int64').to_numpy()


def metadata(data: Path, split: str) -> dict:
    p = data / f'metadata_{split}.csv'
    frame = pd.read_csv(p, dtype={'MMSI': 'string'})
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError(f'{p}: missing metadata columns {missing}')
    mmsi = frame['MMSI'].str.strip().to_numpy(dtype=str)
    if any(not s or s.lower() == '<na>' for s in mmsi):
        raise ValueError(f'{p}: blank MMSI')
    t0 = ns_from_utc(frame['HISTORY_END'], f'{split}.HISTORY_END')
    history_source = ns_from_utc(frame['HISTORY_MAX_CONTEXT_TS'], f'{split}.HISTORY_MAX_CONTEXT_TS')
    last_source = ns_from_utc(frame['TARGET_SOURCE_LAST_TS'], f'{split}.TARGET_SOURCE_LAST_TS')
    target_end = ns_from_utc(frame['TARGET_END'], f'{split}.TARGET_END')
    if np.any(history_source > t0):
        raise ValueError(f'{split}: history uses post-forecast information')
    if np.any(last_source < target_end - 20_000_000_000):
        raise ValueError(f'{split}: measured target source unexpectedly early')
    if np.any(last_source > target_end + 20_000_000_000):
        raise ValueError(f'{split}: measured target source more than 20s after TARGET_END')
    latlon = frame[['ORIGIN_LAT', 'ORIGIN_LON']].to_numpy(dtype='float64')
    if not np.isfinite(latlon).all() or np.any(np.abs(latlon[:, 0]) > 90) or np.any(np.abs(latlon[:, 1]) > 180):
        raise ValueError(f'{split}: invalid origin latitude/longitude')
    return {'mmsi': mmsi, 'origin_ns': t0, 'availability_ns': last_source,
            'geo_rad': np.deg2rad(latlon), 'rows': len(frame), 'path': p}


def motion_features(X: np.ndarray, chunk: int = 8192) -> np.ndarray:
    """Exact 17 V4-style historic features, but inputs are physical V10 units."""
    if X.ndim != 3 or X.shape[1:] != (120, 5):
        raise ValueError(f'Expected V10 X [N,120,5], got {X.shape}')
    result = np.empty((X.shape[0], 17), dtype=np.float64)
    for start in range(0, len(X), chunk):
        z = np.asarray(X[start:start+chunk], dtype=np.float64)
        if not np.isfinite(z).all():
            raise ValueError(f'Non-finite historical AIS features starting at row {start}')
        e, n, sog, s, c = (z[:, :, i] for i in range(5))
        def turn(offset):
            return (s[:, -1]*c[:, offset] - c[:, -1]*s[:, offset],
                    c[:, -1]*c[:, offset] + s[:, -1]*s[:, offset])
        a5, b5 = turn(-6)
        a10, b10 = turn(-11)
        a20, b20 = turn(-21)
        out = np.column_stack((
            sog[:, -1], s[:, -1], c[:, -1],
            a5, b5, a10, b10, a20, b20,
            e[:, -1]-e[:, -6], n[:, -1]-n[:, -6],
            e[:, -1]-e[:, -11], n[:, -1]-n[:, -11],
            e[:, -1]-e[:, -21], n[:, -1]-n[:, -21],
            sog[:, -5:].mean(axis=1), sog[:, -10:].mean(axis=1)))
        result[start:start+len(z)] = out
    if not np.isfinite(result).all():
        raise ValueError('Motion features contain non-finite values')
    return result


class CausalRetriever:
    def __init__(self, train: dict, val: dict, train_x: np.ndarray,
                 val_x: np.ndarray, train_y: np.ndarray,
                 k_geo: int, k_select: int, geo_weight: float):
        self.train, self.val = train, val
        self.k_geo, self.k_select, self.geo_weight = k_geo, k_select, geo_weight
        if set(train['mmsi']) & set(val['mmsi']):
            raise ValueError('Train/validation MMSI leakage detected')
        if train_y.shape != (train['rows'], 20, 2):
            raise ValueError(f'Unexpected Y_train shape: {train_y.shape}')
        if not np.isfinite(train_y).all():
            raise ValueError('Training references contain non-finite targets')
        for role, x in (('train', train_x), ('val', val_x)):
            if x.shape != (self.__dict__[role]['rows'], 120, 5):
                raise ValueError(f'Unexpected X_{role} shape: {x.shape}')
            sample_idx = np.linspace(0, len(x)-1, min(256, len(x)), dtype=int)
            if np.max(np.abs(x[sample_idx, -1, :2])) > .05:
                raise ValueError(f'X_{role} does not end at zero East/North origin')
        raw_train = motion_features(train_x)
        self.mean = raw_train.mean(axis=0, dtype=np.float64)
        self.std = raw_train.std(axis=0, dtype=np.float64)
        self.std = np.where(self.std < 1e-12, 1., self.std)
        self.train_features = ((raw_train-self.mean)/self.std).astype(np.float32)
        self.val_features = ((motion_features(val_x)-self.mean)/self.std).astype(np.float32)
        self.tree = BallTree(train['geo_rad'], metric='haversine', leaf_size=40)
        self.y = train_y
        self.sorted_indices = np.argsort(train['availability_ns'], kind='stable')
        self.sorted_availability = train['availability_ns'][self.sorted_indices]
        self.same_vessel_availability = {m: np.sort(train['availability_ns'][train['mmsi'] == m])
                                         for m in set(train['mmsi'])}

    def get(self, role: str, i: int) -> tuple[np.ndarray, bool, np.ndarray, np.ndarray, int]:
        q = self.train if role == 'train' else self.val
        origin = q['origin_ns'][i]
        max_available = int(np.searchsorted(self.sorted_availability, origin, side='right'))
        invalid = (np.zeros((20, 2), dtype=np.float32), False,
                   np.zeros(5, dtype=np.float32),
                   np.full(self.k_select, -1, dtype=np.int32), 0)
        own_available = 0
        if role == 'train':
            own_available = int(np.searchsorted(
                self.same_vessel_availability[q['mmsi'][i]], origin, side='right'))
        if max_available - own_available < self.k_select:
            return invalid
        feature = self.train_features[i] if role == 'train' else self.val_features[i]
        if max_available <= 8192:
            # Exact spatial top-k over temporally eligible references. This
            # avoids querying the full 109k-window tree for early timestamps.
            eligible_ids = self.sorted_indices[:max_available]
            if role == 'train':
                eligible_ids = eligible_ids[
                    self.train['mmsi'][eligible_ids] != q['mmsi'][i]]
            a = self.train['geo_rad'][eligible_ids]
            b = q['geo_rad'][i]
            sin_dlat = np.sin((a[:, 0] - b[0]) / 2)**2
            sin_dlon = np.sin((a[:, 1] - b[1]) / 2)**2
            arc = sin_dlat + np.cos(a[:, 0])*np.cos(b[0])*sin_dlon
            geo = 2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(arc, 0., 1.)))
            best_order = np.argsort(geo, kind='stable')[:self.k_geo]
            sel_idx = eligible_ids[best_order]
            sel_dist = geo[best_order]
        else:
            k = min(len(self.train['mmsi']), max(self.k_geo, 1024))
            while True:
                dist_rad, idx = self.tree.query(q['geo_rad'][i:i+1], k=k)
                idx = idx[0]
                distances = dist_rad[0] * R_EARTH_KM
                eligible = self.train['availability_ns'][idx] <= origin
                if role == 'train':
                    eligible &= self.train['mmsi'][idx] != q['mmsi'][i]
                sel_idx = idx[eligible]
                sel_dist = distances[eligible]
                if len(sel_idx) >= self.k_geo or k == len(self.train['mmsi']):
                    break
                k = min(len(self.train['mmsi']), 2*k)
        if len(sel_idx) < self.k_select:
            return invalid
        sel_idx = sel_idx[:self.k_geo]
        sel_dist = sel_dist[:self.k_geo]
        delta = self.train_features[sel_idx].astype(np.float64) - feature.astype(np.float64)[None, :]
        motion = np.sqrt(np.sum(delta**2, axis=1))
        combined = motion + self.geo_weight * sel_dist
        order = np.argsort(combined, kind='stable')[:self.k_select]
        chosen = sel_idx[order]
        chosen_geo = sel_dist[order]
        scores = combined[order]
        if np.any(self.train['availability_ns'][chosen] > origin):
            raise AssertionError('Temporal leakage in route retrieval')
        if role == 'train' and np.any(self.train['mmsi'][chosen] == q['mmsi'][i]):
            raise AssertionError('Own-vessel leakage in route retrieval')
        inv = 1. / np.maximum(scores, 1e-12)
        weights = inv / inv.sum()
        trajectories = np.asarray(self.y[chosen], dtype=np.float64)
        prior = np.sum(trajectories * weights[:, None, None], axis=0)
        residual = trajectories - prior[None, :, :]
        sqr = np.sum(residual**2, axis=2)
        endpoint_disp = np.sqrt(np.sum(weights * sqr[:, -1]))
        traj_disp = np.sqrt(np.mean(np.sum(weights[:, None] * sqr, axis=0)))
        context = np.array([np.mean(chosen_geo), np.min(chosen_geo),
                            np.mean(scores), endpoint_disp, traj_disp], dtype=np.float32)
        if not np.isfinite(prior).all() or not np.isfinite(context).all():
            raise ValueError(f'Non-finite route memory: {role} row {i}')
        return prior.astype(np.float32), True, context, chosen.astype(np.int32), len(sel_idx)


def inspect_inputs(data: Path) -> tuple[dict, dict, np.ndarray, np.ndarray, np.ndarray, dict]:
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('external_normalization_applied') is not False:
        raise ValueError('V10 data must be unnormalized physical units')
    if manifest.get('vessel_disjoint') is not True:
        raise ValueError('V10 dataset is not certified vessel disjoint')
    input_paths = [data/f'X_{role}.npy' for role in ('train', 'val')]
    input_paths.extend((data/'Y_train.npy', data/'metadata_train.csv', data/'metadata_val.csv'))
    hashes = manifest.get('dataset_file_sha256', {})
    for p in input_paths:
        assert p.is_file(), f'Missing source: {p}'
        actual = sha256(p)
        if hashes.get(p.name) != actual:
            raise ValueError(f'Frozen source hash mismatch: {p.name}')
    train, val = metadata(data, 'train'), metadata(data, 'val')
    X_train = np.load(data/'X_train.npy', mmap_mode='r', allow_pickle=False)
    X_val = np.load(data/'X_val.npy', mmap_mode='r', allow_pickle=False)
    Y_train = np.load(data/'Y_train.npy', mmap_mode='r', allow_pickle=False)
    return train, val, X_train, X_val, Y_train, {p.name: hashes[p.name] for p in input_paths}


def args_signature(args, hashes: dict) -> dict:
    return {'schema': SCHEMA, 'dataset_resolved': str(args.dataset.resolve()),
            'k_geo': args.k_geo, 'k_selected': args.k_selected,
            'geo_weight': args.geo_weight, 'input_sha256': hashes}


def open_outputs(folder: Path, role: str, n: int, k: int, new: bool) -> dict:
    shapes = {'route_prior': ((n, 20, 2), 'float32'),
              'route_valid': ((n,), 'bool'),
              'route_context': ((n, 5), 'float32'),
              'reference_indices': ((n, k), 'int32'),
              'geographic_pool_size': ((n,), 'int32')}
    obj = {}
    for stem, (shape, dtype) in shapes.items():
        p = (folder/f'route_prior_{role}_m.npy') if stem == 'route_prior' else (folder/f'{stem}_{role}.npy')
        if new:
            obj[stem] = np.lib.format.open_memmap(p, mode='w+', dtype=dtype, shape=shape)
        else:
            arr = np.load(p, mmap_mode='r+', allow_pickle=False)
            if arr.shape != shape or arr.dtype != np.dtype(dtype):
                raise ValueError(f'Cannot resume malformed output: {p}')
            obj[stem] = arr
    return obj


def flush(obj: dict) -> None:
    for arr in obj.values():
        arr.flush()


def run_build(args, retriever: CausalRetriever, train: dict, val: dict, hashes: dict) -> None:
    out = args.out
    staging = out.with_name(out.name + '.building')
    if out.exists():
        raise FileExistsError(f'Output directory already exists; refusing overwrite: {out}')
    signature = args_signature(args, hashes)
    resume = staging.exists()
    if resume:
        state = json.loads((staging/'progress.json').read_text(encoding='utf-8'))
        if state['signature'] != signature:
            raise ValueError('In-progress build parameters or dataset changed; refusing resume')
        print(f'Resuming unfinished route-memory build: {staging}', flush=True)
    else:
        staging.mkdir(parents=True, exist_ok=False)
        state = {'signature': signature, 'next': {'train': 0, 'val': 0}}
        save_json_atomic(staging/'progress.json', state)
    for role, meta in (('train', train), ('val', val)):
        n = meta['rows']
        arrays = open_outputs(staging, role, n, args.k_selected, new=not resume)
        pos = int(state['next'][role])
        if pos > n or pos < 0:
            raise ValueError('Invalid resume position')
        print(f'{role.upper()}: {n:,} queries; starting at row {pos:,}', flush=True)
        for i in range(pos, n):
            prior, valid, context, indices, n_pool = retriever.get(role, i)
            arrays['route_prior'][i] = prior
            arrays['route_valid'][i] = valid
            arrays['route_context'][i] = context
            arrays['reference_indices'][i] = indices
            arrays['geographic_pool_size'][i] = n_pool
            if (i+1) % args.checkpoint_every == 0 or i+1 == n:
                flush(arrays)
                state['next'][role] = i + 1
                save_json_atomic(staging/'progress.json', state)
            if (i+1) % args.progress_every == 0 or i+1 == n:
                valid_count = int(arrays['route_valid'][:i+1].sum())
                print(f'{role.upper()}: {i+1:,}/{n:,} | valid priors so far={valid_count:,}', flush=True)
        flush(arrays)
        valid_count = int(arrays['route_valid'].sum())
        print(f'{role.upper()} finished: {valid_count:,}/{n:,} valid ({valid_count/n:.2%})', flush=True)
        # Verify ALL selected route refs, including time, source and own-vessel exclusion.
        ii = np.flatnonzero(arrays['route_valid'])
        ref = np.asarray(arrays['reference_indices'][ii])
        if len(ii):
            if not np.all(ref >= 0) or not np.all(ref < train['rows']):
                raise AssertionError('Invalid selected training reference indices')
            if np.any(train['availability_ns'][ref] > meta['origin_ns'][ii, None]):
                raise AssertionError('Future AIS reference found in completed outputs')
            if role == 'train' and np.any(train['mmsi'][ref] == meta['mmsi'][ii, None]):
                raise AssertionError('Own-vessel training reference found')
        if not np.isfinite(arrays['route_prior']).all() or not np.isfinite(arrays['route_context']).all():
            raise AssertionError('Non-finite route outputs')
        if np.any(arrays['route_prior'][~arrays['route_valid']] != 0):
            raise AssertionError('Invalid routes must have zero-valued prior')
    output_hashes = {p.name: sha256(p) for p in staging.glob('*.npy')}
    counts = {role: int(np.load(staging/f'route_valid_{role}.npy', mmap_mode='r').sum())
              for role in ('train', 'val')}
    manifest = {'schema': SCHEMA,
                'created_utc': datetime.now(timezone.utc).isoformat(),
                'dataset_resolved': str(args.dataset.resolve()),
                'training_only_retrieval_library': True,
                'validation_labels_read': False,
                'test_partition_accessed': False,
                'historical_input_features': 17,
                'physical_input_units': 'E,N metres; SOG knots; sin/cos COG',
                'output_units': '20 steps East/North metres relative to history endpoint',
                'geographic_nearest_k': args.k_geo,
                'selected_neighbors': args.k_selected,
                'score': 'L2 train-standardized 17 motion features + geo_weight * haversine_km',
                'geo_weight': args.geo_weight,
                'weights': 'normalized_inverse_combined_score',
                'no_same_mmsi_train': True,
                'causal_availability_condition': 'reference TARGET_SOURCE_LAST_TS <= query HISTORY_END',
                'validity_rule': f'At least {args.k_selected} distinct reference windows available',
                'valid_counts': counts,
                'total_counts': {'train': train['rows'], 'val': val['rows']},
                'input_sha256': hashes, 'output_sha256': output_hashes,
                'motion_mean_train_only': retriever.mean.tolist(),
                'motion_std_train_only': retriever.std.tolist(),
                'note': 'Older V4 context features retained only for retrieval audit; current V10 consumes route_prior and route_valid. No inference from query targets.'}
    save_json_atomic(staging/'manifest.json', manifest)
    staging.rename(out)
    print(f'ROUTE MEMORY COMPLETE: {out}', flush=True)
    print('Training references only; strict temporal + vessel constraints verified.', flush=True)
    print('Validation labels and locked test partition never loaded.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true', help='Read-only sample audit; does not create any files')
    mode.add_argument('--build', action='store_true', help='Build/resume versioned route memory')
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--k-geo', type=int, default=512)
    parser.add_argument('--k-selected', type=int, default=4)
    parser.add_argument('--geo-weight', type=float, default=0.5)
    parser.add_argument('--checkpoint-every', type=int, default=1000)
    parser.add_argument('--progress-every', type=int, default=1000)
    parser.add_argument('--preflight-queries', type=int, default=12)
    args = parser.parse_args()
    if not (1 <= args.k_selected <= args.k_geo) or args.k_geo < 1:
        parser.error('Require 1 <= k-selected <= k-geo')
    if not np.isfinite(args.geo_weight) or args.geo_weight < 0:
        parser.error('Require finite, nonnegative geo-weight')
    if args.checkpoint_every < 1 or args.progress_every < 1 or args.preflight_queries < 1:
        parser.error('Checkpoint, progress and preflight query counts must be positive')
    print('===== V10 STEP 72: STRICT CAUSAL ROUTE MEMORY =====', flush=True)
    print('Mode:', 'READ-ONLY PREFLIGHT' if args.preflight else 'RESTARTABLE FULL BUILD', flush=True)
    print('Validating frozen source file hashes (train and val inputs only)...', flush=True)
    train, val, xt, xv, yt, hashes = inspect_inputs(args.dataset)
    print(f"TRAIN {train['rows']:,} / {len(set(train['mmsi']))} vessels; VAL {val['rows']:,} / {len(set(val['mmsi']))} vessels", flush=True)
    retrieval = CausalRetriever(train, val, xt, xv, yt, args.k_geo, args.k_selected, args.geo_weight)
    print('Train-only 17-feature normalization and Haversine BallTree prepared.', flush=True)
    if args.preflight:
        for role, meta in (('train', train), ('val', val)):
            indices = np.linspace(0, meta['rows']-1, min(args.preflight_queries, meta['rows']), dtype=int)
            n_valid = 0
            for row in indices:
                prior, valid, context, references, candidates = retrieval.get(role, int(row))
                n_valid += int(valid)
                if valid:
                    assert len(references) == args.k_selected
                    assert np.all(train['availability_ns'][references] <= meta['origin_ns'][row])
                    if role == 'train':
                        assert np.all(train['mmsi'][references] != meta['mmsi'][row])
                else:
                    assert not np.any(prior)
            print(f'{role.upper()}: {len(indices)} samples checked, {n_valid} valid; all temporal/vessel checks passed', flush=True)
        print('PREFLIGHT PASSED — no outputs written; Y_val and test split not accessed.', flush=True)
    else:
        run_build(args, retrieval, train, val, hashes)


if __name__ == '__main__':
    main()
