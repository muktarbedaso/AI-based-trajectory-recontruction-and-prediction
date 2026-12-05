#!/usr/bin/env python3
"""ST-Bi-Attention V10: CAUSAL, measured-target AIS window PILOT builder.

Reads original per-vessel raw AIS staged by TAKT-M v5. DOES NOT use the
retrospective TAKT-M v5 grid, its future-informed segments or anchor choices.
Input grid at each minute uses only earlier/equal time AIS and short kinematic
extrapolation. Targets are genuine AIS reports nearest each future grid time.

Creates only a PILOT dataset. It has no certified training manifest; the V10
training script is intentionally unable to train on it. Inspect pilot results
and the geographic/trajectory-quality rules before a full split export.

Supported raw timestamp formats:
  passenger: YYYY-MM-DD HH:MM:SS
  tanker:    DD/MM/YYYY HH:MM:SS

Example:
 python build_v10_causal_pilot.py --type passenger --mmsi 210399000
 python build_v10_causal_pilot.py --type tanker --mmsi 265724260
 python build_v10_causal_pilot.py --self-test
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

EARTH_M = 6_371_008.8
KNOT_TO_MS = 0.514444
STEP_NS = 60_000_000_000
HALF_NS = 30_000_000_000
HISTORY = 120
HORIZON = 20

VERSIONS = {
    'passenger': 'TAKT_M_v5_reconstructed_frozen_mmsi_v1',
    'tanker': 'TAKT_M_v5_reconstructed_frozen_mmsi_v2',
}
FORMATS = {'passenger': '%Y-%m-%d %H:%M:%S',
           'tanker': '%d/%m/%Y %H:%M:%S'}


def freeze_split(root: Path, kind: str) -> dict[str, str]:
    base = root / 'data/processed' / kind / 'final_60s_takt/model_120in_20out'
    assigned = {}
    for role in ('train', 'val', 'test'):
        path = base / f'metadata_{role}.csv'
        if not path.is_file():
            raise FileNotFoundError(path)
        df = pd.read_csv(path, usecols=['MMSI'], dtype={'MMSI': 'string'})
        for mmsi in df['MMSI'].dropna().str.strip().str.replace(r'\.0+$', '', regex=True).unique():
            if mmsi in assigned and assigned[mmsi] != role:
                raise AssertionError(f'MMSI leakage: {mmsi}')
            assigned[mmsi] = role
    return assigned


def clean_online(raw: pd.DataFrame, kind: str, *, max_speed_kn: float = 60.) -> tuple[pd.DataFrame, dict]:
    """Past-only physical filter: acceptance of an observation never uses later AIS."""
    cols = ['# Timestamp', 'Latitude', 'Longitude', 'SOG', 'COG']
    absent = set(cols) - set(raw.columns)
    if absent:
        raise ValueError(f'Missing raw AIS columns: {sorted(absent)}')
    d = raw[cols].copy()
    d['TS'] = pd.to_datetime(d['# Timestamp'].astype('string').str.strip(),
                             format=FORMATS[kind], errors='coerce', utc=True)
    for c in ('Latitude', 'Longitude', 'SOG', 'COG'):
        d[c] = pd.to_numeric(d[c], errors='coerce')
    d = d.sort_values('TS', kind='stable').reset_index(drop=True)
    before = len(d)
    okay = (d.TS.notna() & d.TS.dt.strftime('%Y-%m').eq('2025-09') &
            d.Latitude.between(53.5, 58.5) & d.Longitude.between(7., 16.5) &
            d.SOG.between(0., 45.) & d.COG.between(0., 360., inclusive='left'))
    d = d.loc[okay].drop_duplicates('TS', keep='first').reset_index(drop=True)
    # Online speed gate. Conservative extra distance allowance covers AIS jitter.
    # This is NOT a coastal-land or complex navigation-topology validator.
    selected = []
    prev_t = None
    prev_lat = prev_lon = None
    for i, row in enumerate(d.itertuples(index=False)):
        ts = row.TS
        lat, lon = float(row.Latitude), float(row.Longitude)
        if prev_t is not None:
            delta_s = (ts - prev_t).total_seconds()
            if delta_s <= 0:
                continue
            dy = np.deg2rad(lat - prev_lat) * EARTH_M
            dx = np.deg2rad(lon - prev_lon) * EARTH_M * np.cos(np.deg2rad(prev_lat))
            if np.hypot(dx, dy) > 200. + max_speed_kn * KNOT_TO_MS * delta_s:
                continue
        selected.append(i)
        prev_t, prev_lat, prev_lon = ts, lat, lon
    result = d.iloc[selected].reset_index(drop=True)
    return result, {'raw_rows': before, 'basic_valid_unique': len(d),
                    'online_accepted': len(result),
                    'online_rejected_jump': len(d)-len(result)}


def projected_positions(lat, lon, speed_kn, cog_deg, dt_s):
    """Forward geodesic (from actual received AIS, no future endpoint)."""
    delta = (speed_kn * KNOT_TO_MS * dt_s) / EARTH_M
    phi = np.deg2rad(lat)
    lam = np.deg2rad(lon)
    heading = np.deg2rad(cog_deg)
    next_phi = np.arcsin(np.clip(np.sin(phi)*np.cos(delta) +
                      np.cos(phi)*np.sin(delta)*np.cos(heading), -1., 1.))
    next_lam = lam + np.arctan2(np.sin(heading)*np.sin(delta)*np.cos(phi),
                                np.cos(delta)-np.sin(phi)*np.sin(next_phi))
    return np.rad2deg(next_phi), (np.rad2deg(next_lam)+180.)%360.-180.


def enu(lat, lon, ref_lat, ref_lon):
    north = EARTH_M * np.deg2rad(lat-ref_lat)
    east = EARTH_M * np.cos(np.deg2rad(ref_lat)) * np.deg2rad(lon-ref_lon)
    return east, north


def build(raw_clean: pd.DataFrame, mmsi: str, role: str, *, stride: int = 10,
          max_history_age_s: int = 120, target_tolerance_s: int = 20,
          max_target_step_kn: float = 55.) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, dict]:
    """Compute one online grid from past-only raw data, then strictly measured labels."""
    if len(raw_clean) < 2:
        raise ValueError('Fewer than two eligible raw AIS observations')
    # Force NANOSECONDS explicitly: pandas may store UTC as datetime64[us],
    # so raw .array.asi8 can otherwise silently produce microsecond counts.
    source = pd.DatetimeIndex(raw_clean['TS']).as_unit('ns').asi8
    if not (10**17 < int(source[0]) < 3*10**18):
        raise AssertionError('Timestamp units not nanoseconds (2025 expected)')
    if not np.all(np.diff(source) > 0):
        raise AssertionError('Source timestamps not strictly increasing')
    first = ((int(source[0])-HALF_NS + STEP_NS-1)//STEP_NS)*STEP_NS + HALF_NS
    last  = ((int(source[-1])-HALF_NS)//STEP_NS)*STEP_NS + HALF_NS
    if last < first:
        raise ValueError('No nominal 60-second grid positions')
    grid = np.arange(first, last+1, STEP_NS, dtype=np.int64)
    assert np.all(np.diff(grid) == STEP_NS)
    ix = np.searchsorted(source, grid, side='right') - 1
    have_source = ix >= 0
    idx = np.clip(ix, 0, len(source)-1)
    age_s = (grid - source[idx])/1e9
    active = have_source & (age_s >= 0) & (age_s <= max_history_age_s)
    lat = raw_clean.Latitude.to_numpy(float)
    lon = raw_clean.Longitude.to_numpy(float)
    sog = raw_clean.SOG.to_numpy(float)
    cog = raw_clean.COG.to_numpy(float)
    state_lat, state_lon = projected_positions(lat[idx], lon[idx], sog[idx], cog[idx], np.maximum(age_s,0))
    # The state for grid time G depends on raw source <= G, not later than G.
    if np.any(source[idx[active]] > grid[active]):
        raise AssertionError('Future source used in historical reconstruction')
    q = np.exp(-np.maximum(age_s,0)/60).astype('float32')
    q[~active] = 0.

    # Independent labels: one REAL AIS report within tolerance of each future
    # nominal grid. May lie just after its nominal grid; NEVER used as input.
    right = np.searchsorted(source, grid, side='left')
    left = np.maximum(right-1, 0)
    right = np.minimum(right, len(source)-1)
    ld = np.abs(grid-source[left]); rd=np.abs(source[right]-grid)
    label_ix = np.where(rd < ld, right, left)
    target_ok = (np.abs(source[label_ix]-grid) <= target_tolerance_s*1e9)

    Xs, Ys, Qs, meta = [], [], [], []
    stats = {'grid_points': len(grid), 'past_only_valid_grid_points': int(active.sum()),
             'measured_reference_grid_points': int(target_ok.sum()),
             'origin_candidates': 0, 'history_pass': 0,
             'measured_targets_pass': 0, 'physical_targets_pass': 0,
             'windows_written': 0}
    for origin in range(HISTORY-1, len(grid)-HORIZON, stride):
        stats['origin_candidates'] += 1
        a, b = origin-HISTORY+1, origin+1
        future = slice(origin+1, origin+HORIZON+1)
        if not active[a:b].all():
            continue
        # Require observation near origin; no stale origin heading/speed.
        if age_s[origin] > 60.:
            continue
        stats['history_pass'] += 1
        if not target_ok[future].all():
            continue
        if (source[label_ix[future]] <= grid[origin]).any():
            raise AssertionError('A target is not strictly after the origin')
        stats['measured_targets_pass'] += 1
        # Reject wildly discontinuous AIS measured target tracks.
        fi = label_ix[future]
        latpath = np.concatenate(([state_lat[origin]], lat[fi]))
        lonpath = np.concatenate(([state_lon[origin]], lon[fi]))
        dy = EARTH_M * np.deg2rad(np.diff(latpath))
        dx = EARTH_M * np.cos(np.deg2rad(latpath[:-1])) * np.deg2rad(np.diff(lonpath))
        if np.any(np.hypot(dx,dy) > 150. + max_target_step_kn*KNOT_TO_MS*60.):
            continue
        stats['physical_targets_pass'] += 1
        o_lat, o_lon = state_lat[origin], state_lon[origin]
        hx, hy = enu(state_lat[a:b], state_lon[a:b],o_lat,o_lon)
        tx, ty = enu(lat[fi],lon[fi],o_lat,o_lon)
        angles = np.deg2rad(cog[idx[a:b]])
        x = np.stack((hx,hy,sog[idx[a:b]],np.sin(angles),np.cos(angles)),axis=1).astype('float32')
        y = np.stack((tx,ty),axis=1).astype('float32')
        if x.shape != (HISTORY,5) or y.shape != (HORIZON,2) or not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise AssertionError('Nonfinite or unexpected window shape')
        context_ts = int(source[idx[a:b]].max())
        if context_ts > grid[origin]:
            raise AssertionError('Future information entered the history')
        metadata = {
            'MMSI': mmsi, 'SPLIT': role,
            'HISTORY_START': pd.Timestamp(grid[a],unit='ns',tz='UTC').isoformat(),
            'HISTORY_END': pd.Timestamp(grid[origin],unit='ns',tz='UTC').isoformat(),
            'HISTORY_MAX_CONTEXT_TS': pd.Timestamp(context_ts,unit='ns',tz='UTC').isoformat(),
            'TARGET_START': pd.Timestamp(grid[origin+1],unit='ns',tz='UTC').isoformat(),
            'TARGET_END': pd.Timestamp(grid[origin+HORIZON],unit='ns',tz='UTC').isoformat(),
            'TARGET_ALL_MEASURED': True,
            'MAX_HISTORY_SOURCE_AGE_S': float(age_s[a:b].max()),
            'ORIGIN_AIS_AGE_S': float(age_s[origin]),
            'TARGET_SOURCE_FIRST_TS': pd.Timestamp(int(source[fi[0]]),unit='ns',tz='UTC').isoformat(),
            'TARGET_SOURCE_LAST_TS': pd.Timestamp(int(source[fi[-1]]),unit='ns',tz='UTC').isoformat(),
            'ORIGIN_LAT': float(o_lat), 'ORIGIN_LON': float(o_lon),
            'HISTORY_METHOD': 'ONLINE_PAST_ONLY_SHORT_GEODESIC_EXTRAPOLATION',
            'TARGET_METHOD': f'NEAREST_RAW_AIS_WITHIN_{target_tolerance_s}S',
        }
        Xs.append(x); Ys.append(y); Qs.append(q[a:b]); meta.append(metadata)
    stats['windows_written'] = len(Xs)
    arrays = (np.stack(Xs),np.stack(Ys),np.stack(Qs)) if Xs else (
        np.zeros((0,HISTORY,5),dtype='float32'),
        np.zeros((0,HORIZON,2),dtype='float32'),
        np.zeros((0,HISTORY),dtype='float32'))
    return *arrays, pd.DataFrame(meta), stats


def selftest():
    t0 = pd.Timestamp('2025-09-01T00:00:00Z')
    rows = []
    for i in range(200):
        ts = t0 + pd.Timedelta(minutes=i,seconds=20)
        rows.append({'# Timestamp':ts.strftime(FORMATS['passenger']),
                     'Latitude':55.,'Longitude':11.+i*0.00006,
                     'SOG':5.0,'COG':90.0})
    raw = pd.DataFrame(rows)
    a, _ = clean_online(raw,'passenger')
    x,y,q,m,s=build(a,'210399000','train',stride=10)
    assert len(x) > 0 and x.shape[1:]==(120,5) and y.shape[1:]==(20,2)
    assert (pd.to_datetime(m.HISTORY_MAX_CONTEXT_TS) <= pd.to_datetime(m.HISTORY_END)).all()
    # Change future only: it must not modify a history predating the change.
    altered = raw.copy()
    altered.loc[altered.index>=190,'Longitude'] += 0.00001
    bb,_=clean_online(altered,'passenger')
    x2,y2,q2,m2,s2=build(bb,'210399000','train',stride=10)
    common = set(m.HISTORY_END) & set(m2.HISTORY_END)
    for date in common:
        if pd.Timestamp(date)<t0+pd.Timedelta(minutes=190):
            np.testing.assert_allclose(x[m.HISTORY_END==date],x2[m2.HISTORY_END==date],rtol=0,atol=0)
    print('CAUSAL PILOT BUILDER SELF-TEST PASSED')
    print('Windows:',len(x),'Example X/Y/Q:',x.shape,y.shape,q.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--type',choices=['passenger','tanker'])
    parser.add_argument('--mmsi',type=str)
    parser.add_argument('--root',type=Path,default=Path.home()/'AIS-PROJECT')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--stride',type=int,default=10)
    parser.add_argument('--history-max-age-s',type=int,default=120)
    parser.add_argument('--target-tolerance-s',type=int,default=20)
    parser.add_argument('--self-test',action='store_true')
    args = parser.parse_args()
    if args.self_test:
        selftest(); return
    if not args.type or not args.mmsi:
        parser.error('--type and --mmsi are required unless --self-test is used')
    if args.stride < 1 or args.history_max_age_s < 0 or not (0 <= args.target_tolerance_s < 30):
        parser.error('Invalid stride, max-age or target tolerance')
    root=args.root.expanduser().resolve()
    roles=freeze_split(root,args.type)
    mmsi=args.mmsi.strip()
    if mmsi not in roles:
        raise ValueError('MMSI absent from original frozen MMSI partitions')
    role=roles[mmsi]
    stage=root/'data/processed'/args.type/VERSIONS[args.type]/'_stage_raw_ready'/f'mmsi_{mmsi}.csv'
    if not stage.is_file():
        raise FileNotFoundError(f'Per-vessel raw staging file missing: {stage}')
    out=(args.out or root/'data/processed'/args.type/f'TAKT_M_V10_causal_pilot_mmsi_{mmsi}')
    out=out.expanduser().resolve()
    if out.exists():
        raise FileExistsError(f'Output exists; refuse overwrite: {out}')
    if out==root or root/'data/raw'==out or (root/'data/raw') in out.parents:
        raise ValueError('Refuse output in project root/raw data')
    print('===== V10 CAUSAL AIS PILOT =====',flush=True)
    print('Source stage:',stage,flush=True)
    print('Frozen assignment:',role,mmsi,flush=True)
    print('Output (new):',out,flush=True)
    raw=pd.read_csv(stage,low_memory=False,dtype={'MMSI':'string'})
    clean,quality=clean_online(raw,args.type)
    print('Online cleaning:',json.dumps(quality),flush=True)
    X,Y,Q,metadata,stats=build(clean,mmsi,role,stride=args.stride,
      max_history_age_s=args.history_max_age_s,target_tolerance_s=args.target_tolerance_s)
    print('Window audit:',json.dumps(stats,indent=2),flush=True)
    print('Shapes:',X.shape,Y.shape,Q.shape,flush=True)
    if len(X)==0:
        print('ZERO eligible pilot windows. No files written; inspect quality and target tolerance.')
        return
    assert len(metadata)==len(X)
    if not (pd.to_datetime(metadata.HISTORY_MAX_CONTEXT_TS,utc=True) <=
            pd.to_datetime(metadata.HISTORY_END,utc=True)).all():
        raise AssertionError('LEAKAGE DETECTED: source context after origin')
    out.mkdir(parents=True,exist_ok=False)
    np.save(out/f'X_{role}.npy',X)
    np.save(out/f'Y_{role}.npy',Y)
    np.save(out/f'Q_{role}.npy',Q)
    metadata.to_csv(out/f'metadata_{role}.csv',index=False)
    file_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report={'status':'PILOT_NOT_TRAINING_CERTIFIED','schema':'V10_CAUSAL_PILOT_V1',
       'vessel_type':args.type,'mmsi':mmsi,'split':role,
       'created_utc':datetime.now(timezone.utc).isoformat(),
       'algorithm':'ONLINE_PAST_ONLY_SHORT_GEODESIC_EXTRAPOLATION',
       'model_history':HISTORY,'model_horizon':HORIZON,'grid_step_seconds':60,
       'source_stage':str(stage),'source_size_bytes':stage.stat().st_size,
       'script_sha256':file_hash,'cleaning':quality,'window_stats':stats,
       'train_ready':False,'gshhg_land_edge_checks_added':False,
       'warning':'Pilot only. No coastline topology validation yet. Full dataset certification requires additional geographic and raw AIS quality auditing; do not train from this directory.'}
    (out/'pilot_report.json').write_text(json.dumps(report,indent=2))
    print('PILOT SAVED:',out,flush=True)
    print('CAUSAL HISTORY CHECK: PASSED (all accepted inputs use source <= own timestamp)')
    print('FUTURE LABELS: 20 actual measured AIS samples per window')
    print('NO TRAINING MANIFEST: intentional; quality audit still required')
    print('SOURCE DATA AND PRIOR CHECKPOINTS: UNMODIFIED')


if __name__=='__main__':
    main()
