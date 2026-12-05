#!/usr/bin/env python3
"""Resume-safe, per-MMSI full-scale causal AIS 120/20 SHARD EXPORT.

First run small sample: --type passenger --max-vessels 2
Then all: --type passenger --max-vessels 0
Repeat for tanker. One script per frozen type; process ALL three splits.

Uses the verified build_v10_causal_pilot.py *logic*; never imports its CLI.
Writes new per-vessel shards with atomic completion records. An absent
training manifest is intentional: full-scale geographic audits, raw label
quality and leak tests must be completed independently before concatenating
shards or training any forecasting model.

Requires: build_v10_causal_pilot.py adjacent to this file; existing TAKT-M v5
raw staging, frozen split metadata, numpy, pandas.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from build_v10_causal_pilot import (
    VERSIONS, HISTORY, HORIZON, FORMATS, freeze_split, clean_online, build
)

VERSION = "V10_CAUSAL_SHARDED_EXPORT_V1"
ROLES = ("train", "val", "test")
EXPECTED_VESSELS = {"passenger": 142, "tanker": 578}
OUT_BASENAME = "TAKT_M_V10_causal_120in_20out_sharded_v1"


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for block in iter(lambda: fh.read(2 ** 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, obj):
    temp = path.with_name(path.name + ".new")
    if temp.exists():
        raise FileExistsError(f"Leftover temporary file: {temp}; inspect manually")
    with temp.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def new_identity(project, kind, stride, history_age, label_tol):
    script = Path(__file__).resolve()
    core = script.with_name("build_v10_causal_pilot.py")
    if not core.is_file():
        raise FileNotFoundError("Missing adjacent build_v10_causal_pilot.py")
    stage = (project / "data/processed" / kind /
             VERSIONS[kind] / "_stage_raw_ready")
    if not stage.is_dir():
        raise FileNotFoundError(f"Missing TAKT-M staged raw source: {stage}")
    return {
        "version": VERSION,
        "type": kind,
        "input_stage": str(stage),
        "pilot_logic_sha256": sha256(core),
        "exporter_sha256": sha256(script),
        "history": HISTORY,
        "horizon": HORIZON,
        "sample_interval_s": 60,
        "origin_stride_min": stride,
        "max_input_source_age_s": history_age,
        "measured_target_tolerance_s": label_tol,
        "raw_timestamp_format": FORMATS[kind],
        "no_future_inputs": True,
        "all_targets_are_nearby_real_AIS": True,
        "NOT_TRAINING_CERTIFIED": True,
    }


def validate_sample(X, Y, Q, m, kind, role, mmsi, tolerance):
    n = len(X)
    if X.shape != (n, HISTORY, 5) or Y.shape != (n, HORIZON, 2) or Q.shape != (n, HISTORY):
        raise AssertionError(f"Invalid shapes X:{X.shape},Y:{Y.shape},Q:{Q.shape}")
    if len(m) != n or n == 0:
        raise AssertionError("Inconsistent or empty window sample")
    for arr, name in ((X, "X"), (Y, "Y"), (Q, "Q")):
        if not np.isfinite(arr).all():
            raise AssertionError(f"Nonfinite {name}")
    if (Q < 0).any() or (Q > 1).any():
        raise AssertionError("Q outside [0, 1]")
    if np.max(np.linalg.norm(X[:, -1, :2], axis=-1)) > .01:
        raise AssertionError("History endpoint must be local ENU origin")
    if m.MMSI.astype(str).ne(mmsi).any() or m.SPLIT.ne(role).any():
        raise AssertionError("MMSI/split metadata mismatch")
    origin = pd.to_datetime(m.HISTORY_END, errors="raise", utc=True)
    context = pd.to_datetime(m.HISTORY_MAX_CONTEXT_TS, errors="raise", utc=True)
    t0 = pd.to_datetime(m.TARGET_START, errors="raise", utc=True)
    t1 = pd.to_datetime(m.TARGET_END, errors="raise", utc=True)
    f0 = pd.to_datetime(m.TARGET_SOURCE_FIRST_TS, errors="raise", utc=True)
    f1 = pd.to_datetime(m.TARGET_SOURCE_LAST_TS, errors="raise", utc=True)
    if (context > origin).any():
        raise AssertionError("Post-origin source used in history")
    if not ((t0-origin) == pd.Timedelta(minutes=1)).all():
        raise AssertionError("Target start timestamp mismatch")
    if not ((t1-origin) == pd.Timedelta(minutes=20)).all():
        raise AssertionError("Target end timestamp mismatch")
    if not (f0 > origin).all() or not (f1 > origin).all():
        raise AssertionError("Measured target not strictly in future")
    if (f0-t0).abs().dt.total_seconds().gt(tolerance).any() or (f1-t1).abs().dt.total_seconds().gt(tolerance).any():
        raise AssertionError("End target measured outside tolerance")
    if not m.TARGET_ALL_MEASURED.astype(str).str.lower().isin(["true", "1"]).all():
        raise AssertionError("Targets must be measured AIS")


def vessel_paths(out, role, mmsi):
    folder = out / role / "vessels"
    name = f"mmsi_{mmsi}"
    return (folder / (name + ".npz"),
            folder / (name + ".metadata.csv.gz"),
            folder / (name + ".audit.json"))


def check_existing(paths, identity, staged):
    arr, meta, audit = paths
    present = [p.is_file() for p in paths]
    if not any(present):
        return None
    if not all(present):
        raise FileExistsError(f"Incomplete per-vessel artifacts, inspect manually: {paths}")
    record = json.loads(audit.read_text())
    if (record.get("identity_sha256") != identity or
        record.get("stage_bytes") != staged.stat().st_size or
        record.get("stage_mtime_ns") != staged.stat().st_mtime_ns or
        record.get("npz_sha256") != sha256(arr) or
        record.get("metadata_sha256") != sha256(meta)):
        raise RuntimeError("Existing shard provenance mismatch; refusing reuse")
    return record


def save_new(paths, X, Y, Q, m, record):
    arr, meta, audit = paths
    for p in paths:
        if p.exists() or p.with_name(p.name+".new").exists():
            raise FileExistsError(f"Refusing to overwrite: {p}")
    arr.parent.mkdir(parents=True, exist_ok=True)
    arr_tmp = arr.with_name(arr.name + ".new")
    meta_tmp = meta.with_name(meta.name + ".new")
    with arr_tmp.open("xb") as fh:
        np.savez_compressed(fh, X=X, Y=Y, Q=Q)
    m.to_csv(meta_tmp, index=False, compression="gzip")
    record["npz_sha256"] = sha256(arr_tmp)
    record["metadata_sha256"] = sha256(meta_tmp)
    os.replace(arr_tmp, arr)
    os.replace(meta_tmp, meta)
    atomic_json(audit, record)  # COMMIT MARKER WRITTEN LAST


def summarize(out, assignments, identity, expected):
    total = Counter()
    counts = Counter()
    role_windows = Counter()
    empties = Counter()
    for mmsi, role in assignments.items():
        arr, meta, audit = vessel_paths(out, role, mmsi)
        empty_audit = out / role / "empty" / f"mmsi_{mmsi}.audit.json"
        if audit.is_file() and arr.is_file() and meta.is_file():
            d = json.loads(audit.read_text())
            counts[role] += 1
            role_windows[role] += d["windows"]
            total["complete_vessels"] += 1
        elif empty_audit.is_file():
            d = json.loads(empty_audit.read_text())
            if d.get("identity_sha256") != identity:
                raise RuntimeError(f"Empty audit identity mismatch {empty_audit}")
            counts[role] += 1
            empties[role] += 1
            total["complete_vessels"] += 1
    report = {
        "status": "COMPLETE_SHARDS_PENDING_GEOGRAPHIC_AND_LABEL_QC"
                  if total["complete_vessels"] == expected else "PARTIAL_SHARDS_NOT_CERTIFIED",
        "updated_utc": utcnow(), "expected_vessels": expected,
        "processed_vessels": total["complete_vessels"],
        "processed_vessels_by_split": dict(counts),
        "empty_vessels_by_split": dict(empties),
        "windows_by_split": dict(role_windows),
        "future_target_alignment": "Nearest actual AIS within tolerance, not exact-grid truth",
        "geographical_qc": "NOT YET RUN ON EVERY WINDOW",
        "forecast_training_certified": False,
        "message": "Do not train until independent full-data quality/geographic audit and assembler.",
    }
    atomic_json(out / "export_summary.json", report)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--type", choices=sorted(VERSIONS), required=True)
    ap.add_argument("--root", type=Path, default=Path.home()/"AIS-PROJECT")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--max-vessels", type=int, default=2,
                    help="0=all remaining; default 2 for safe smoke test")
    ap.add_argument("--only-mmsi")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--history-max-age-s", type=int, default=120)
    ap.add_argument("--target-tolerance-s", type=int, default=20)
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()
    if args.max_vessels < 0 or args.stride < 1 or args.history_max_age_s < 0 or not 0 <= args.target_tolerance_s < 30:
        ap.error("Invalid --max-vessels, --stride or temporal settings")
    root = args.root.expanduser().resolve()
    assignments = freeze_split(root, args.type)
    expected = EXPECTED_VESSELS[args.type]
    if len(assignments) != expected:
        raise AssertionError(f"Frozen MMSI expected {expected}; got {len(assignments)}")
    out = (args.out or root/"data/processed"/args.type/OUT_BASENAME).expanduser().resolve()
    raw_parent = (root/"data/raw").resolve()
    if out in (root, root/"data/processed", raw_parent) or raw_parent in out.parents:
        raise ValueError("Unsafe output path")
    src_stage = root/"data/processed"/args.type/VERSIONS[args.type]/"_stage_raw_ready"
    src_archive = (root/"data/processed"/args.type/VERSIONS[args.type]).resolve()
    if src_archive == out or src_archive in out.parents:
        raise ValueError("Refusing to write within original offline archive")
    identity = new_identity(root, args.type, args.stride, args.history_max_age_s, args.target_tolerance_s)
    identity_sha = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    role_count = Counter(assignments.values())
    ordered = [(v, role) for role in ROLES for v in sorted(assignments) if assignments[v] == role]
    if args.only_mmsi:
        if args.only_mmsi not in assignments:
            raise ValueError("Requested MMSI absent from frozen assignment")
        ordered = [(args.only_mmsi, assignments[args.only_mmsi])]
    print("===== TAKT-M V10 CAUSAL SHARDED EXPORT =====", flush=True)
    print("Type:", args.type, "Frozen MMSIs:", dict(role_count), flush=True)
    print("Output:", out, flush=True)
    print("Raw source:", src_stage, flush=True)
    print("Training certification: NOT YET", flush=True)
    if args.preflight:
        print("PREFLIGHT PASSED: no files written")
        return
    if out.exists() and not out.is_dir():
        raise FileExistsError(f"Non-directory output path: {out}")
    if out.exists():
        identity_file = out/"build_identity.json"
        if not identity_file.is_file() or json.loads(identity_file.read_text()) != identity:
            raise RuntimeError("Existing output incompatible with code/config; choose NEW --out")
    else:
        out.mkdir(parents=True, exist_ok=False)
        atomic_json(out/"build_identity.json", identity)
        (out/"README.md").write_text(
            "# ST-Bi-Attention V10 causal sharded forecasting dataset\n\n"
            "Past-only geodesic input reconstruction, nearest measured AIS targets. "
            "This is NOT the retrospective TAKT-M reconstruction and NOT yet "
            "a certified training dataset.\n"
            "Each split/vessels/mmsi_*.npz contains X, Y, Q; corresponding "
            "metadata.csv.gz and audit.json confirm atomic completion.\n"
            "Must audit all measured targets, coastline edges, leakage and split assignments "
            "before assembling and training. Do not claim exact-grid target times.\n"
        )
    new_count=0
    for mmsi, role in ordered:
        stage = src_stage/f"mmsi_{mmsi}.csv"
        if not stage.is_file():
            raise FileNotFoundError(f"Raw staging missing for assigned MMSI {mmsi}: {stage}")
        paths = vessel_paths(out, role, mmsi)
        empty_path = out/role/"empty"/f"mmsi_{mmsi}.audit.json"
        existing = check_existing(paths, identity_sha, stage)
        if existing is not None:
            print(f"SKIP completed {role}/{mmsi}: {existing['windows']} windows", flush=True)
            continue
        if empty_path.exists():
            e = json.loads(empty_path.read_text())
            if (e.get("identity_sha256") != identity_sha or
                e.get("stage_bytes") != stage.stat().st_size or
                e.get("stage_mtime_ns") != stage.stat().st_mtime_ns):
                raise RuntimeError("Existing empty vessel audit incompatible")
            print(f"SKIP completed empty {role}/{mmsi}",flush=True)
            continue
        print(f"PROCESS {role}/{mmsi}",flush=True)
        raw = pd.read_csv(stage, low_memory=False, dtype={"MMSI":"string"})
        if raw.empty or "MMSI" not in raw.columns or set(raw.MMSI.dropna().str.strip().unique()) != {mmsi}:
            raise ValueError(f"Staging mixed/empty MMSI: {mmsi}")
        cleaned, quality = clean_online(raw, args.type)
        # A span shorter than the 139 intervals separating the first
        # history timestamp and last future timestamp cannot yield a 120/20
        # window. Allow 40 seconds of source-to-grid boundary slack.
        span_s = ((cleaned.TS.iloc[-1]-cleaned.TS.iloc[0]).total_seconds()
                  if len(cleaned) >= 2 else 0.0)
        if len(cleaned) < 2 or span_s < (HISTORY + HORIZON - 1)*60 - 40:
            X=np.empty((0,HISTORY,5),np.float32)
            Y=np.empty((0,HORIZON,2),np.float32)
            Q=np.empty((0,HISTORY),np.float32)
            md=pd.DataFrame()
            st={"windows_written":0,"reason":"insufficient AIS time span"}
        else:
            X,Y,Q,md,st=build(cleaned,mmsi,role,stride=args.stride,
                max_history_age_s=args.history_max_age_s,
                target_tolerance_s=args.target_tolerance_s)
        record={
            "version":VERSION,"identity_sha256":identity_sha,
            "MMSI":mmsi,"split":role,"windows":int(len(X)),
            "created_utc":utcnow(),"raw_staged_rows":int(len(raw)),
            "stage_bytes":stage.stat().st_size,
            "stage_mtime_ns":stage.stat().st_mtime_ns,
            "online_cleaning":quality,"window_audit":st,
            "latitude_longitude_coastline_validation": "PENDING",
            "forecast_training_certified":False,
        }
        if len(X):
            validate_sample(X,Y,Q,md,args.type,role,mmsi,args.target_tolerance_s)
            save_new(paths,X,Y,Q,md,record)
        else:
            empty_path.parent.mkdir(parents=True,exist_ok=True)
            atomic_json(empty_path,record)
        print(f"SAVED {role}/{mmsi}: {len(X)} windows",flush=True)
        new_count+=1
        if args.max_vessels and new_count >= args.max_vessels:
            break
    report=summarize(out,assignments,identity_sha,expected)
    print("===== EXPORT SUMMARY =====")
    print(json.dumps(report,indent=2))
    print("ORIGINAL DATASETS/MODELS: UNMODIFIED")
    print("TRAINING DATA CERTIFICATION: NOT YET COMPLETED")


if __name__=="__main__":
    main()
