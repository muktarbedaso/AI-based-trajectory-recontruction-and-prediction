# TAKT-M v5 reconstructed passenger trajectory archive

Three frozen, vessel-disjoint partitions: `train/`, `val/`, `test/`.
Each contains `vessels/mmsi_<MMSI>.csv.gz` (exact 60-second grid) and
`ungridded/mmsi_<MMSI>.csv.gz` (short retained source fragments).
`audit/` records graph, geographical, AKI and hybrid decisions.

**Not yet model-ready**: retrospective interpolation and CTMTR may use future data.
Build 120-history / 20-future windows with origin-specific as-of raw AIS
selection, processing and `CONTEXT_LATEST_TS <= forecast origin` gating.
Never treat estimated/reconstructed positions as independently measured
evaluation ground truth. Test vessel groups remain frozen and separate.

GitHub: check AIS data redistribution/license requirements; use Git LFS
or an appropriate research repository for large datasets.
