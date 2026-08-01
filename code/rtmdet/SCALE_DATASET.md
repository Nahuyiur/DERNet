# rtmdet — scale × dataset alignment

Common datasets: `visdrone`, `uavdt`, `tinyperson`, `dotav1`
Common scales: `small`, `large`

| Scale | Dataset | Native config / entry |
|-------|---------|------------------------|
| small | visdrone | `configs/rtmdet-r2/visdrone/s-3x.py` |
| small | uavdt | `configs/rtmdet-r2/uavdt/s-3x.py` |
| small | tinyperson | `configs/rtmdet-r2/tinyperson/s-3x.py` |
| small | dotav1 | `configs/rtmdet-r2/dotav1/s-3x.py` |
| large | visdrone | `configs/rtmdet-r2/visdrone/rtmdet-r-l-3x.py` |
| large | uavdt | `configs/rtmdet-r2/uavdt/rtmdet-r-l-3x.py` |
| large | tinyperson | `configs/rtmdet-r2/tinyperson/rtmdet-r-l-3x.py` |
| large | dotav1 | `configs/rtmdet-r2/dotav1/rtmdet-r-l-3x.py` |

## Notes
- `small` = `s-3x`; `large` = `rtmdet-r-l-3x`.
- Native also has `t-3x` (tiny) under each dataset folder.

## Unified paths
- Data: `../dataset/<dataset>/` (shared at `code/dataset/`)
- Weights: `weights/<scale>/<dataset>/`
