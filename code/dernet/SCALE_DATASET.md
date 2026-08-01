# dernet — scale × dataset alignment

Common datasets: `visdrone`, `uavdt`, `tinyperson`, `dotav1`
Common scales: `small`, `large`

| Scale | Dataset | Native config / entry |
|-------|---------|------------------------|
| small | visdrone | `ultralytics/cfg/models/yolo11s-head2-LSDECD-DWTP2GateLite-LGTConv-Neck-Lite-WTConv-Internal-WDC-lite2.yaml + scripts/run_train_s_visdrone.sh` |
| small | uavdt | `ultralytics/cfg/models/yolo11s-head2-LSDECD-DWTP2GateLite-LGTConv-Neck-Lite-WTConv-Internal-WDC-lite2.yaml + scripts/run_train_s_uavdt.sh` |
| small | tinyperson | `ultralytics/cfg/models/yolo11s-head2-LSDECD-DWTP2GateLite-LGTConv-Neck-Lite-WTConv-Internal-WDC-lite2.yaml + scripts/run_train_s_tinyperson.sh` |
| small | dotav1 | `ultralytics/cfg/models/yolo11s-head2-LSDECD-DWTP2GateLite-LGTConv-Neck-Lite-WTConv-Internal-WDC-lite2.yaml + scripts/run_train_s_dota.sh` |
| large | visdrone | `ultralytics/cfg/models/yolo11l-head2-LSDECD-DWTP2GateLite-LGTConv-Neck-Lite-WTConv-Internal-WDC-lite2.yaml + scripts/run_train_l_visdrone.sh` |
| large | uavdt | `ultralytics/cfg/models/yolo11l-head2-LSDECD-DWTP2GateLite-LGTConv-Neck-Lite-WTConv-Internal-WDC-lite2.yaml + scripts/run_train_l_uavdt.sh` |
| large | tinyperson | `ultralytics/cfg/models/yolo11l-head2-LSDECD-DWTP2GateLite-LGTConv-Neck-Lite-WTConv-Internal-WDC-lite2.yaml + scripts/run_train_l_tinyperson.sh` |
| large | dotav1 | `ultralytics/cfg/models/yolo11l-head2-LSDECD-DWTP2GateLite-LGTConv-Neck-Lite-WTConv-Internal-WDC-lite2.yaml + scripts/run_train_l_dota.sh` |

## Notes
- Native scales also include medium (`yolo11m` + `run_train_m_*.sh`).
- Extra dataset `simd` kept under `configs/datasets/simd.yaml`.

## Unified paths
- Data: `../dataset/<dataset>/` (shared at `code/dataset/`)
- Weights: `weights/<scale>/<dataset>/`
