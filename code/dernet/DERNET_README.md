# DERNet

Standalone release package. Dataset and weight paths are left empty; fill them in before use.

## Models

`head2 + LSDECD-DWTP2GateLite + LGTConv-Neck-Lite + WTConv-Internal + WDC-lite2`

| Scale | Config |
|-------|--------|
| small (s) | `ultralytics/cfg/models/yolo11s-head2-LSDECD-DWTP2GateLite-LGTConv-Neck-Lite-WTConv-Internal-WDC-lite2.yaml` |
| medium (m) | `ultralytics/cfg/models/yolo11m-head2-LSDECD-DWTP2GateLite-LGTConv-Neck-Lite-WTConv-Internal-WDC-lite2.yaml` |
| large (l) | `ultralytics/cfg/models/yolo11l-head2-LSDECD-DWTP2GateLite-LGTConv-Neck-Lite-WTConv-Internal-WDC-lite2.yaml` |
| large alt (P2/P3/P4) | `...-WDC-lite2-P2P3P4.yaml` |

## Before use

1. **Dataset paths**: edit `configs/datasets/*.yaml` (`path` / `train` / `val` / `test`)
2. **Weight paths**: set `WEIGHT=` in `scripts/run_test_*.sh`, or pass `--model_path` to `val.py`

Supported dataset names: `VisDrone2019` / `UAVDT` / `Tinyperson` / `Dotav1` / `SIMD`

## Train

```bash
sbatch scripts/run_train_s_visdrone.sh
sbatch scripts/run_train_l_visdrone.sh
sbatch scripts/run_train_m_uavdt.sh
```

Or:

```bash
python train.py --data VisDrone2019 \
  --model_cfg ultralytics/cfg/models/yolo11s-head2-LSDECD-DWTP2GateLite-LGTConv-Neck-Lite-WTConv-Internal-WDC-lite2.yaml \
  --name dernet_s_visdrone
```

## Test

```bash
# set WEIGHT=... in the script first
sbatch scripts/run_test_visdrone.sh
```
