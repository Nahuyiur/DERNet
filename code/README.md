# Code Usage Guide

## Important notice (read first)

**Datasets and weights cannot be uploaded due to file-size limits; they will be added later.**

This release currently contains code and configs only.

---

This directory contains four small-object detection methods. Model scales and dataset names are aligned for fair comparison.

## Layout

```text
├── dataset/          # shared data root (used by all methods; empty for now)
├── dernet/           # DERNet 
├── rtdetrv2/         # RT-DETRv2
├── picodet/          # PicoDet
└── rtmdet/           # RTMDet-R2
```


---

## Naming convention

| Name | Meaning |
|------|---------|
| `small` / `large` | Two model scales |
| `visdrone` / `uavdt` / `tinyperson` / `dotav1` | Four datasets |

Scale mapping per method:

| Method | small | large |
|--------|-------|-------|
| dernet | YOLO11s | YOLO11l |
| rtdetrv2 | 6x configs | 12x configs |
| picodet | `m_416` | `l_640` |
| rtmdet | `s-3x` | `rtmdet-r-l-3x` |

See each method's `SCALE_DATASET.md`, or:

```text
<method>/configs/train/{small,large}/{visdrone,uavdt,tinyperson,dotav1}/
```

---

## Prepare data

Put data **only** under `dataset/` with these directory names:

```text
dataset/
├── visdrone/
├── uavdt/
├── tinyperson/
└── dotav1/
```

Recommended layout per dataset:

```text
<name>/
├── images/{train,val,test}/
├── annotations/instances_{train,val,test}.json   # COCO (picodet / rtdetrv2)
└── labels/{train,val,test}/                      # YOLO txt (dernet, optional)
```

---

## Environment

Each method needs its own environment:

| Method | Suggested env | Dependency entry |
|--------|---------------|------------------|
| dernet | your conda env | `dernet/pyproject.toml` / Ultralytics |
| rtdetrv2 | your PyTorch env | `rtdetrv2/requirements.txt` |
| picodet | your conda env | `picodet/*/requirements.txt` (PaddleDetection) |
| rtmdet | your mmrotate / mmdet env | `rtmdet/requirements.txt`, `setup.py` |

Configure CUDA for the corresponding framework, then run commands from that method's root directory.

---

## 1. DERNet

```bash
cd dernet
# Train: scripts/run_train_{s|l}_{visdrone|uavdt|tinyperson|dota}.sh
bash scripts/run_train_s_visdrone.sh

# Or call directly
python train.py \
  --data VisDrone2019 \
  --model_cfg ultralytics/cfg/models/yolo11s-head2-LSDECD-DWTP2GateLite-LGTConv-Neck-Lite-WTConv-Internal-WDC-lite2.yaml \
  --name dernet_s_visdrone

# Eval
bash scripts/run_test_visdrone.sh
# or: python val.py --data VisDrone2019 ...
```

- `--data`: `VisDrone2019` / `UAVDT` / `Tinyperson` / `Dotav1`
- Data YAML: `configs/datasets/*.yaml` (paths to `../../../dataset/<name>`)
- Scale: `s` / `l` in script names = small / large (`m` = medium)

---

## 2. RT-DETRv2

```bash
cd rtdetrv2
pip install -r requirements.txt

# Train (example: small + visdrone)
python tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_yolo11p2_w1_mid_tail_light_dw_lgt_s3_postproj_lite_small_area_bias_weak_sqrt_6x_visdrone2019.yml

# Eval only (provide your own weights)
python tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_yolo11p2_w1_mid_tail_light_dw_lgt_s3_postproj_lite_small_area_bias_weak_sqrt_6x_visdrone2019.yml \
  -r /path/to/ema_inference.pth \
  --test-only
```

- Data paths in `configs/dataset/*.yml` point to `../dataset/<name>/...`
- Eight experiment configs match `SCALE_DATASET.md` / `MODEL_INDEX.json`
- Weight slots: `weights/{small,large}/<dataset>/`

---

## 3. PicoDet

Two code variants:

- `baseline/`: vanilla PicoDet
- `improved/`: frequency-enhanced (main paper variant)

```bash
cd picodet/improved   # or baseline
# activate your picodet conda env

# Recommended: select scale + dataset via script
./run_train.sh --model picodet_m_416 --dataset visdrone    # small
./run_train.sh --model picodet_l_640 --dataset visdrone    # large

# Dataset keys: visdrone | tinyperson | dotav1 | uavdt

# Batch eval
./run_test.sh --datasets visdrone
```

- Data configs: `configs/datasets/*_custom.yml` etc., with `../../dataset/...`
- Or pass a combined config: `-c configs/.tmp/picodet_m_416_visdrone.yml`
- Packaged weights (when available): `{baseline,improved}/{small,large}/{visdrone,uavdt,tinyperson,dotav1}.pdparams`

---

## 4. RTMDet-R2

```bash
cd rtmdet
# install mmrotate / repo deps first

# Train small + visdrone
python tools/train.py configs/rtmdet-r2/visdrone/s-3x.py

# Train large + visdrone
python tools/train.py configs/rtmdet-r2/visdrone/rtmdet-r-l-3x.py

# Eval
python tools/test.py configs/rtmdet-r2/visdrone/s-3x.py /path/to/checkpoint.pth
```

- `data_root` is set to `../dataset/<name>/`
- For other datasets, replace `visdrone` with `uavdt` / `tinyperson` / `dotav1`
- Extra `t-3x` (tiny) configs exist outside the main small/large table

---

## Quick reference: train entrypoints

| Method | Example: small + visdrone |
|--------|---------------------------|
| dernet | `bash scripts/run_train_s_visdrone.sh` |
| rtdetrv2 | `python tools/train.py -c configs/rtdetrv2/..._6x_visdrone2019.yml` |
| picodet | `cd improved && ./run_train.sh --model picodet_m_416 --dataset visdrone` |
| rtmdet | `python tools/train.py configs/rtmdet-r2/visdrone/s-3x.py` |

Swap `s` / `m_416` / `6x` / `s-3x` for the large counterparts, and swap `visdrone` for other dataset names, to cover all 2×4 combinations.

---

## Weight slots

Each method reserves:

```text
<method>/weights/{small,large}/{visdrone,uavdt,tinyperson,dotav1}/
```

Place checkpoints there to match `SCALE_DATASET.md`. Weights will be released later due to file-size limits.

---

## FAQ

1. **Data not found**  
   Ensure files are under `dataset/<name>/` and you launch commands from the method root (relative paths depend on cwd).

2. **PicoDet paths**  
   Run from `picodet/baseline` or `picodet/improved` (not `picodet/` root); configs use `../../dataset/...`.

3. **DERNet labels**  
   YOLO training needs `labels/`. If you only have COCO JSON, convert to YOLO txt or set `path/train/val` in `configs/datasets/*.yaml`.

4. **Scale / dataset mapping**  
   Use each method's `SCALE_DATASET.md` and `configs/train/`.
