# DERNet quick start

DERNet is the YOLO-style implementation. Use the bundled Ultralytics fork because it registers the frequency-guided blocks used by the model YAMLs.

## Install

From the repository root, in a dedicated Python environment with the PyTorch build appropriate for your hardware:

```bash
cd code/dernet
python -m pip install -e .
```

## Check model construction

Run these commands from `code/dernet`. This check builds DERNet-S from its YAML and runs a CPU forward pass with synthetic input. It requires neither data nor weights.

```bash
MODEL=ultralytics/cfg/models/yolo11s-head2-LSDECD-DWTP2GateLite-LGTConv-Neck-Lite-WTConv-Internal-WDC-lite2.yaml
python - "$MODEL" <<'PY'
import sys
import torch
from ultralytics import YOLO

model = YOLO(sys.argv[1]).model.eval()
with torch.inference_mode():
    prediction, _ = model(torch.zeros(1, 3, 256, 256))
assert torch.isfinite(prediction).all()
print(tuple(prediction.shape))
PY
```

## Train and evaluate on VisDrone2019

1. Extract the original VisDrone2019-DET train and val archives into one directory. Optionally extract the labeled test-dev archive for `--split test`. Run `python scripts/prepare_visdrone.py /path/to/extracted /path/to/converted` to write YOLO images and labels.
2. Copy [the dataset YAML](configs/datasets/visdrone.yaml) and set its `path` to the absolute dataset directory. Adjust split paths to match your conversion.
3. After defining `MODEL` above, run:

```bash
DATA=/absolute/path/to/visdrone.yaml
python train.py --data "$DATA" --model_cfg "$MODEL" --name dernet_s_visdrone
python val.py --data "$DATA" --model_path runs/train/dernet_s_visdrone/weights/best.pt --split val
```

Training and evaluation use local datasets and checkpoints. If a run directory with the same name exists, use the checkpoint path printed by training. For DERNet-M, use the corresponding `yolo11m-…-WDC-lite2.yaml` in [model configurations](ultralytics/cfg/models/). To use another dataset, supply its own YOLO dataset YAML with the correct splits and class order.
