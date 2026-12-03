# Reproduction guide

The repository bundles four detector integrations. Use one Python environment per subproject and run commands from the stated directory, since native configs and dataset paths are resolved by each framework.

| Integration | Environment entry point | Model and dataset configurations |
| --- | --- | --- |
| DERNet | [Editable install instructions](dernet/DERNET_README.md) | [Model YAMLs](dernet/ultralytics/cfg/models/) and [VisDrone data YAML](dernet/configs/datasets/visdrone.yaml) |
| RT-DETRv2-based integration | [requirements.txt](rtdetrv2/requirements.txt) | [Native config index](rtdetrv2/MODEL_INDEX.json) |
| PicoDet | [Baseline requirements](picodet/baseline/requirements.txt) / [improved requirements](picodet/improved/requirements.txt), plus a suitable PaddlePaddle installation (CPU check used 3.2.2) | [PicoDet guide](picodet/README.md) |
| RTMDet-R2 | [requirements.txt](rtmdet/requirements.txt), plus matching PyTorch, MMCV and MMDetection versions | [Native configs](rtmdet/configs/rtmdet-r2/) |

## Data and weights

Download the datasets separately. The paper evaluates VisDrone2019-DET, UAVDT, TinyPerson and DOTAv1. For DERNet, provide a YOLO detection dataset YAML and matching YOLO labels. RT-DETRv2 and PicoDet expect COCO-style JSON for the examples below. For RTMDet-R2, follow the dataset class, annotation format and split specified by its native config. Check whether that config uses horizontal or rotated boxes before converting annotations.

The examples assume you have edited the dataset paths in the selected native config or supplied a dataset YAML. Preserve the class ordering and dataset splits for the experiment you want to reproduce. Use your own checkpoint for evaluation. No checkpoint downloads are bundled.

## Framework entry points

### DERNet

Follow the [quick start](dernet/DERNET_README.md) for a no-data model check and a VisDrone training and evaluation recipe.

### RT-DETRv2-based integration

From `code/rtdetrv2`, choose the native config using [MODEL_INDEX.json](rtdetrv2/MODEL_INDEX.json). Set its referenced dataset config to point to your data. The example uses a fixed 640 × 640 evaluation resolution. See the [VisDrone-to-COCO converter](rtdetrv2/tools/convert_visdrone_to_coco.py) if starting with raw VisDrone annotations.

```bash
CONFIG=configs/rtdetrv2/rtdetrv2_yolo11p2_w1_mid_tail_light_dw_lgt_s3_postproj_lite_small_area_bias_weak_sqrt_6x_visdrone2019.yml
python tools/train.py -c "$CONFIG"
python tools/train.py -c "$CONFIG" -r /absolute/path/to/checkpoint.pth --test-only
```

### PicoDet

From `code/picodet/improved`, edit the [VisDrone dataset config](picodet/improved/configs/datasets/visdrone_custom.yml). Set `pretrain_weights` in the model YAML to a compatible local Paddle checkpoint, or set it to null to train from scratch. The baseline has its own matching configs in `code/picodet/baseline`.

```bash
CONFIG=configs/picodet/picodet_m_416_visdrone.yml
python tools/train.py -c "$CONFIG" --eval
python tools/eval.py -c "$CONFIG" -o weights=/absolute/path/to/best_model.pdparams
```

The Bash wrappers remain available for batch jobs. The training wrapper requires Bash 4 or newer.

### RTMDet-R2

From `code/rtmdet`, install the bundled project in its own environment with the versions in [requirements/mminstall.txt](rtmdet/requirements/mminstall.txt), then set the dataset fields in the selected config (including inherited configs).

```bash
CONFIG=configs/rtmdet-r2/visdrone/s-3x.py
python tools/train.py "$CONFIG"
python tools/test.py "$CONFIG" /absolute/path/to/checkpoint.pth
```

The examples document repository entry points. See the root README for the checks performed on each framework. RTMDet-R2 forward execution requires an environment with the compiled MMCV operators. The [paper's across-architecture study](https://arxiv.org/html/2606.23825#S5.SS2) and training appendix give the experimental model labels and settings. Match the actual native config before comparing numbers.
