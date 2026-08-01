# RT-DETRv2 Final Eight-Model Paper Release

This directory is a self-contained code/configuration/weight snapshot for the
two final model scales evaluated on VisDrone2019, UAVDT, TinyPerson, and
DOTA-v1.

## Included model scales

| Scale | Architecture tag | Epoch schedule | Parameters | FLOPs at 640x640 |
| --- | --- | ---: | ---: | ---: |
| Small | `w1_mid_tail_light_dw_lgt_s3_postproj_lite_small_area_bias_weak_sqrt` | 72 | about 13.85M | about 44.3G |
| Large | `w150_edheavy_dw_lgt_s3_postproj_lite_small_area_bias_weak_sqrt` | 144 | about 34.58M | about 90.7G |

Each dataset directory under `weights/` contains:

- `checkpoint_full.pth`: the original experiment checkpoint, including raw
  model, EMA, optimizer, scaler, and scheduler state.
- `ema_inference.pth`: a compact EMA-only checkpoint for evaluation and
  deployment. It also records the SHA-256 of its source full checkpoint.

Exact config/weight mappings and checkpoint provenance are recorded in
`MODEL_INDEX.json`. File hashes are recorded in `SHA256SUMS`.

## Important DOTA-v1 large-model provenance note

The current large DOTA-v1 output directory was reused after the original
144-epoch run. Its original full-run `best.pth` and `last.pth` were overwritten
by a later four-epoch run. Consequently, both packaged large/DOTA-v1 weight
files have `last_epoch=3` and correspond to that later run. The original
144-epoch log reached a best validation AP of 0.158048 at epoch 141, but that
checkpoint is no longer present. The release owner explicitly approved
packaging the surviving epoch-3 checkpoint. This exception is marked as
`accepted_overwritten_short_run` in `MODEL_INDEX.json`.

The other seven packaged full checkpoints were checked against their internal
`date`, `last_epoch`, model state, and EMA state.

## Directory layout

```text
configs/              Eight final configs and every YAML include they require
src/                  Complete model, data, optimizer, and solver source tree
tools/                Training, evaluation, profiling, and export entry points
references/deploy/    PyTorch and deployment examples
weights/              Original full checkpoints and EMA inference checkpoints
provenance/           Successful Slurm logs and per-output JSON training logs
scripts/              Checkpoint inspection and EMA export utilities
MODEL_INDEX.json      Machine-readable config/weight mapping and metadata
SHA256SUMS            Integrity hashes for every packaged file except itself
```

Datasets are not included. The four files under `configs/dataset/` preserve the
absolute paths used by the original experiments; replace `img_folder` and
`ann_file` with paths valid on the target system.

## Environment

Install the recorded Python dependencies in a clean environment:

```bash
python -m pip install -r requirements.txt
```

The original training environment was named `rtdetrv2` and is no longer
present on the source system. The checkpoints were successfully inspected and
the EMA files were exported with PyTorch 2.5.1 on CPU.

## Evaluation

Example for the small VisDrone2019 model:

```bash
python tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_yolo11p2_w1_mid_tail_light_dw_lgt_s3_postproj_lite_small_area_bias_weak_sqrt_6x_visdrone2019.yml \
  -r weights/small/visdrone2019/ema_inference.pth \
  --test-only
```

The same command pattern applies to the other seven entries in
`MODEL_INDEX.json`.

## Single-image PyTorch inference

```bash
python references/deploy/rtdetrv2_torch.py \
  -c configs/rtdetrv2/rtdetrv2_yolo11p2_w150_edheavy_dw_lgt_s3_postproj_lite_small_area_bias_weak_sqrt_12x_visdrone2019.yml \
  -r weights/large/visdrone2019/ema_inference.pth \
  -f /path/to/image.jpg \
  -d cuda:0
```

## Checkpoint inspection and integrity verification

```bash
python scripts/inspect_checkpoint.py weights/large/dotav1/checkpoint_full.pth
sha256sum -c SHA256SUMS
```

## License

The upstream project license is included as `LICENSE`. See
`UPSTREAM_README.md` for the original RT-DETRv2 project documentation.
