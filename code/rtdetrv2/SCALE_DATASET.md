# rtdetrv2 — scale × dataset alignment

Common datasets: `visdrone`, `uavdt`, `tinyperson`, `dotav1`
Common scales: `small`, `large`

| Scale | Dataset | Native config / entry |
|-------|---------|------------------------|
| small | visdrone | `configs/rtdetrv2/rtdetrv2_yolo11p2_w1_mid_tail_light_dw_lgt_s3_postproj_lite_small_area_bias_weak_sqrt_6x_visdrone2019.yml` |
| small | uavdt | `configs/rtdetrv2/rtdetrv2_yolo11p2_w1_mid_tail_light_dw_lgt_s3_postproj_lite_small_area_bias_weak_sqrt_6x_uavdt.yml` |
| small | tinyperson | `configs/rtdetrv2/rtdetrv2_yolo11p2_w1_mid_tail_light_dw_lgt_s3_postproj_lite_small_area_bias_weak_sqrt_6x_tinyperson.yml` |
| small | dotav1 | `configs/rtdetrv2/rtdetrv2_yolo11p2_w1_mid_tail_light_dw_lgt_s3_postproj_lite_small_area_bias_weak_sqrt_6x_dotav1.yml` |
| large | visdrone | `configs/rtdetrv2/rtdetrv2_yolo11p2_w150_edheavy_dw_lgt_s3_postproj_lite_small_area_bias_weak_sqrt_12x_visdrone2019.yml` |
| large | uavdt | `configs/rtdetrv2/rtdetrv2_yolo11p2_w150_edheavy_dw_lgt_s3_postproj_lite_small_area_bias_weak_sqrt_12x_uavdt.yml` |
| large | tinyperson | `configs/rtdetrv2/rtdetrv2_yolo11p2_w150_edheavy_dw_lgt_s3_postproj_lite_small_area_bias_weak_sqrt_12x_tinyperson.yml` |
| large | dotav1 | `configs/rtdetrv2/rtdetrv2_yolo11p2_w150_edheavy_dw_lgt_s3_postproj_lite_small_area_bias_weak_sqrt_12x_dotav1.yml` |

## Notes
- `small` = 6x schedule; `large` = 12x schedule.

## Unified paths
- Data: `../dataset/<dataset>/` (shared at `code/dataset/`)
- Weights: `weights/<scale>/<dataset>/`
