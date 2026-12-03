<div align="center">

<img src="assets/dernet-mark.svg" width="72" alt="DERNet">

# DERNet

### From Spatial to Spectral: An Efficient, Frequency-Guided Feature Representation Learner for Small Object Detection

Yuhan Rui · Shihan Qiao · Yibin Lou · Mingxi Yu · Yutong Wan · Yanqiao Chen · Dongsheng Hou · Zhen Cao · Athena Zhuoming Zhong · Qi Hao

[**arXiv:2606.23825**](https://arxiv.org/abs/2606.23825) · [**PDF**](https://arxiv.org/pdf/2606.23825) · [Highlights](#highlights) · [Results](#results) · [Quick Start](#quick-start) · [Detector Integrations](#detector-integrations) · [Citation](#citation)

<img src="paper/der-overview.png" alt="Overview of the DERNet frequency-guided framework with WDG, LGE, and FDHead modules" width="900">

<sub>Overview of the Decompose–Enhance–Reconstruct (DER) framework across the backbone, neck, and detection head.</sub>

</div>

## Highlights

Small objects suffer from severe feature scarcity because standard spatial-domain downsampling and feature fusion discard fine boundaries and high-frequency textures. **DERNet** shifts small object detection from spatial-only processing to **frequency-guided representation learning** through a unified **Decompose–Enhance–Reconstruct (DER)** operator:

- **Ultra-lightweight efficiency**: **DERNet-S** and **DERNet-M** cut parameters by **85.5%–86.2%**, GFLOPs by **38.4%–56.6%**, and model size by **>81%** relative to YOLOv11-S/M while delivering higher small-object accuracy and real-time throughput (**162 FPS** on A100, **22 FPS** on Jetson Nano for DERNet-S).
- **Consistent small-object gains**: Improves small-object $\text{AP}_s$ across every evaluated detector family (**+1.75 to +6.16 $\text{AP}_s$**) while simultaneously reducing localization, background, and missed-detection errors.
- **Plug-and-play across paradigms**: Transfers cleanly across CNN, mobile, Transformer, and oriented detectors—including **YOLO**, **RTMDet-R2**, **PP-PicoDet**, and **RT-DETR**—achieving up to **+9.4% mAP50** on VisDrone2019, **+7.6% mAP50** on TinyPerson, **+7.5% mAP50** on UAVDT, and **+4.0% mAP50** on DOTAv1 with fewer parameters and FLOPs.

## Core Modules

| Stage | Module | Role |
| --- | --- | --- |
| Backbone | **WDG** (Wavelet-Difference Gate) | Isolates and routes wavelet detail cues to preserve high-frequency information during downsampling. |
| Neck | **LGE / LGE-W** (Log-Gabor Enhancer) | Enhances directional structural patterns before multi-scale feature fusion, with a lightweight WTConv variant. |
| Head | **FDHead** (Frequency-Driven Head) | Leverages high-frequency cues to refine small-object localization and classification. |

## Results

Across-architecture comparison on **VisDrone2019**, **UAVDT**, **TinyPerson**, and **DOTAv1** (mAP50 in %, small-object $\text{AP}_s$ from TIDE evaluation; superscript `+` denotes DER-enhanced detectors):

| Model | VisDrone2019 Test | TinyPerson Test | Small $\text{AP}_s$ | Params (M) | GFLOPs |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv11-S | 31.1 | 22.2 | 12.57 | 9.4 | 21.6 |
| **DERNet-S** | **31.6** (+0.5) | **25.2** (+3.0) | **15.72** (+3.15) | **1.3** (-86.2%) | **13.3** (-38.4%) |
| YOLOv11-M | 35.3 | 23.9 | 16.13 | 20.0 | 67.7 |
| **DERNet-M** | **36.2** (+0.9) | **27.4** (+3.5) | **18.40** (+2.27) | **2.9** (-85.5%) | **29.4** (-56.6%) |
| RTMDet-R2-T | 30.9 | 24.0 | 16.06 | 6.2 | 27.7 |
| **RTMDet-R2-T+** | **35.8** (+4.9) | **30.4** (+6.4) | **20.10** (+4.04) | **4.5** (-27.4%) | **20.8** (-24.9%) |
| RTMDet-R2-S | 32.5 | 24.4 | 17.45 | 11.2 | 50.5 |
| **RTMDet-R2-S+** | **39.4** (+6.9) | **32.0** (+7.6) | **23.61** (+6.16) | **7.3** (-34.8%) | **38.3** (-24.2%) |
| PP-PicoDet-S | 24.5 | 13.2 | 8.67 | 3.5 | 2.2 |
| **PP-PicoDet-S+** | **25.1** (+0.6) | **14.9** (+1.7) | **10.91** (+2.24) | **2.7** (-22.9%) | **1.6** (-27.3%) |
| PP-PicoDet-L | 33.4 | 18.9 | 9.13 | 5.9 | 8.4 |
| **PP-PicoDet-L+** | **33.9** (+0.5) | **20.2** (+1.3) | **11.75** (+2.62) | **4.5** (-23.7%) | **6.6** (-21.4%) |
| RT-DETR-R18 | 30.1 | 11.7 | 23.85 | 20.1 | 61.2 |
| **RT-DETR-R18+** | 29.9 | **16.2** (+4.5) | **25.60** (+1.75) | **13.8** (-31.3%) | **45.4** (-25.8%) |
| RT-DETR-R50 | 39.5 | 18.1 | 30.04 | 42.8 | 137.5 |
| **RT-DETR-R50+** | 39.2 | **22.7** (+4.6) | **32.37** (+2.33) | **32.0** (-25.2%) | **89.1** (-35.2%) |

Additional highlights from [Section 5 of the paper](https://arxiv.org/html/2606.23825#S5):
- **UAVDT**: RT-DETR-R18+ improves Test mAP50 from 69.1% to **74.9% (+5.8%)**, and RT-DETR-R50+ improves from 84.3% to **88.2% (+3.9%)**.
- **DOTAv1**: RTMDet-R2-S+ improves Val mAP50 from 52.7% to **56.7% (+4.0%)**.
- **Edge & GPU deployment**: DERNet-S runs at **162 FPS** on NVIDIA A100 and **22 FPS** on NVIDIA Jetson Nano (3.4 MB model size).

## Quick Start

- [DERNet quick start](code/dernet/DERNET_README.md) — Install the bundled Ultralytics environment, verify model construction, and train/evaluate on VisDrone2019.
- [Multi-detector reproduction guide](code/README.md) — Environment setup, dataset preparation, and training/evaluation commands for all four detector frameworks.
- [Standalone core modules](corecode/Custom_Modules_Documentation.md) — Reference implementations and documentation for **WDG**, **LGE / LGE-W**, and **FDHead** for integrating DER into your own detector.

## Detector Integrations

| Detector | Framework | Codebase & Guide |
| --- | --- | --- |
| **DERNet** | PyTorch / Ultralytics | [`code/dernet`](code/dernet/DERNET_README.md) |
| **RT-DETR+** | PyTorch | [`code/rtdetrv2`](code/rtdetrv2/MODEL_INDEX.json) |
| **PP-PicoDet+** | PaddleDetection | [`code/picodet`](code/picodet/README.md) |
| **RTMDet-R2+** | MMRotate | [`code/rtmdet`](code/rtmdet/SCALE_DATASET.md) |

---

## Citation

If you find DERNet or the frequency-guided modules useful in your research, please cite:

```bibtex
@misc{rui2026dernet,
  title         = {From Spatial to Spectral: An Efficient, Frequency-Guided Feature Representation Learner for Small Object Detection},
  author        = {Rui, Yuhan and Qiao, Shihan and Lou, Yibin and Yu, Mingxi and Wan, Yutong and Chen, Yanqiao and Hou, Dongsheng and Cao, Zhen and Zhong, Athena Zhuoming and Hao, Qi},
  year          = {2026},
  eprint        = {2606.23825},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2606.23825},
  url           = {https://arxiv.org/abs/2606.23825}
}
```

## License

See the [root license](LICENSE) and the license and attribution files within the bundled upstream frameworks.
