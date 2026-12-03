<div align="center">

<img src="assets/dernet-mark.svg" width="72" alt="">

# DERNet

### From Spatial to Spectral: An Efficient, Frequency-Guided Feature Representation Learner for Small Object Detection

Yuhan Rui · Shihan Qiao · Yibin Lou · Mingxi Yu · Yutong Wan · Yanqiao Chen · Dongsheng Hou · Zhen Cao · Athena Zhuoming Zhong · Qi Hao

[**arXiv:2606.23825**](https://arxiv.org/abs/2606.23825) · [PDF](https://arxiv.org/pdf/2606.23825) · [Quick start](#quick-start) · [Detector integrations](#detector-integrations) · [Citation](#citation)

<img src="paper/der-overview.png" alt="Figure 3 from the paper showing the WDG, LGE, and FDHead insertion points in the backbone, neck, and head" width="900">

<sub>Figure 3 · Frequency-guided modules in the backbone, neck and detection head.</sub>

</div>

Small objects lose fine spatial detail during downsampling and feature fusion. DERNet uses a **Decompose–Enhance–Reconstruct (DER)** operator to preserve or recover frequency cues at three stages of the detector.

| Stage | Module | Role |
| --- | --- | --- |
| Backbone | **WDG** · Wavelet-Difference Gate | Uses wavelet detail to gate feature refinement during downsampling. |
| Neck | **LGE / LGE-W** · Log-Gabor Enhancer | Enhances directional detail before fusion, with a WTConv variant. |
| Head | **FDHead** · Frequency-Driven Head | Uses high-frequency cues to guide box regression. |

### Paper results

| Model | VisDrone2019 test mAP50 (%) | Parameters |
| --- | ---: | ---: |
| DERNet-S | 31.6 | 1.3M |
| DERNet-M | 36.2 | 2.9M |

See [Section 5 of the paper](https://arxiv.org/html/2606.23825#S5) for evaluation protocols and comparisons.

## Quick start

- [DERNet quick start](code/dernet/DERNET_README.md) · Install, check the model and train on VisDrone2019.
- [Reproduction guide](code/README.md) · Set up and run each detector.

Bring your own datasets and pretrained checkpoints.

## Detector integrations

| Implementation | Framework | Starting point | Verified in this checkout |
| --- | --- | --- | --- |
| **DERNet** | PyTorch / Ultralytics | [Quick start](code/dernet/DERNET_README.md) | S/M synthetic CPU forward |
| **RT-DETRv2-based integration** | PyTorch | [Model index](code/rtdetrv2/MODEL_INDEX.json) | VisDrone 6x synthetic CPU forward at 640 px |
| **PicoDet** | PaddleDetection | [Baseline and DER-enhanced variants](code/picodet/README.md) | Baseline and improved VisDrone M-416 synthetic CPU forward |
| **RTMDet-R2** | MMRotate | [Configurations](code/rtmdet/SCALE_DATASET.md) | All eight T/S dataset configs resolved with MMEngine |

> [!NOTE]
> The CPU checks use synthetic inputs. With 10 classes, the current DERNet-S/M YAMLs instantiate approximately 1.53M and 3.43M parameters, respectively. Benchmark metrics for the checked-in configs have not been reproduced.

Each integration has its own dependencies and insertion points. The [paper's architecture study](https://arxiv.org/html/2606.23825#S5.SS2) uses experimental model labels that do not always match repository directory names. See [the implementation guide](code/README.md) for the available configurations and verification scope.

For the original module reference files and naming, see [`corecode/`](corecode/Custom_Modules_Documentation.md). The detector subprojects contain their own integrated implementations.

---

## Citation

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

## Licenses

See the [root license](LICENSE) and the license and attribution files within the bundled upstream projects.
