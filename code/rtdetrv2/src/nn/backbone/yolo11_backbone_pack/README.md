# YOLO11 Backbone Pack (for RT-DETRv2 integration)

这个目录是从当前 Ultralytics-YOLO11 工程中**抽取/精简**出来的 backbone 相关代码，目标是：你可以把整个目录复制到 RT-DETRv2 工程里，再在那边按其 registry/config 方式接入。

## 包含内容
- `modules/conv.py`: `autopad`, `Conv`, `DWConv`
- `modules/block_min.py`: `Bottleneck`, `C2f`, `C3`, `C3k`, `C3k2`, `SPPF`, `Attention/PSA/PSABlock`, `C2PSA`
- `modules/wdc_block.py`: `RepCDC`, `WDC_Block`, `C3k2_WDC`
- `modules/faster_block.py`: `DropPath`(本地实现，避免 timm), `Partial_conv3`, `Faster_Block`, `C3k_Faster`, `C3k2_Faster`
- `backbones/yolo11_p2_backbone.py`: 按你当前 YAML backbone（P2-focused）写的 backbone，默认输出 P3/P4/P5 三尺度特征
- `smoke_test.py`: 运行一次 forward，打印输出 shapes

## 在 RT-DETRv2 里怎么用（示例）
1) 把整个 `yolo11_backbone_pack/` 复制到 RT-DETRv2 工程（比如放到 `rtdetrv2/models/backbones/` 或任意你喜欢的位置）。
2) 在 RT-DETRv2 的 backbone registry 里 import：

```python
from yolo11_backbone_pack.backbones.yolo11_p2_backbone import YOLO11P2Backbone
```

3) forward 输出是 `list[Tensor]`，默认顺序对应 `[P3, P4, P5]`（stride 8/16/32）。

> 你如果需要 P2 也可以：构造时传 `return_stages=("p2","p3","p4","p5")`。

## 依赖
- 仅依赖 `torch`。

