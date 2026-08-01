import torch

from yolo11_backbone_pack.backbones.yolo11_p2_backbone import YOLO11P2Backbone


def main():
    model = YOLO11P2Backbone(in_chans=3, width_mult=1.0, return_stages=("p3", "p4", "p5"))
    model.eval()

    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        outs = model(x)

    print("num_outs:", len(outs))
    for i, y in enumerate(outs):
        print(i, tuple(y.shape))


if __name__ == "__main__":
    main()
