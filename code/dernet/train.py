import warnings, os, argparse

warnings.filterwarnings('ignore')
from ultralytics import YOLO

DERNET_ROOT = os.path.dirname(os.path.abspath(__file__))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True, help='Dataset name or YAML path')
    parser.add_argument('--model_cfg', type=str, required=True, help='Model config YAML')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--name', type=str, default='exp')
    parser.add_argument('--device', help='Device for execution, e.g. cpu or 0')
    args = parser.parse_args()

    # YAML under configs/datasets; images under shared code/dataset/
    dataset_map = {
        'VisDrone2019': os.path.join(DERNET_ROOT, 'configs/datasets/visdrone.yaml'),
        'UAVDT': os.path.join(DERNET_ROOT, 'configs/datasets/uavdt.yaml'),
        'Tinyperson': os.path.join(DERNET_ROOT, 'configs/datasets/tinyperson.yaml'),
        'Dotav1': os.path.join(DERNET_ROOT, 'configs/datasets/dotav1.yaml'),
        'SIMD': os.path.join(DERNET_ROOT, 'configs/datasets/simd.yaml'),
    }
    data_yaml = dataset_map.get(args.data, args.data)
    if not os.path.isfile(data_yaml):
        parser.error(f'dataset YAML not found: {data_yaml}; pass --data /path/to/dataset.yaml')

    model = YOLO(args.model_cfg)
    model.train(
        data=data_yaml,
        device=args.device,
        cache=False,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        close_mosaic=0,
        workers=4,
        optimizer='SGD',
        amp=False,
        project=os.path.join(DERNET_ROOT, 'runs/train'),
        name=args.name,
    )
