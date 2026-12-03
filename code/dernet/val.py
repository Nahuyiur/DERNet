import warnings
warnings.filterwarnings('ignore')
import os
import argparse
import numpy as np
from prettytable import PrettyTable
from ultralytics import YOLO
from ultralytics.utils.torch_utils import model_info

DERNET_ROOT = os.path.dirname(os.path.abspath(__file__))


def get_weight_size(path):
    stats = os.stat(path)
    return f'{stats.st_size / 1024 / 1024:.1f}'

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True, help='Dataset name or YAML path')
    parser.add_argument('--model_path', type=str, required=True, help='Path to model weights')
    parser.add_argument('--split', type=str, default='test', help='Dataset split to evaluate')
    parser.add_argument('--imgsz', type=int, default=640, help='Input image size')
    parser.add_argument('--batch', type=int, default=1, help='Batch size')
    parser.add_argument('--project', type=str, default=None, help='Project directory')
    parser.add_argument('--name', type=str, default='exp', help='Experiment name')
    parser.add_argument('--device', help='Device for execution, e.g. cpu or 0')
    args = parser.parse_args()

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
    project = args.project or os.path.join(DERNET_ROOT, 'runs/test')

    model_path = args.model_path
    model = YOLO(model_path)
    result = model.val(
        data=data_yaml,
        device=args.device,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        project=project,
        name=args.name,
    )

    if model.task == 'detect':
        length = result.box.p.size
        model_names = list(result.names.values())
        preprocess_time_per_image = result.speed['preprocess']
        inference_time_per_image = result.speed['inference']
        postprocess_time_per_image = result.speed['postprocess']
        all_time_per_image = preprocess_time_per_image + inference_time_per_image + postprocess_time_per_image

        n_l, n_p, n_g, flops = model_info(model.model)

        model_info_table = PrettyTable()
        model_info_table.title = "Model Info"
        model_info_table.field_names = [
            "GFLOPs",
            "Parameters",
            "Preprocess time / image",
            "Inference time / image",
            "Postprocess time / image",
            "FPS (preprocess + inference + postprocess)",
            "FPS (inference)",
            "Model File Size",
        ]
        model_info_table.add_row([
            f'{flops:.1f}', f'{n_p:,}',
            f'{preprocess_time_per_image / 1000:.6f}s', f'{inference_time_per_image / 1000:.6f}s',
            f'{postprocess_time_per_image / 1000:.6f}s', f'{1000 / all_time_per_image:.2f}',
            f'{1000 / inference_time_per_image:.2f}', f'{get_weight_size(model_path)}MB',
        ])
        print(model_info_table)

        model_metrice_table = PrettyTable()
        model_metrice_table.title = "Model Metrice"
        model_metrice_table.field_names = ["Class Name", "Precision", "Recall", "F1-Score", "mAP50", "mAP75", "mAP50-95"]
        for idx in range(length):
            model_metrice_table.add_row([
                model_names[idx],
                f"{result.box.p[idx]:.4f}",
                f"{result.box.r[idx]:.4f}",
                f"{result.box.f1[idx]:.4f}",
                f"{result.box.ap50[idx]:.4f}",
                f"{result.box.all_ap[idx, 5]:.4f}",
                f"{result.box.ap[idx]:.4f}",
            ])
        model_metrice_table.add_row([
            "all(Average data)",
            f"{result.results_dict['metrics/precision(B)']:.4f}",
            f"{result.results_dict['metrics/recall(B)']:.4f}",
            f"{np.mean(result.box.f1[:length]):.4f}",
            f"{result.results_dict['metrics/mAP50(B)']:.4f}",
            f"{np.mean(result.box.all_ap[:length, 5]):.4f}",
            f"{result.results_dict['metrics/mAP50-95(B)']:.4f}",
        ])
        print(model_metrice_table)

        with open(result.save_dir / 'paper_data.txt', 'w+', errors="ignore", encoding="utf-8") as f:
            f.write(str(model_info_table))
            f.write('\n')
            f.write(str(model_metrice_table))

        print('-' * 20, f'Result saved to {result.save_dir}/paper_data.txt...', '-' * 20)
