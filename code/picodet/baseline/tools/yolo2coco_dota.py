#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLO格式转COCO格式的转换脚本（适用于DOTA数据集）
用法:
    python tools/yolo2coco_dota.py \
        --yolo_dir /path/to/yolo_dataset \
        --output_dir /path/to/output \
        --classes_file classes.txt (可选)
"""
import os
import cv2
import json
import argparse
from tqdm import tqdm
from pathlib import Path

# DOTA数据集的标准类别（15个类别）
DOTA_CLASSES = [
    'plane',
    'ship',
    'storage-tank',
    'baseball-diamond',
    'tennis-court',
    'basketball-court',
    'ground-track-field',
    'harbor',
    'bridge',
    'large-vehicle',
    'small-vehicle',
    'helicopter',
    'roundabout',
    'soccer-ball-field',
    'swimming-pool'
]


def load_classes(classes_file=None):
    """加载类别列表"""
    if classes_file and os.path.exists(classes_file):
        with open(classes_file, 'r', encoding='utf-8') as f:
            classes = [line.strip() for line in f if line.strip()]
        print(f"从文件加载 {len(classes)} 个类别: {classes_file}")
        return classes
    else:
        print(f"使用默认的 DOTA 类别列表（{len(DOTA_CLASSES)} 个类别）")
        return DOTA_CLASSES


def yolo2coco(yolo_dir, output_dir, split='train', classes=None):
    """
    将YOLO格式转换为COCO格式
    
    Args:
        yolo_dir: YOLO格式数据集目录，应该包含 images/ 和 labels/ 子目录
        output_dir: 输出目录
        split: 数据集分割名称 (train/val/test)
        classes: 类别列表
    """
    if classes is None:
        classes = DOTA_CLASSES
    
    # 定义路径
    images_dir = os.path.join(yolo_dir, 'images', split)
    labels_dir = os.path.join(yolo_dir, 'labels', split)
    
    # 如果 images/{split} 不存在，尝试直接使用 images 目录
    if not os.path.exists(images_dir):
        images_dir = os.path.join(yolo_dir, 'images')
        if not os.path.exists(images_dir):
            raise ValueError(f"图片目录不存在: {images_dir}")
    
    # 如果 labels/{split} 不存在，尝试直接使用 labels 目录
    if not os.path.exists(labels_dir):
        labels_dir = os.path.join(yolo_dir, 'labels')
        if not os.path.exists(labels_dir):
            raise ValueError(f"标签目录不存在: {labels_dir}")
    
    print(f"图片目录: {images_dir}")
    print(f"标签目录: {labels_dir}")
    
    # 创建输出目录
    output_images_dir = os.path.join(output_dir, 'images', split)
    output_annotations_dir = os.path.join(output_dir, 'annotations')
    os.makedirs(output_images_dir, exist_ok=True)
    os.makedirs(output_annotations_dir, exist_ok=True)
    
    # 初始化COCO格式数据结构
    dataset = {
        'info': {
            'description': 'DOTA v1 Dataset (converted from YOLO format)',
            'version': '1.0',
            'year': 2024
        },
        'licenses': [],
        'images': [],
        'annotations': [],
        'categories': []
    }
    
    # 添加类别信息（COCO格式中类别ID从1开始）
    for i, cls_name in enumerate(classes, 1):
        dataset['categories'].append({
            'id': i,
            'name': cls_name,
            'supercategory': 'none'
        })
    
    # 获取所有图片文件
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(Path(images_dir).glob(f'*{ext}')))
        image_files.extend(list(Path(images_dir).glob(f'*{ext.upper()}')))
    
    if len(image_files) == 0:
        raise ValueError(f"在 {images_dir} 中未找到图片文件")
    
    print(f"找到 {len(image_files)} 张图片")
    
    # 处理每张图片
    ann_id = 0
    image_id = 0
    
    for img_path in tqdm(image_files, desc=f"转换 {split} 数据集"):
        # 读取图片获取尺寸
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"警告: 无法读取图片 {img_path}，跳过")
                continue
            height, width, _ = img.shape
        except Exception as e:
            print(f"错误: 读取图片失败 {img_path}: {e}，跳过")
            continue
        
        # 复制图片到输出目录
        img_filename = img_path.name
        output_img_path = os.path.join(output_images_dir, img_filename)
        try:
            import shutil
            shutil.copy2(str(img_path), output_img_path)
        except Exception as e:
            print(f"警告: 复制图片失败 {img_path}: {e}")
        
        # 添加图片信息到COCO格式（使用数字ID）
        image_id += 1
        dataset['images'].append({
            'id': image_id,
            'width': width,
            'height': height,
            'file_name': img_filename
        })
        
        # 读取对应的标签文件
        label_path = os.path.join(labels_dir, f"{img_path.stem}.txt")
        
        if not os.path.exists(label_path):
            # 如果没有标签文件，跳过标注（只保留图片信息）
            continue
        
        # 解析YOLO格式标签
        with open(label_path, 'r', encoding='utf-8') as f:
            label_lines = f.readlines()
        
        for line in label_lines:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) < 5:
                continue
            
            try:
                cls_idx = int(parts[0])  # YOLO格式中类别ID从0开始
                x_center = float(parts[1])
                y_center = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])
            except (ValueError, IndexError) as e:
                print(f"警告: 解析标签失败 {label_path}, 行: {line}, 错误: {e}")
                continue
            
            # YOLO格式转COCO格式 (归一化坐标 -> 像素坐标)
            # YOLO格式: (x_center, y_center, width, height) 归一化到[0,1]
            # COCO格式: (x_min, y_min, width, height) 像素坐标
            
            x_min = (x_center - w / 2) * width
            y_min = (y_center - h / 2) * height
            bbox_width = w * width
            bbox_height = h * height
            
            # 确保坐标在有效范围内
            x_min = max(0, x_min)
            y_min = max(0, y_min)
            bbox_width = min(bbox_width, width - x_min)
            bbox_height = min(bbox_height, height - y_min)
            
            if bbox_width <= 0 or bbox_height <= 0:
                continue
            
            # COCO格式中类别ID从1开始（YOLO从0开始，所以需要+1）
            coco_cls_id = cls_idx + 1
            
            # 确保类别ID有效
            if coco_cls_id < 1 or coco_cls_id > len(classes):
                print(f"警告: 无效的类别ID {cls_idx}（在 {label_path} 中），跳过")
                continue
            
            # 计算面积
            area = bbox_width * bbox_height
            
            # 添加标注
            ann_id += 1
            dataset['annotations'].append({
                'id': ann_id,
                'image_id': image_id,
                'category_id': coco_cls_id,
                'bbox': [x_min, y_min, bbox_width, bbox_height],  # [x, y, width, height]
                'area': area,
                'iscrowd': 0,
                'segmentation': [
                    [x_min, y_min, x_min + bbox_width, y_min,
                     x_min + bbox_width, y_min + bbox_height, x_min, y_min + bbox_height]
                ]  # 矩形分割（4个顶点）
            })
    
    # 保存COCO格式的JSON文件
    output_json = os.path.join(output_annotations_dir, f'instances_{split}.json')
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    
    print(f"\n转换完成!")
    print(f"  图片数量: {len(dataset['images'])}")
    print(f"  标注数量: {len(dataset['annotations'])}")
    print(f"  类别数量: {len(dataset['categories'])}")
    print(f"  输出文件: {output_json}")
    
    return output_json


def main():
    parser = argparse.ArgumentParser(description='将YOLO格式数据集转换为COCO格式')
    parser.add_argument('--yolo_dir', type=str, required=True,
                        help='YOLO格式数据集目录（应包含images/和labels/子目录）')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出目录（COCO格式）')
    parser.add_argument('--split', type=str, default='train',
                        choices=['train', 'val', 'test'],
                        help='数据集分割名称')
    parser.add_argument('--classes_file', type=str, default=None,
                        help='类别文件路径（每行一个类别名，可选）')
    parser.add_argument('--all_splits', action='store_true',
                        help='转换所有分割（train, val, test）')
    
    args = parser.parse_args()
    
    # 加载类别列表
    classes = load_classes(args.classes_file)
    
    # 转换数据集
    if args.all_splits:
        splits = ['train', 'val', 'test']
        for split in splits:
            try:
                print(f"\n{'='*60}")
                print(f"转换 {split} 数据集")
                print(f"{'='*60}")
                yolo2coco(args.yolo_dir, args.output_dir, split=split, classes=classes)
            except ValueError as e:
                print(f"跳过 {split}: {e}")
            except Exception as e:
                print(f"转换 {split} 时出错: {e}")
                import traceback
                traceback.print_exc()
    else:
        yolo2coco(args.yolo_dir, args.output_dir, split=args.split, classes=classes)


if __name__ == '__main__':
    main()

