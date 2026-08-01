#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DOTA数据集转换脚本
从 YOLO 格式转换为 COCO 格式
"""
import os
import sys

# 添加工具目录到路径
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(script_dir, 'tools'))

# 设置路径（YOLO 源放到项目 dataset/DOTAv1_yolo 或设置 DOTA_YOLO_SOURCE）
YOLO_SOURCE = os.environ.get(
    "DOTA_YOLO_SOURCE", os.path.join(script_dir, "dataset", "DOTAv1_yolo"))
OUTPUT_DIR = os.path.join(script_dir, "dataset", "DOTA")

def main():
    print("="*70)
    print("DOTA数据集转换")
    print("="*70)
    print()
    print(f"源目录: {YOLO_SOURCE}")
    print(f"输出目录: {OUTPUT_DIR}")
    print()
    
    # 检查源目录
    if not os.path.exists(YOLO_SOURCE):
        print(f"✗ 错误: 源目录不存在: {YOLO_SOURCE}")
        print()
        print("请检查路径是否正确。")
        return 1
    
    print("✓ 源目录存在")
    print()
    
    # 检查目录内容
    print("检查目录内容...")
    try:
        items = os.listdir(YOLO_SOURCE)
        print(f"找到 {len(items)} 个文件/目录")
        for item in items[:10]:
            item_path = os.path.join(YOLO_SOURCE, item)
            if os.path.isdir(item_path):
                print(f"  [目录] {item}/")
            else:
                try:
                    size = os.path.getsize(item_path) / (1024**2)
                    print(f"  [文件] {item} ({size:.2f} MB)")
                except:
                    print(f"  [文件] {item}")
        if len(items) > 10:
            print(f"  ... (还有 {len(items) - 10} 项)")
    except Exception as e:
        print(f"✗ 读取目录失败: {e}")
        return 1
    
    print()
    
    # 导入转换函数
    try:
        from yolo2coco_dota import yolo2coco, DOTA_CLASSES
    except ImportError as e:
        print(f"✗ 导入转换模块失败: {e}")
        return 1
    
    print("="*70)
    print("开始转换")
    print("="*70)
    print()
    
    # 转换所有分割
    success_count = 0
    for split in ['train', 'val', 'test']:
        try:
            print(f"\n{'-'*70}")
            print(f"转换 {split} 数据集")
            print(f"{'-'*70}")
            yolo2coco(YOLO_SOURCE, OUTPUT_DIR, split=split, classes=DOTA_CLASSES)
            print(f"✓ {split} 转换完成")
            success_count += 1
        except ValueError as e:
            print(f"⚠ 跳过 {split}: {e}")
        except Exception as e:
            print(f"✗ {split} 转换失败: {e}")
            import traceback
            traceback.print_exc()
    
    print()
    print("="*70)
    if success_count > 0:
        print(f"✓ 转换完成！({success_count} 个分割)")
    else:
        print("⚠ 没有成功转换任何分割")
    print("="*70)
    print()
    print(f"输出目录: {OUTPUT_DIR}")
    print()
    print("可以使用以下命令训练（在本项目根目录）:")
    print("  ./run_train.sh --dataset dotav1 --model picodet_l_640")
    print()
    
    return 0 if success_count > 0 else 1

if __name__ == '__main__':
    sys.exit(main())


