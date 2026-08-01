#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
组合模型配置和数据集配置
直接处理YAML文件内容，避免自定义标签问题
"""
import sys
import os
import re
from pathlib import Path

def get_relative_path(target_path, base_dir):
    """
    计算从 base_dir 到 target_path 的相对路径
    
    Args:
        target_path: 目标文件的完整路径
        base_dir: 参考目录（输出文件所在目录）
    """
    import os
    target_path = os.path.abspath(target_path).replace('\\', '/')
    base_dir = os.path.abspath(base_dir).replace('\\', '/')
    
    # 获取目标文件的目录
    target_dir = os.path.dirname(target_path)
    
    # 计算相对路径
    try:
        rel_path = os.path.relpath(target_path, base_dir).replace('\\', '/')
        return rel_path
    except:
        # 如果无法计算相对路径，返回绝对路径
        return target_path

def combine_configs(model_config_path, dataset_config_path, output_path):
    """
    组合模型配置和数据集配置
    
    直接读取文件内容，合并 _BASE_ 列表，然后合并文件内容
    """
    # 读取模型配置文件
    with open(model_config_path, 'r', encoding='utf-8') as f:
        model_content = f.read()
    
    # 读取数据集配置文件
    with open(dataset_config_path, 'r', encoding='utf-8') as f:
        dataset_content = f.read()
    
    # 获取输出目录
    output_dir = os.path.dirname(output_path)
    
    # 获取相对路径（从输出文件所在目录指向数据集配置文件）
    dataset_rel_path = get_relative_path(dataset_config_path, output_dir)
    dataset_rel_path = dataset_rel_path.replace('\\', '/')
    
    # 查找模型配置中的 _BASE_ 部分
    base_pattern = r'_BASE_:\s*\[(.*?)\]'
    match = re.search(base_pattern, model_content, re.DOTALL)
    
    if match:
        # 找到 _BASE_ 列表
        base_content = match.group(1)
        # 提取现有的 BASE 项
        base_items = []
        for line in base_content.split('\n'):
            line = line.strip()
            if line and not line.startswith('#'):
                # 移除引号和逗号
                item = line.rstrip(',').strip().strip('\'"')
                if item:
                    base_items.append(item)
        
        # 将数据集配置添加到开头
        if dataset_rel_path not in base_items:
            base_items.insert(0, dataset_rel_path)
        
        # 重新构建 _BASE_ 部分
        new_base = '_BASE_: [\n'
        for item in base_items:
            new_base += f"  '{item}',\n"
        new_base += ']'
        
        # 替换原有的 _BASE_ 部分
        model_content = re.sub(base_pattern, new_base, model_content, flags=re.DOTALL)
    else:
        # 没有 _BASE_，创建一个新的
        new_base = f"_BASE_: [\n  '{dataset_rel_path}',\n]\n\n"
        model_content = new_base + model_content
    
    # 提取数据集配置中除了 _BASE_ 以外的内容
    dataset_lines = dataset_content.split('\n')
    dataset_body = []
    in_base = False
    base_depth = 0
    
    for line in dataset_lines:
        stripped = line.strip()
        if '_BASE_:' in line and '[' in line:
            in_base = True
            base_depth = line.count('[') - line.count(']')
            continue
        if in_base:
            base_depth += line.count('[') - line.count(']')
            if base_depth <= 0:
                in_base = False
            continue
        if not stripped.startswith('#') or stripped:  # 保留注释和空行
            dataset_body.append(line)
    
    # 合并：模型配置 + 数据集配置（除了 _BASE_）
    dataset_body_text = '\n'.join(dataset_body).strip()
    if dataset_body_text:
        combined_content = model_content.rstrip() + '\n\n' + dataset_body_text + '\n'
    else:
        combined_content = model_content
    
    # 写入输出文件
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(combined_content)
    
    return output_path

def main():
    if len(sys.argv) != 4:
        print(f"用法: {sys.argv[0]} <model_config> <dataset_config> <output_config>")
        sys.exit(1)
    
    model_config = sys.argv[1]
    dataset_config = sys.argv[2]
    output_config = sys.argv[3]
    
    # 检查文件是否存在
    if not os.path.exists(model_config):
        print(f"错误: 模型配置文件不存在: {model_config}")
        sys.exit(1)
    
    if not os.path.exists(dataset_config):
        print(f"错误: 数据集配置文件不存在: {dataset_config}")
        sys.exit(1)
    
    # 组合配置
    combine_configs(model_config, dataset_config, output_config)
    print(f"配置已组合保存到: {output_config}")

if __name__ == '__main__':
    main()
