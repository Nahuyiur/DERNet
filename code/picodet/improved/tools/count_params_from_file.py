#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从模型文件（.pdparams, .pdema等）计算参数量
"""
import os
import sys

# add python path of PaddleDetection to sys.path
parent_path = os.path.abspath(os.path.join(__file__, *(['..'] * 2)))
sys.path.insert(0, parent_path)

import paddle

def count_params_from_file(model_file):
    """从模型文件计算参数量"""
    if not os.path.exists(model_file):
        print(f"错误: 文件不存在: {model_file}")
        return None
    
    print(f"正在加载模型文件: {model_file}")
    
    try:
        # 加载模型参数
        params = paddle.load(model_file)
        
        total_params = 0
        param_details = []
        
        # 统计参数量
        for key, value in params.items():
            if hasattr(value, 'shape'):
                # 如果是Tensor
                shape = value.shape
                num_params = 1
                for dim in shape:
                    num_params *= dim
                total_params += num_params
                param_details.append({
                    'name': key,
                    'shape': shape,
                    'params': num_params
                })
            elif isinstance(value, dict):
                # 如果是嵌套字典（某些模型格式）
                for sub_key, sub_value in value.items():
                    if hasattr(sub_value, 'shape'):
                        shape = sub_value.shape
                        num_params = 1
                        for dim in shape:
                            num_params *= dim
                        total_params += num_params
                        param_details.append({
                            'name': f"{key}.{sub_key}",
                            'shape': shape,
                            'params': num_params
                        })
        
        return {
            'total_params': total_params,
            'param_details': param_details,
            'num_layers': len(param_details)
        }
    
    except Exception as e:
        print(f"错误: 加载模型文件失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def format_number(num):
    """格式化数字显示"""
    if num >= 1e9:
        return f"{num / 1e9:.4f}B"
    elif num >= 1e6:
        return f"{num / 1e6:.4f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.4f}K"
    else:
        return f"{num:.0f}"


def main():
    if len(sys.argv) < 2:
        print("用法: python count_params_from_file.py <model_file>")
        print("示例: python count_params_from_file.py output/picodet_l_640_visdrone/9.pdema")
        sys.exit(1)
    
    model_file = sys.argv[1]
    
    result = count_params_from_file(model_file)
    
    if result is None:
        sys.exit(1)
    
    # 输出结果
    print("\n" + "="*80)
    print("模型参数量统计")
    print("="*80)
    print(f"模型文件:        {model_file}")
    print(f"总参数量:        {result['total_params']:,} ({format_number(result['total_params'])})")
    print(f"参数层数:        {result['num_layers']}")
    print("="*80)
    
    # 显示前10个最大的参数层
    sorted_params = sorted(result['param_details'], key=lambda x: x['params'], reverse=True)
    print("\n前10个参数量最大的层:")
    print("-"*80)
    print(f"{'层名称':<50} {'形状':<25} {'参数量':<15}")
    print("-"*80)
    for i, param in enumerate(sorted_params[:10]):
        shape_str = 'x'.join(map(str, param['shape']))
        print(f"{param['name']:<50} {shape_str:<25} {param['params']:>12,} ({format_number(param['params'])})")
    
    print("="*80 + "\n")


if __name__ == '__main__':
    main()

