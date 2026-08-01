#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
计算模型的参数量和FLOPs
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import sys

# add python path of PaddleDetection to sys.path
parent_path = os.path.abspath(os.path.join(__file__, *(['..'] * 2)))
sys.path.insert(0, parent_path)

import warnings
warnings.filterwarnings('ignore')

import paddle
from ppdet.core.workspace import load_config, merge_config
from ppdet.utils.cli import ArgsParser
from ppdet.utils.logger import setup_logger
from ppdet.engine import Trainer
from ppdet.utils.check import check_config

logger = setup_logger('get_model_info')


def count_parameters(model):
    """计算模型参数量"""
    total_params = 0
    trainable_params = 0
    
    for name, param in model.named_parameters():
        # PaddlePaddle中，param.shape是一个tuple
        num_params = 1
        for dim in param.shape:
            num_params *= dim
        
        total_params += num_params
        if not param.stop_gradient:
            trainable_params += num_params
    
    return total_params, trainable_params


def format_number(num):
    """格式化数字显示"""
    if num >= 1e9:
        return f"{num / 1e9:.2f}B"
    elif num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f}K"
    else:
        return f"{num:.0f}"


def get_model_info(config_file, weights=None, input_size=(640, 640), opt_dict=None):
    """获取模型信息（参数量和FLOPs）"""
    # 加载配置
    cfg = load_config(config_file)
    
    # 合并opt参数
    if opt_dict:
        merge_config(opt_dict)
    
    # 如果指定了权重文件，更新配置
    if weights:
        cfg.weights = weights
    
    check_config(cfg)
    
    # 创建训练器（用于加载模型）
    trainer = Trainer(cfg, mode='test')
    model = trainer.model
    
    # 设置为评估模式
    model.eval()
    
    # 计算参数量
    total_params, trainable_params = count_parameters(model)
    
    # 计算FLOPs - 使用trainer._flops方法（它内部使用paddleslim）
    gflops = 0
    try:
        from ppdet.core.workspace import create
        import re
        import logging
        from io import StringIO
        from contextlib import redirect_stdout, redirect_stderr
        
        # 创建数据加载器
        eval_dataset = create('EvalDataset')()
        worker_num = cfg.get('worker_num', 0) if hasattr(cfg, 'get') else 0
        eval_reader = create('EvalReader')(eval_dataset, worker_num)
        
        # 捕获所有输出
        stdout_capture = StringIO()
        stderr_capture = StringIO()
        log_capture = StringIO()
        
        root_logger = logging.getLogger()
        engine_logger = logging.getLogger('ppdet.engine')
        
        old_root_handlers = list(root_logger.handlers)
        old_engine_handlers = list(engine_logger.handlers)
        
        log_handler = logging.StreamHandler(log_capture)
        log_handler.setLevel(logging.INFO)
        root_logger.addHandler(log_handler)
        engine_logger.addHandler(log_handler)
        
        try:
            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                trainer._flops(eval_reader)
            
            all_output = (
                stdout_capture.getvalue() +
                stderr_capture.getvalue() +
                log_capture.getvalue()
            )
            
            # 从输出中提取FLOPs值
            patterns = [
                r'Model FLOPs\s*:\s*([\d.]+)\s*G',
                r'FLOPs\s*:\s*([\d.]+)\s*G',
            ]
            
            for pattern in patterns:
                matches = re.findall(pattern, all_output, re.IGNORECASE)
                if matches:
                    gflops = float(matches[-1])
                    logger.info(f"成功计算FLOPs: {gflops:.6f} GFLOPs")
                    break
            
        finally:
            root_logger.handlers = old_root_handlers
            engine_logger.handlers = old_engine_handlers
            stdout_capture.close()
            stderr_capture.close()
            log_capture.close()
                
    except Exception as e:
        logger.warning(f"计算FLOPs失败: {e}")
        import traceback
        logger.debug(traceback.format_exc())
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'gflops': gflops,
        'input_size': input_size
    }


def main():
    parser = ArgsParser()
    parser.add_argument(
        '--input_size',
        nargs=2,
        type=int,
        default=[640, 640],
        help='Input image size [height, width], default: [640, 640]'
    )
    args = parser.parse_args()
    
    if len(args.input_size) != 2:
        args.input_size = [640, 640]
    
    input_size = tuple(args.input_size)
    
    # 获取配置文件和权重
    config_file = args.config
    
    if not config_file:
        logger.error("请指定配置文件 (使用 -c 或 --config)")
        return 1
    
    # 从opt中提取weights参数
    weights = None
    if args.opt and isinstance(args.opt, dict):
        weights = args.opt.get('weights', None)
    
    logger.info(f"配置文件: {config_file}")
    if weights:
        logger.info(f"权重文件: {weights}")
    logger.info(f"输入尺寸: {input_size[0]}x{input_size[1]}")
    logger.info("正在计算模型信息...")
    
    try:
        info = get_model_info(config_file, weights, input_size, args.opt)
        
        # 输出结果
        print("\n" + "="*60)
        print("模型信息统计")
        print("="*60)
        print(f"输入尺寸:        {info['input_size'][0]}x{info['input_size'][1]}")
        print(f"总参数量:        {info['total_params']:,} ({format_number(info['total_params'])})")
        print(f"可训练参数量:    {info['trainable_params']:,} ({format_number(info['trainable_params'])})")
        if info['gflops'] > 0:
            print(f"FLOPs:           {info['gflops']:.2f} GFLOPs")
        else:
            print(f"FLOPs:           未计算")
        print("="*60 + "\n")
        
    except Exception as e:
        logger.error(f"计算模型信息时出错: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
