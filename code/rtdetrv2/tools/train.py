"""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import os 
import sys 
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import argparse

from src.misc import dist_utils
from src.misc.pil_utils import configure_pil_max_image_pixels
from src.core import YAMLConfig, yaml_utils
from src.solver import TASKS


def main(args, ) -> None:
    """main
    """
    # Datasets like DOTA may contain extremely large images. Pillow's default
    # safety limit can raise DecompressionBombError during crop-based augs.
    configure_pil_max_image_pixels(args.pil_max_image_pixels)

    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)

    assert not all([args.tuning, args.resume]), \
        'Only support from_scrach or resume or tuning at one time'

    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update({k: v for k, v in args.__dict__.items() \
        if k not in ['update', ] and v is not None})

    cfg = YAMLConfig(args.config, **update_dict)
    print('cfg: ', cfg.__dict__)

    solver = TASKS[cfg.yaml_cfg['task']](cfg)
    
    if args.test_only:
        solver.val()
    else:
        solver.fit()

    dist_utils.cleanup()
    

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    
    # priority 0
    parser.add_argument('-c', '--config', type=str, required=True)
    parser.add_argument('-r', '--resume', type=str, help='resume from checkpoint')
    parser.add_argument('-t', '--tuning', type=str, help='tuning from checkpoint')
    parser.add_argument('-d', '--device', type=str, help='device',)
    parser.add_argument('--seed', type=int, help='exp reproducibility')
    # Default enable AMP to reduce GPU memory usage. Use --no-amp to disable.
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument('--use-amp', dest='use_amp', action='store_true', default=True, help='enable auto mixed precision (default)')
    amp_group.add_argument('--no-amp', dest='use_amp', action='store_false', help='disable auto mixed precision')
    parser.add_argument('--output-dir', type=str, help='output directoy')
    parser.add_argument('--summary-dir', type=str, help='tensorboard summry')
    # Use default=None so YAML / -u can control it unless explicitly set on CLI.
    parser.add_argument('--test-only', action='store_true', default=None,)

    # priority 1
    parser.add_argument('-u', '--update', nargs='+', help='update yaml config')

    # env
    parser.add_argument('--print-method', type=str, default='builtin', help='print method')
    parser.add_argument('--print-rank', type=int, default=0, help='print rank id')

    parser.add_argument(
        '--pil-max-image-pixels',
        type=str,
        default=os.getenv('RTDETR_PIL_MAX_IMAGE_PIXELS', None),
        help='PIL.Image.MAX_IMAGE_PIXELS override; set "none" to disable. '
             'If unset, defaults to a large value suitable for remote-sensing imagery.',
    )

    parser.add_argument('--local-rank', type=int, help='local rank id')
    args = parser.parse_args()

    main(args)
