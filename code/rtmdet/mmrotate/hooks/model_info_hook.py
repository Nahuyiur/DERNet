# Copyright (c) OpenMMLab. All rights reserved.
"""Hook to print model information periodically during training."""
import os
import subprocess
import sys
from pathlib import Path

from mmengine.hooks import Hook
from mmengine.runner import Runner

from mmrotate.registry import HOOKS


@HOOKS.register_module()
class ModelInfoHook(Hook):
    """Hook to print model information every N epochs.
    
    This hook will call get_model_info.py to display model parameters,
    FLOPs, and other information at specified intervals.
    """
    
    priority = 'LOW'  # Execute after checkpoint saving
    
    def __init__(self,
                 interval=10,
                 mode='train',
                 shape=(1024, 1024),
                 config_path=None):
        """Initialize the hook.
        
        Args:
            interval (int): Interval (in epochs) to print model info.
            mode (str): Model mode, 'train' or 'eval'. Default: 'train'.
            shape (tuple): Input shape for FLOPs calculation. Default: (1024, 1024).
            config_path (str): Path to config file. If None, will try to get from runner.
        """
        self.interval = interval
        self.mode = mode
        self.shape = shape
        self.config_path = config_path
    
    def after_save_checkpoint(self, runner: Runner, checkpoint: dict) -> None:
        """Called after checkpoint is saved.
        
        Args:
            runner: The runner instance.
            checkpoint: The checkpoint dict that was saved.
        """
        current_epoch = runner.epoch
        
        # Only print at specified interval
        if current_epoch % self.interval == 0:
            self._print_model_info(runner, current_epoch)
    
    def after_train_epoch(self, runner: Runner) -> None:
        """Called after each training epoch (fallback if checkpoint not saved).
        
        Args:
            runner: The runner instance.
        """
        current_epoch = runner.epoch
        
        # Only print at specified interval if checkpoint wasn't saved
        if current_epoch % self.interval == 0:
            # Check if checkpoint was saved (by checking if file exists)
            work_dir = runner.work_dir
            if work_dir:
                checkpoint_files = list(Path(work_dir).glob('*.pth'))
                if not checkpoint_files:
                    # No checkpoint saved, print anyway
                    self._print_model_info(runner, current_epoch)
    
    def _print_model_info(self, runner: Runner, current_epoch: int) -> None:
        """Print model information.
        
        Args:
            runner: The runner instance.
            current_epoch: Current epoch number.
        """
        # Get config path
        config_path = self.config_path
        if config_path is None:
            config_path = runner.cfg.filename if hasattr(runner.cfg, 'filename') else None
        
        if config_path is None:
            runner.logger.warning('ModelInfoHook: Cannot get config path, skipping model info output.')
            return
        
        # Get latest checkpoint path
        checkpoint_path = None
        work_dir = runner.work_dir
        if work_dir:
            # Find the latest checkpoint
            checkpoint_files = sorted(
                Path(work_dir).glob('*.pth'),
                key=lambda x: x.stat().st_mtime if x.exists() else 0,
                reverse=True
            )
            if checkpoint_files:
                checkpoint_path = str(checkpoint_files[0])
        
        # Build command
        project_root = Path(__file__).parent.parent.parent
        script_path = project_root / 'tools' / 'analysis_tools' / 'get_model_info.py'
        
        cmd = [
            sys.executable, '-u', str(script_path),
            config_path,
            '--shape', str(self.shape[0]), str(self.shape[1]),
            '--mode', self.mode
        ]
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            cmd.extend(['--checkpoint', checkpoint_path])
        
        # Execute command
        try:
            runner.logger.info('\n' + '='*70)
            runner.logger.info(f'Model Information at Epoch {current_epoch}')
            runner.logger.info('='*70)
            
            result = subprocess.run(
                cmd,
                cwd=str(project_root),
                capture_output=True,
                text=True,
                check=False
            )
            
            if result.returncode == 0:
                runner.logger.info(result.stdout)
            else:
                runner.logger.warning(f'Failed to get model info: {result.stderr}')
            
            runner.logger.info('='*70 + '\n')
        except Exception as e:
            runner.logger.warning(f'ModelInfoHook error: {e}')

