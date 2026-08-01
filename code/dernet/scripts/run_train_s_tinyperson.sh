#!/bin/bash
#SBATCH -o train_s_tinyperson.%j.log
#SBATCH --partition=a100
#SBATCH --qos=a100
#SBATCH -J dernet_s_tinyperson
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_LAUNCH_BLOCKING=1
export TORCH_CUDNN_V8_API_ENABLED=1
export CUDA_CACHE_DISABLE=1

# optional: set CUDA_HOME if needed
# export CUDA_HOME=
# export PATH=$CUDA_HOME/bin:$PATH
# export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

source ~/.bashrc
conda activate dernet  # set your env name
nvidia-smi

DERNET="$(cd "$(dirname "$0")/.." && pwd)"
python "$DERNET/train.py" \
  --data "Tinyperson" \
  --model_cfg "$DERNET/ultralytics/cfg/models/yolo11s-head2-LSDECD-DWTP2GateLite-LGTConv-Neck-Lite-WTConv-Internal-WDC-lite2.yaml" \
  --name "dernet_s_tinyperson"
