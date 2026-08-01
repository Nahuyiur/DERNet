#!/bin/bash
#SBATCH -o test_tinyperson.%j.log
#SBATCH --partition=a100
#SBATCH --qos=a100
#SBATCH -J dernet_test_tinyperson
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
# fill in trained weight path before running
WEIGHT=

python "$DERNET/val.py" \
  --data "Tinyperson" \
  --model_path "$WEIGHT"
