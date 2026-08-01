#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

[ -f "${HOME}/.bashrc" ] && source "${HOME}/.bashrc"
command -v conda &>/dev/null && conda activate picodet  # set your env name

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH=$CUDA_HOME/bin:$PATH

if [ -n "$CONDA_PREFIX" ]; then
    export CUDNN_ROOT=$CONDA_PREFIX
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:$LD_LIBRARY_PATH
    if [ -d "$CONDA_PREFIX/lib/python3.8/site-packages/nvidia/cudnn/lib" ]; then
        export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.8/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
    fi
fi
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64:$LD_LIBRARY_PATH

export CUDA_VISIBLE_DEVICES=0

CONFIG="configs/picodet/picodet_l_640_visdrone.yml"
INFER_DIR="${INFER_DIR:-${SCRIPT_DIR}/../../dataset/visdrone/images/val}"

python tools/infer.py -c ${CONFIG} \
    -o weights=output/picodet_l_640_visdrone/best_model \
    --infer_dir="${INFER_DIR}" \
    --draw_threshold=0.5 \
    --output_dir=output_infer/visdrone_val
