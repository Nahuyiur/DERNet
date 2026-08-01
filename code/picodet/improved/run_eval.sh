#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

[ -f "${HOME}/.bashrc" ] && source "${HOME}/.bashrc"
command -v conda &>/dev/null && conda activate picodet  # set your env name

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH=$CUDA_HOME/bin:$PATH

# 优先使用 conda 环境中的 cuDNN 库
if [ -n "$CONDA_PREFIX" ]; then
    export CUDNN_ROOT=$CONDA_PREFIX
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:$LD_LIBRARY_PATH
    if [ -d "$CONDA_PREFIX/lib/python3.8/site-packages/nvidia/cudnn/lib" ]; then
        export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.8/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
    fi
fi
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64:$LD_LIBRARY_PATH

# 设置使用的 GPU（单卡）
export CUDA_VISIBLE_DEVICES=0

# 配置文件路径
# 默认使用验证集（val）
CONFIG="configs/picodet/picodet_l_640_visdrone.yml"
# 如需使用测试集（test），取消下面的注释
# CONFIG="configs/picodet/picodet_l_640_visdrone_test.yml"

# 模型权重路径（从配置文件中读取或通过参数指定）
MODEL_WEIGHT=${1:-best_model}

# 根据权重名称确定完整路径
if [ "${MODEL_WEIGHT}" == "best_model" ]; then
    WEIGHT_PATH="output/best_model.pdparams"
else
    WEIGHT_PATH="output/${MODEL_WEIGHT}.pdparams"
fi

if [ "$1" != "" ]; then
    CONFIG_OVERRIDE="-o weights=${WEIGHT_PATH}"
else
    CONFIG_OVERRIDE=""
fi

echo "=========================================="
echo "评估模型"
echo "=========================================="
echo "配置文件: ${CONFIG}"
echo "模型权重: ${WEIGHT_PATH}"
echo ""

# ==========================================
# 0. 输出模型信息（参数量和GFLOPS）
# ==========================================
echo "----------------------------------------"
echo "[0/2] 计算模型信息（参数量和GFLOPS）"
echo "----------------------------------------"

python tools/get_model_info.py -c ${CONFIG} \
    -o weights=${WEIGHT_PATH} \
    --input_size 640 640

MODEL_INFO_EXIT_CODE=$?
if [ $MODEL_INFO_EXIT_CODE -ne 0 ]; then
    echo ""
    echo "⚠ 模型信息计算失败，继续执行评估..."
fi

# ==========================================
# 1. 评估模型（在验证集/测试集上测试）
# ==========================================
echo ""
echo "----------------------------------------"
echo "[1/2] 评估模型"
echo "----------------------------------------"
# 默认使用验证集（images/val）
# 如需使用测试集，请使用上面的测试集配置文件

# 方法1: 使用配置文件中的weights路径（推荐）
# 配置文件中的weights已设置为: output/best_model.pdparams
python tools/eval.py -c ${CONFIG} ${CONFIG_OVERRIDE}

# 方法2: 指定特定的checkpoint路径
# python tools/eval.py -c ${CONFIG} \
#     -o weights=output/best_model.pdparams

# 方法3: 指定特定epoch的checkpoint
# python tools/eval.py -c ${CONFIG} \
#     -o weights=output/299.pdparams

# ==========================================
# 其他可选参数
# ==========================================
# --classwise: 显示每个类别的AP和绘制P-R曲线
# python tools/eval.py -c ${CONFIG} --classwise

# --output_eval: 指定评估结果输出目录
# python tools/eval.py -c ${CONFIG} --output_eval output_eval

# --save_prediction_only: 只保存预测结果，不计算mAP
# python tools/eval.py -c ${CONFIG} --save_prediction_only

