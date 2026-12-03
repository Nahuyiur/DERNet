#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"


# Override with: export CUDA_HOME=...
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH=$CUDA_HOME/bin:$PATH

# 优先使用 conda 环境中的 cuDNN 库（放在前面，确保优先级）
if [ -n "$CONDA_PREFIX" ]; then
    # 设置 CUDNN_ROOT 环境变量
    export CUDNN_ROOT=$CONDA_PREFIX
    
    # 先添加 conda 环境的 lib 路径（优先级最高，包含完整的 cuDNN 库）
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:$LD_LIBRARY_PATH
    
    # 然后添加 nvidia-cudnn 包的路径（作为备用）
    if [ -d "$CONDA_PREFIX/lib/python3.8/site-packages/nvidia/cudnn/lib" ]; then
        export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.8/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
    fi
fi
# 然后添加系统 CUDA 库路径（放在后面，优先级较低）
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64:$LD_LIBRARY_PATH

# 输出 LD_LIBRARY_PATH 用于调试（仅前500个字符）
echo "LD_LIBRARY_PATH (first 500 chars): ${LD_LIBRARY_PATH:0:500}"

command -v nvidia-smi &>/dev/null && nvidia-smi || true

# 设置使用的 GPU（单卡）
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# ==========================================
# 模型配置映射（模型名称 -> 配置文件路径）
# ==========================================
if (( BASH_VERSINFO[0] < 4 )); then
    echo "This launcher requires Bash 4 or newer. You can also run tools/train.py with a native YAML." >&2
    exit 2
fi
declare -A MODEL_MAP
MODEL_MAP["picodet_l_640"]="configs/models/picodet_l_640.yml"
MODEL_MAP["picodet_m_416_ultra_lite"]="configs/models/picodet_m_416ultra_lite.yml"
MODEL_MAP["picodet_m_416"]="configs/models/picodet_m_416.yml"

# ==========================================
# 数据集配置映射（数据集名称 -> 配置文件路径）
# ==========================================
declare -A DATASET_MAP
DATASET_MAP["visdrone"]="configs/datasets/visdrone_custom.yml"
DATASET_MAP["tinyperson"]="configs/datasets/tinyperson_custom.yml"
DATASET_MAP["dotav1"]="configs/datasets/dotav1_custom.yml"
DATASET_MAP["uavdt"]="configs/datasets/uavdt_detection.yml"

# ==========================================
# 预训练权重映射（快捷名称 -> 权重文件路径）
# ==========================================
PRETRAIN_DIR="${SCRIPT_DIR}/../pretrained"
declare -A PRETRAIN_MAP
PRETRAIN_MAP["picodet_l_640"]="${PRETRAIN_DIR}/01_coco_picodet_l_640_lcnet.pdparams"
PRETRAIN_MAP["picodet_m_416"]="${PRETRAIN_DIR}/01_coco_picodet_m_416_lcnet.pdparams"
PRETRAIN_MAP["picodet_m_416_ultra_lite"]="${PRETRAIN_DIR}/01_coco_picodet_m_416_lcnet.pdparams"

# ==========================================
# 在脚本内部直接指定模型和数据集
# 修改这里的值来选择模型和数据集
# ==========================================
SELECTED_MODEL="picodet_m_416" # 可选: picodet_l_640, picodet_m_416_ultra_lite, picodet_m_416
SELECTED_DATASET="visdrone"    # 仅四数据集: visdrone, tinyperson, dotav1, uavdt（数据在项目 dataset/ 下）


# 显示帮助信息
show_help() {
    echo "用法: $0 [--model MODEL] [--dataset DATASET] [-c CONFIG] [-h] [其他选项...]"
    echo ""
    echo "参数说明:"
    echo "  --model MODEL            模型名称（默认: ${DEFAULT_MODEL}）"
    echo "  --dataset DATASET        数据集名称（默认: ${DEFAULT_DATASET}）"
    echo "  -c, --config CONFIG      完整配置文件路径（可选，覆盖 --model 和 --dataset）"
    echo "  -h, --help               显示此帮助信息"
    echo "  --pretrain PRETRAIN      预训练权重快捷名称或路径（覆盖配置文件中的设置）"
    echo "  --multi-gpu              使用多卡训练（需要指定 CUDA_VISIBLE_DEVICES）"
    echo "  --resume CHECKPOINT      从检查点恢复训练"
    echo "  --vdl                    启用 VisualDL 监控"
    echo "  --vdl-logdir DIR         VisualDL 日志目录（默认: vdl_log_dir/scalar）"
    echo ""
    echo "可用模型:"
    for key in "${!MODEL_MAP[@]}"; do
        echo "  $key -> ${MODEL_MAP[$key]}"
    done | sort
    echo ""
    echo "可用数据集:"
    for key in "${!DATASET_MAP[@]}"; do
        echo "  $key -> ${DATASET_MAP[$key]}"
    done | sort
    echo ""
    echo "预训练权重快捷名称:"
    for key in "${!PRETRAIN_MAP[@]}"; do
        echo "  $key -> ${PRETRAIN_MAP[$key]}"
    done | sort
    echo ""
    echo "示例:"
    echo "  # 使用脚本内部指定的模型和数据集（默认：${SELECTED_MODEL} + ${SELECTED_DATASET}）"
    echo "  $0"
    echo ""
    echo "  # 通过命令行参数覆盖脚本内部的设置"
    echo ""
    echo "  # 指定模型和数据集"
    echo "  $0 --model picodet_l_640 --dataset visdrone"
    echo "  $0 --model picodet_l_640 --dataset tinyperson"
    echo "  $0 --model picodet_l_640 --dataset dotav1"
    echo "  $0 --model picodet_l_640 --dataset uavdt"
    echo "  $0 --model picodet_m_416 --dataset visdrone"
    echo "  $0 --model picodet_m_416 --dataset tinyperson"
    echo "  $0 --model picodet_m_416 --dataset dotav1"
    echo "  $0 --model picodet_m_416 --dataset uavdt"
    echo ""
    echo "  # 只指定模型（使用默认数据集）"
    echo "  $0 --model picodet_m_416"
    echo ""
    echo "  # 只指定数据集（使用默认模型）"
    echo "  $0 --dataset tinyperson"
    echo ""
    echo "  # 使用完整配置文件路径（覆盖模型和数据集选择）"
    echo "  $0 -c configs/picodet/picodet_l_640_visdrone.yml"
    echo ""
    echo "  # 切换预训练权重"
    echo "  $0 --model picodet_l_640 --dataset visdrone --pretrain picodet_m_416"
    echo ""
    echo "  # 调整训练参数（单卡训练建议调整学习率）"
    echo "  $0 --model picodet_l_640 --dataset visdrone -o LearningRate.base_lr=0.015"
    echo ""
    echo "  # 多卡训练"
    echo "  CUDA_VISIBLE_DEVICES=0,1 $0 --model picodet_l_640 --dataset visdrone --multi-gpu"
    echo ""
    echo "  # 从检查点恢复训练"
    echo "  $0 --model picodet_l_640 --dataset visdrone --resume output/best_model.pdparams"
}


# 解析参数
# 默认使用脚本内部指定的模型和数据集
MODEL_ARG="${SELECTED_MODEL}"
DATASET_ARG="${SELECTED_DATASET}"
CONFIG_ARG=""
PRETRAIN_ARG=""
MULTI_GPU=false
RESUME=""
USE_VDL=false
VDL_LOGDIR="vdl_log_dir/scalar"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL_ARG="$2"
            shift 2
            ;;
        --dataset)
            DATASET_ARG="$2"
            shift 2
            ;;
        -c|--config)
            CONFIG_ARG="$2"
            shift 2
            ;;
        --pretrain)
            PRETRAIN_ARG="$2"
            shift 2
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        --multi-gpu)
            MULTI_GPU=true
            shift
            ;;
        --resume)
            RESUME="$2"
            shift 2
            ;;
        --vdl)
            USE_VDL=true
            shift
            ;;
        --vdl-logdir)
            VDL_LOGDIR="$2"
            shift 2
            ;;
        *)
            # 其他参数传递给 train.py
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

# 如果指定了完整配置文件，跳过模型和数据集选择
# 如果通过命令行参数指定了模型或数据集，会覆盖脚本内部的默认值
if [[ -z "${CONFIG_ARG}" ]]; then
    # 如果没有通过命令行指定，使用脚本内部的默认值（已在上面设置）
    # 命令行参数已经通过 while 循环处理并覆盖了 MODEL_ARG 和 DATASET_ARG
    :
fi

# 确定配置文件路径
if [[ -n "${CONFIG_ARG}" ]]; then
    # 如果指定了完整配置文件路径，直接使用
    CONFIG="${CONFIG_ARG}"
    echo "使用完整配置文件: ${CONFIG}"
    
    if [[ ! -f "${CONFIG}" ]]; then
        echo "错误: 配置文件不存在: ${CONFIG}"
        exit 1
    fi
else
    # 组合模型和数据集配置
    MODEL_CONFIG="${MODEL_MAP[$MODEL_ARG]}"
    DATASET_CONFIG="${DATASET_MAP[$DATASET_ARG]}"
    
    if [[ -z "${MODEL_CONFIG}" ]]; then
        echo "错误: 未知的模型名称: ${MODEL_ARG}"
        echo "可用模型:"
        for key in "${!MODEL_MAP[@]}"; do
            echo "  $key"
        done | sort
        exit 1
    fi
    
    if [[ -z "${DATASET_CONFIG}" ]]; then
        echo "错误: 未知的数据集名称: ${DATASET_ARG}"
        echo "可用数据集:"
        for key in "${!DATASET_MAP[@]}"; do
            echo "  $key"
        done | sort
        exit 1
    fi
    
    # 检查配置文件是否存在
    if [[ ! -f "${MODEL_CONFIG}" ]]; then
        echo "错误: 模型配置文件不存在: ${MODEL_CONFIG}"
        exit 1
    fi
    
    if [[ ! -f "${DATASET_CONFIG}" ]]; then
        echo "错误: 数据集配置文件不存在: ${DATASET_CONFIG}"
        exit 1
    fi
    
    # 生成临时组合配置文件
    TMP_CONFIG_DIR="configs/.tmp"
    mkdir -p "${TMP_CONFIG_DIR}"
    CONFIG="${TMP_CONFIG_DIR}/${MODEL_ARG}_${DATASET_ARG}.yml"
    
    # 根据模型和数据集组合生成输出目录
    OUTPUT_DIR="output/${MODEL_ARG}_${DATASET_ARG}"
    
    echo "组合配置: ${MODEL_ARG} + ${DATASET_ARG}"
    echo "  模型配置: ${MODEL_CONFIG}"
    echo "  数据集配置: ${DATASET_CONFIG}"
    echo "  输出配置: ${CONFIG}"
    echo "  输出目录: ${OUTPUT_DIR}"
    
    # 使用 Python 脚本组合配置
    python tools/combine_config.py "${MODEL_CONFIG}" "${DATASET_CONFIG}" "${CONFIG}"
    
    if [[ $? -ne 0 ]]; then
        echo "错误: 组合配置文件失败"
        exit 1
    fi
    
    # 修改组合后的配置文件，设置输出目录和权重路径
    # 使用 sed 在配置文件中添加或修改 save_dir 和 weights
    if ! grep -q "^save_dir:" "${CONFIG}"; then
        # 如果 save_dir 不存在，在文件末尾添加
        echo "" >> "${CONFIG}"
        echo "save_dir: ${OUTPUT_DIR}" >> "${CONFIG}"
    else
        # 如果存在，替换它
        sed -i "s|^save_dir:.*|save_dir: ${OUTPUT_DIR}|" "${CONFIG}"
    fi
    
    # 修改 weights 路径
    if grep -q "^weights:" "${CONFIG}"; then
        sed -i "s|^weights:.*|weights: ${OUTPUT_DIR}/best_model.pdparams|" "${CONFIG}"
    else
        echo "weights: ${OUTPUT_DIR}/best_model.pdparams" >> "${CONFIG}"
    fi
    
    # 启用训练时打印FLOPs
    if grep -q "^print_flops:" "${CONFIG}"; then
        sed -i "s|^print_flops:.*|print_flops: true|" "${CONFIG}"
    else
        echo "print_flops: true" >> "${CONFIG}"
    fi
fi

echo "最终配置文件: ${CONFIG}"
if [[ -n "${OUTPUT_DIR}" ]]; then
    echo "模型将保存到: ${OUTPUT_DIR}/"
fi

# ==========================================
# 确定预训练权重路径
# ==========================================
PRETRAIN_WEIGHTS=""
if [[ -n "${PRETRAIN_ARG}" ]]; then
    if [[ -n "${PRETRAIN_MAP[$PRETRAIN_ARG]}" ]]; then
        # 使用快捷名称
        PRETRAIN_WEIGHTS="${PRETRAIN_MAP[$PRETRAIN_ARG]}"
        echo "使用预训练权重: ${PRETRAIN_ARG} -> ${PRETRAIN_WEIGHTS}"
    elif [[ -f "${PRETRAIN_ARG}" ]]; then
        # 使用完整路径
        PRETRAIN_WEIGHTS="${PRETRAIN_ARG}"
        echo "使用预训练权重: ${PRETRAIN_WEIGHTS}"
    else
        echo "错误: 预训练权重不存在: ${PRETRAIN_ARG}"
        echo "可用的预训练权重快捷名称:"
        for key in "${!PRETRAIN_MAP[@]}"; do
            echo "  $key"
        done | sort
        exit 1
    fi
    
    # 检查文件是否存在
    if [[ ! -f "${PRETRAIN_WEIGHTS}" ]]; then
        echo "错误: 预训练权重文件不存在: ${PRETRAIN_WEIGHTS}"
        exit 1
    fi
fi

# ==========================================
# 单卡训练（默认）
# ==========================================
if [[ "${MULTI_GPU}" == "false" ]]; then
    # 注意：某些模型默认用多卡训练，单卡训练需要调整学习率
    # 可以通过 -o LearningRate.base_lr=XXX 来调整
    echo "使用单卡训练模式"
    
    # 构建训练命令
    TRAIN_CMD="python tools/train.py -c ${CONFIG} --eval"
    
    if [[ -n "${RESUME}" ]]; then
        TRAIN_CMD="${TRAIN_CMD} -r ${RESUME}"
    fi
    
    # 如果指定了预训练权重，覆盖配置文件中的设置
    if [[ -n "${PRETRAIN_WEIGHTS}" ]]; then
        TRAIN_CMD="${TRAIN_CMD} -o pretrain_weights=${PRETRAIN_WEIGHTS}"
    fi
    
    # 确保启用FLOPs打印（如果配置文件中没有设置，通过-o参数设置）
    if ! grep -q "^print_flops:" "${CONFIG}" 2>/dev/null; then
        TRAIN_CMD="${TRAIN_CMD} -o print_flops=true"
    fi
    
    if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        TRAIN_CMD="${TRAIN_CMD} ${EXTRA_ARGS[*]}"
    fi
    
    eval "${TRAIN_CMD}"
else
    # ==========================================
    # 多卡训练
    # ==========================================
    if [[ -z "${CUDA_VISIBLE_DEVICES}" ]]; then
        echo "警告: 多卡训练需要设置 CUDA_VISIBLE_DEVICES 环境变量"
        echo "例如: export CUDA_VISIBLE_DEVICES=0,1"
        exit 1
    fi
    
    GPU_LIST="${CUDA_VISIBLE_DEVICES}"
    echo "使用多卡训练模式，GPU: ${GPU_LIST}"
    
    TRAIN_CMD="python -m paddle.distributed.launch --gpus ${GPU_LIST} tools/train.py -c ${CONFIG} --eval"
    
    if [[ -n "${RESUME}" ]]; then
        TRAIN_CMD="${TRAIN_CMD} -r ${RESUME}"
    fi
    
    # 如果指定了预训练权重，覆盖配置文件中的设置
    if [[ -n "${PRETRAIN_WEIGHTS}" ]]; then
        TRAIN_CMD="${TRAIN_CMD} -o pretrain_weights=${PRETRAIN_WEIGHTS}"
    fi
    
    if [[ "${USE_VDL}" == "true" ]]; then
        TRAIN_CMD="${TRAIN_CMD} --use_vdl=true --vdl_log_dir=${VDL_LOGDIR}"
    fi
    
    # 确保启用FLOPs打印（如果配置文件中没有设置，通过-o参数设置）
    if ! grep -q "^print_flops:" "${CONFIG}" 2>/dev/null; then
        TRAIN_CMD="${TRAIN_CMD} -o print_flops=true"
    fi
    
    if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        TRAIN_CMD="${TRAIN_CMD} ${EXTRA_ARGS[*]}"
    fi
    
    eval "${TRAIN_CMD}"
fi

# ==========================================
# 多卡训练（如果有多个 GPU 可用）
# ==========================================
# export CUDA_VISIBLE_DEVICES=0,1
# python -m paddle.distributed.launch --gpus 0,1 tools/train.py \
#     -c ${CONFIG} \
#     --eval

# ==========================================
# 从 checkpoint 恢复训练
# ==========================================
# python -m paddle.distributed.launch --gpus 0,1 tools/train.py \
#     -c ${CONFIG} \
#     --eval \
#     -r output/picodet_s_320_coco_lcnet/model_final.pdparams

# ==========================================
# 使用 VisualDL 监控训练（可选）
# ==========================================
# python -m paddle.distributed.launch --gpus 0,1 tools/train.py \
#     -c ${CONFIG} \
#     --eval \
#     --use_vdl=true \
#     --vdl_log_dir=vdl_log_dir/scalar

# ==========================================
# 自定义配置参数（使用 -o 参数覆盖配置文件中的设置）
# ==========================================
# python -m paddle.distributed.launch --gpus 0,1 tools/train.py \
#     -c ${CONFIG} \
#     --eval \
#     -o TrainReader.batch_size=16 \
#     -o LearningRate.base_lr=0.01

