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

usage() {
    echo "用法:"
    echo "  bash run_test.sh [--datasets dota,tinyperson,uavdt,visdrone] [--outputs /path/to/output] [--input_size 640]"
    echo ""
    echo "说明:"
    echo "  - 会遍历 new/output 下 8 个 picodet_* 目录，自动使用各目录的 best_model.pdparams 做评测。"
    echo "  - --datasets 用来选择要跑哪些数据集（默认全跑：dota,tinyperson,uavdt,visdrone）。"
    echo "  - 配置文件按模型目录名匹配：configs/picodet/<dir>.yml，找不到则尝试 configs/.tmp/<dir>.yml。"
    echo "  - 测试集配置：优先用 configs/picodet/<dir>_test.yml；否则仅跑验证集。"
    echo ""
    echo "例子:"
    echo "  bash run_test.sh"
    echo "  bash run_test.sh --datasets visdrone"
    echo "  bash run_test.sh --datasets dota,tinyperson --input_size 416"
}

DATASETS_CSV="dota,tinyperson,uavdt,visdrone"
OUTPUTS_DIR="${SCRIPT_DIR}/output"
INPUT_SIZE=640

while [ $# -gt 0 ]; do
    case "$1" in
        --datasets)
            DATASETS_CSV="${2:-}"
            shift 2
            ;;
        --outputs)
            OUTPUTS_DIR="${2:-}"
            shift 2
            ;;
        --input_size)
            INPUT_SIZE="${2:-}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            usage
            exit 2
            ;;
    esac
done

if [ -z "${DATASETS_CSV}" ]; then
    echo "错误: --datasets 不能为空"
    exit 2
fi

is_selected_dataset() {
    local key="$1"
    case ",${DATASETS_CSV}," in
        *",${key},"*) return 0 ;;
        *) return 1 ;;
    esac
}

dataset_key_from_model_dir() {
    local d="$1"
    if [[ "$d" == *"_dotav1" ]]; then echo "dota"; return 0; fi
    if [[ "$d" == *"_tinyperson" ]]; then echo "tinyperson"; return 0; fi
    if [[ "$d" == *"_uavdt" ]]; then echo "uavdt"; return 0; fi
    if [[ "$d" == *"_visdrone" ]]; then echo "visdrone"; return 0; fi
    echo ""
    return 1
}

find_model_config() {
    local d="$1"
    local c1="${SCRIPT_DIR}/configs/picodet/${d}.yml"
    local c2="${SCRIPT_DIR}/configs/.tmp/${d}.yml"
    if [ -f "$c1" ]; then echo "$c1"; return 0; fi
    if [ -f "$c2" ]; then echo "$c2"; return 0; fi
    echo ""
    return 1
}

find_test_config_if_any() {
    local d="$1"
    local t1="${SCRIPT_DIR}/configs/picodet/${d}_test.yml"
    if [ -f "$t1" ]; then echo "$t1"; return 0; fi
    echo ""
    return 1
}

LOG_DIR="${SCRIPT_DIR}/test_logs"
mkdir -p "${LOG_DIR}"

# 先收集所有要测试的模型
MODELS_TO_TEST=()
for MODEL_DIR in "${OUTPUTS_DIR}"/picodet_*; do
    if [ ! -d "${MODEL_DIR}" ]; then
        continue
    fi
    MODEL_NAME="$(basename "${MODEL_DIR}")"
    DATASET_KEY="$(dataset_key_from_model_dir "${MODEL_NAME}" || true)"
    if [ -z "${DATASET_KEY}" ]; then
        continue
    fi
    if is_selected_dataset "${DATASET_KEY}"; then
        MODELS_TO_TEST+=("${MODEL_NAME}")
    fi
done

TOTAL_MODELS=${#MODELS_TO_TEST[@]}

echo "=========================================="
echo "开始批量测试 (datasets=${DATASETS_CSV})"
echo "outputs: ${OUTPUTS_DIR}"
echo "input_size: ${INPUT_SIZE}x${INPUT_SIZE}"
echo "logs: ${LOG_DIR}"
echo "=========================================="
echo ""
echo "找到 ${TOTAL_MODELS} 个模型待测试："
for i in "${!MODELS_TO_TEST[@]}"; do
    echo "  $((i+1)). ${MODELS_TO_TEST[$i]}"
done
echo "=========================================="
echo ""

if [ ${TOTAL_MODELS} -eq 0 ]; then
    echo "错误: 未找到任何匹配的模型目录（outputs=${OUTPUTS_DIR}，datasets=${DATASETS_CSV}）"
    exit 2
fi

FAILED=0
SKIPPED=0
TOTAL=0

for idx in "${!MODELS_TO_TEST[@]}"; do
    MODEL_NAME="${MODELS_TO_TEST[$idx]}"
    MODEL_DIR="${OUTPUTS_DIR}/${MODEL_NAME}"
    CURRENT_NUM=$((idx+1))
    
    DATASET_KEY="$(dataset_key_from_model_dir "${MODEL_NAME}" || true)"

    CONFIG_VAL="$(find_model_config "${MODEL_NAME}" || true)"
    CONFIG_TEST="$(find_test_config_if_any "${MODEL_NAME}" || true)"
    WEIGHT_PATH="${MODEL_DIR}/best_model.pdparams"
    LOG_FILE="${LOG_DIR}/test_${MODEL_NAME}.log"

    TOTAL=$((TOTAL+1))

    {
        echo ""
        echo "=========================================="
        echo "[${CURRENT_NUM}/${TOTAL_MODELS}] 测试模型: ${MODEL_NAME}"
        echo "=========================================="
        echo "模型目录: ${MODEL_DIR}"
        echo "数据集:   ${DATASET_KEY}"
        echo "VAL配置:  ${CONFIG_VAL}"
        echo "TEST配置: ${CONFIG_TEST:-<none>}"
        echo "权重:     ${WEIGHT_PATH}"
        echo "日志文件: ${LOG_FILE}"
        echo "=========================================="

        if [ -z "${CONFIG_VAL}" ] || [ ! -f "${CONFIG_VAL}" ]; then
            echo "✗ 找不到配置文件，跳过：${MODEL_NAME}"
            exit 100
        fi
        if [ ! -f "${WEIGHT_PATH}" ]; then
            echo "✗ 找不到 best_model.pdparams，跳过：${MODEL_NAME}"
            exit 101
        fi

        echo ""
        echo "----------------------------------------"
        echo "[0/3] 计算模型信息（参数量和GFLOPS）"
        echo "----------------------------------------"
        python tools/get_model_info.py -c "${CONFIG_VAL}" \
            -o weights="${WEIGHT_PATH}" \
            --input_size "${INPUT_SIZE}" "${INPUT_SIZE}" || true

        echo ""
        echo "----------------------------------------"
        echo "[1/3] 测试验证集 (Validation Set)"
        echo "----------------------------------------"
        python tools/eval.py -c "${CONFIG_VAL}" \
            -o weights="${WEIGHT_PATH}"

        if [ -n "${CONFIG_TEST}" ] && [ -f "${CONFIG_TEST}" ]; then
            echo ""
            echo "----------------------------------------"
            echo "[2/3] 测试测试集 (Test Set)"
            echo "----------------------------------------"
            python tools/eval.py -c "${CONFIG_TEST}" \
                -o weights="${WEIGHT_PATH}"
        else
            echo ""
            echo "----------------------------------------"
            echo "[2/3] 测试测试集 (Test Set)"
            echo "----------------------------------------"
            echo "未找到 ${MODEL_NAME}_test.yml，跳过测试集评测。"
        fi

        echo ""
        echo "✓ 完成: ${MODEL_NAME}"
    } 2>&1 | tee "${LOG_FILE}"

    EXIT_CODE=${PIPESTATUS[0]}
    if [ ${EXIT_CODE} -eq 100 ] || [ ${EXIT_CODE} -eq 101 ]; then
        SKIPPED=$((SKIPPED+1))
        continue
    fi
    if [ ${EXIT_CODE} -ne 0 ]; then
        FAILED=$((FAILED+1))
        echo "✗ 失败: ${MODEL_NAME} (exit=${EXIT_CODE})，见日志: ${LOG_FILE}"
    fi
done

echo ""
echo "=========================================="
echo "批量测试结束"
echo "=========================================="
echo "计划测试: ${TOTAL_MODELS} 个模型"
echo "实际运行: ${TOTAL} 个模型"
echo "跳过:     ${SKIPPED} 个模型"
echo "失败:     ${FAILED} 个模型"
echo "成功:     $((TOTAL - FAILED - SKIPPED)) 个模型"
echo "日志目录: ${LOG_DIR}"
echo "=========================================="

if [ ${FAILED} -ne 0 ]; then
    exit 1
fi


