#!/bin/bash
# DOTA 数据集解压和转换（路径均相对于本脚本所在项目根目录）
# 用法: ./extract_and_convert.sh
# 可选: 将 DOTAv1(YOLO).rar 放在 dataset/DOTA_yolo_archive/ 或设置 DOTA_YOLO_ARCHIVE_DIR

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
YOLO_SOURCE="${DOTA_YOLO_ARCHIVE_DIR:-${SCRIPT_DIR}/dataset/DOTA_yolo_archive}"
RAR_FILE="${YOLO_SOURCE}/DOTAv1(YOLO).rar"
EXTRACT_DIR="${YOLO_SOURCE}/DOTAv1(YOLO)"
OUTPUT_DIR="${SCRIPT_DIR}/dataset/DOTA"

echo "======================================"
echo "DOTA数据集解压和转换脚本"
echo "======================================"
echo ""

if ! command -v unrar &> /dev/null; then
    echo "错误: 未找到 unrar 工具"
    exit 1
fi

if [ ! -f "$RAR_FILE" ]; then
    echo "错误: RAR文件不存在: $RAR_FILE"
    echo "请将 DOTAv1(YOLO).rar 放到: ${YOLO_SOURCE}/"
    exit 1
fi

mkdir -p "$EXTRACT_DIR"
cd "$YOLO_SOURCE"
unrar x -o+ "DOTAv1(YOLO).rar" "$EXTRACT_DIR"

cd "$SCRIPT_DIR"
python tools/yolo2coco_dota.py \
    --yolo_dir "$EXTRACT_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --all_splits

echo ""
echo "数据集位置: $OUTPUT_DIR"
echo "训练: cd $SCRIPT_DIR && ./run_train.sh --dataset dotav1 --model picodet_l_640"
