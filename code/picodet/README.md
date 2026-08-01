# picodet_final 使用说明


| 目录 | 说明 |
|------|------|
| `baseline/` | 原始 PicoDet 流程（L-640 / M-416） |
| `improved/` | 改进版代码 |

---


## 支持的数据集与模型（训练）

当前 `run_train.sh` 仅支持 **四个数据集**关键字：

| `--dataset` | 含义 |
|-------------|------|
| `visdrone` | VisDrone |
| `tinyperson` | TinyPerson |
| `dotav1` | DOTA v1 |
| `uavdt` | UAVDT |

**模型规模**：

- **baseline**  
  - `picodet_l_640` → 训练输入 **640×640**
  - `picodet_m_416` → 训练输入 **416×416**

- **improved**  
  - 同上


### 训练示例

```bash
# baseline：L-640 + VisDrone
./run_train.sh --model picodet_l_640 --dataset visdrone

# baseline：M-416 + DOTA
./run_train.sh --model picodet_m_416 --dataset dotav1

# improved：M-416 ultra-lite + TinyPerson
./run_train.sh --model picodet_m_416_ultra_lite --dataset tinyperson
```

不写参数时，使用脚本内 `SELECTED_MODEL` / `SELECTED_DATASET` 默认值；可用 `-c` 指定完整配置覆盖组合逻辑。更多选项：

```bash
./run_train.sh --help
```

组合配置会写入 `configs/.tmp/<model>_<dataset>.yml`；`save_dir` 与上述 `output/<model>_<dataset>/` 一致。

---

## 评测（批量）

在 **baseline** 或 **improved** 根目录：

```bash
./run_test.sh
```

默认对 `output/` 下名称形如 `picodet_*_dotav1`、`*_tinyperson`、`*_uavdt`、`*_visdrone` 的目录，用其中 `best_model.pdparams` 依次做验证集评测；若存在 `configs/picodet/<同名>_test.yml`，会再跑测试集。

常用参数：

```bash
# 只评 VisDrone 相关实验
./run_test.sh --datasets visdrone

# 指定输出根目录（默认即本目录 output/）
./run_test.sh --outputs ./output

# get_model_info 使用的边长（与模型输入一致时可设 416 或 640）
./run_test.sh --input_size 640
```

`--datasets` 使用简写：`dota`（对应 DOTA / `*_dotav1`）、`tinyperson`、`uavdt`、`visdrone`。

---

## 单配置评测与推理

```bash
# 单配置 eval（默认脚本内 CONFIG 需按任务改）
./run_eval.sh

# 推理示例（默认 CONFIG 与权重路径可按需编辑 run_infer.sh）
# 图片目录可用环境变量覆盖：
export INFER_DIR=/path/to/images
./run_infer.sh
```

---

## 数据格式转换（可选）

各子目录根下保留 `convert_uavdt_dataset.py`、`convert_dota_dataset.py` 等，用于准备 `dataset/`；路径与说明见脚本内注释及环境变量（如 `DOTA_YOLO_SOURCE`、`UAVDT_YOLO_SOURCE`）。

---

## 目录结构（概要）

```
picodet_final/
├── README.md
├── pretrained/          
├── baseline/
│   ├── run_train.sh
│   ├── run_test.sh
│   ├── run_eval.sh
│   ├── run_infer.sh
│   ├── output/
│   ├── dataset/
│   ├── configs/
│   ├── ppdet/
│   └── tools/
└── improved/
    └── （同上；权重物理文件均在上一级 pretrained/）
```

---
