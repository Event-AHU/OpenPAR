# KDPAR 中文使用指南

[English](README.md) · [数据目录与实验细节](docs/protocol.md)

本仓库实现论文 *Knowledge Graph-Guided Distillation for Modality-Incomplete RGB-Event Pedestrian Attribute Recognition* 的核心方法。训练时，教师读取配对的 RGB 帧和事件帧，学生读取其中一帧。两者分别检索同一个训练样例图谱。训练结束后，学生可以独立完成属性识别。

## 准备环境

在仓库根目录运行以下命令。论文使用 Python 3.9.19 和 PyTorch 2.6.0。使用 GPU 训练时，请预先安装适合本机 CUDA 环境的 PyTorch 2.6.0。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

测试使用合成输入和小型网络，无需下载数据或权重。完整训练还需要自行准备以下文件。

- [EventPAR](https://github.com/Event-AHU/OpenPAR/tree/main/EventPAR_Benchmark) 的重排标注和配对图像，或 DukeMTMC-VID-Attribute 的标注、RGB 帧和仿真事件帧。文件结构见[数据说明](docs/protocol.md)。
- [ViT-B/16 初始化权重](https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth)，放在 `weights/` 下。

只使用可信来源的标注和权重。请勿将数据集、权重或生成的图谱上传到代码仓库。

## 选择实验配置

| 数据集 | 学生输入 | 配置文件 | 论文实例 F1 |
|---|---|---|---:|
| EventPAR | 事件单模态 | [eventpar_event.json](configs/eventpar_event.json) | 88.90% |
| EventPAR | 模态缺失 | [eventpar_missing.json](configs/eventpar_missing.json) | 89.29% |
| Duke | 事件单模态 | [duke_event.json](configs/duke_event.json) | 73.05% |
| Duke | 模态缺失 | [duke_missing.json](configs/duke_missing.json) | 76.59% |

模态缺失设置为每个样本固定可见模态。EventPAR 在各划分内按顺序使用固定表，Duke 按轨迹固定分配。训练过程中不会反复改变同一样本的可见模态。

## 训练与评测

下面以 EventPAR 为例。将 `DATASET` 改为 `duke` 即可使用另一数据集。两种输入设置共用本数据集的教师和图谱。图谱由冻结的预训练 ViT 编码训练集正例生成，建图可以独立于教师训练进行。

```bash
set -eu
DATASET=eventpar
ROOT="data/$DATASET"
CFG="configs/${DATASET}_event.json"
INIT=weights/jx_vit_base_p16_224-80ecf9dd.pth
RUN="runs/$DATASET"

# 检查训练与测试划分、固定可见模态和样例数量
python -m kdpar check --config "$CFG" --data "$ROOT"

# 每个数据集只需执行一次教师训练和建图
python -m kdpar teacher --config "$CFG" --data "$ROOT" \
  --init "$INIT" --output "$RUN/teacher"
python -m kdpar graph --config "$CFG" --data "$ROOT" \
  --init "$INIT" --output "$RUN/graph.pt"

# 依次训练和评测两种学生
for INPUT in event missing; do
  CFG="configs/${DATASET}_${INPUT}.json"
  python -m kdpar student --config "$CFG" --data "$ROOT" \
    --init "$INIT" --teacher "$RUN/teacher/best.pt" \
    --graph "$RUN/graph.pt" --output "$RUN/$INPUT"
  python -m kdpar evaluate --config "$CFG" --data "$ROOT" \
    --checkpoint "$RUN/$INPUT/best.pt"
done
```

只跑一个学生时，将循环中的 `event missing` 换成对应名称。输出目录已存在时请指定新目录，避免覆盖历史结果。训练日志保存在 `metrics.jsonl`，最佳模型和成绩分别写入 `best.pt` 与 `best.json`。按未舍入的测试集实例 F1 选取最佳轮次，完全相同时保留更早一轮。评测输出为 0 到 1 的小数，乘以 100 即为表中百分数。

## 单帧推理

使用本仓库训练得到的学生检查点和一张图像即可。事件单模态学生接收已经转换为三通道图像的事件帧，模态缺失学生可接收 RGB 帧或事件帧。

```bash
python -m kdpar predict --checkpoint runs/eventpar/missing/best.pt \
  --image data/example.png
```

输出包含各属性概率和超过阈值的属性名称。默认阈值为 0.45。

## 调整蒸馏损失

复制一份对应的 JSON 配置，调整 `feature`、`retrieval`、`response` 三项权重或对应的 `*_kind` 距离函数。检索权重设为 0 后可以省略 `--graph`。三项权重均为 0 时可以同时省略 `--teacher` 与 `--graph`，得到当前学生结构的纯监督训练结果。
