# KDPAR 中文使用指南

[English](README.md) · [公开数据与模型权重](#公开数据与模型权重) · [数据目录与实验细节](docs/protocol.md)

本仓库实现论文 *Knowledge Graph-Guided Distillation for Modality-Incomplete RGB-Event Pedestrian Attribute Recognition* 的核心方法。训练时，教师读取配对的 RGB 帧和事件帧，学生读取其中一帧。两者分别检索同一个训练样例图谱。训练结束后，学生可以独立完成属性识别。

## 公开数据与模型权重

### 数据集与实验设置

下列数据下载链接来自 [EventPAR 项目](https://github.com/Event-AHU/OpenPAR/blob/main/EventPAR_Benchmark/readme.md#eventpar-dataset)。请按[目录结构](docs/protocol.md#data-layout)准备数据，并保留预处理后标注文件中的样本顺序。

| 数据集 | 数据下载 | 知识图谱索引 | 模态缺失随机表 |
|---|---|---|---|
| EventPAR | [原版数据](https://pan.baidu.com/s/1qhRgMnky0Mqj3AewOIOgUQ?pwd=5sxr) · [Dropbox 镜像](https://www.dropbox.com/scl/fo/rl0w4xvr5cpovxznsyh6z/AL243O1R5CjyBUD-uLtkTac?rlkey=mc3lf6epp8f3spyhz2mm7lkmx&st=wrbdfbo5&dl=0) · [重排标注](https://www.dropbox.com/scl/fi/d4o3iibt9evjboz0g927h/reordered_all.json?rlkey=l4akwj7y9tw7d6uvcblab903v&st=9rsyo2s1&dl=0) | [eventpar_slots.json](kdpar/protocols/eventpar_slots.json) | [eventpar_visibility.json](kdpar/protocols/eventpar_visibility.json) |
| DukeMTMC-VID-Attribute | [Duke 与 MARS 仿真事件数据](https://pan.quark.cn/s/976d3b0c95f6) · 选择 Duke | [duke_slots.json](kdpar/protocols/duke_slots.json) | [duke_visibility.json](kdpar/protocols/duke_visibility.json) |

使用 EventPAR 时，可通过[官方预处理脚本](https://github.com/Event-AHU/OpenPAR/blob/main/EventPAR_Benchmark/VRWKV_PAR_Backbone/dataset/preprocess/EventPAR.py)将 `reordered_all.json` 转换为 `dataset_reorder.pkl`。该脚本依赖 `sentence-transformers`，请修改文件路径并保留默认随机种子和数据划分。使用 Duke 时，需同时准备仿真事件帧、对应的 RGB 轨迹和标注文件 `pad_duke.pkl`。

[`kdpar/protocols/`](kdpar/protocols/) 下的四份文件分别记录建图样例和模态缺失设置。

- **知识图谱索引**记录每个属性用于建图的训练集正例。EventPAR 使用标注文件中的全局行号，50 个属性共 1,000 个样例。Duke 使用 `trainval` 划分内的行号，36 个属性共 642 个样例。
- **模态缺失随机表**固定每个样本或轨迹的可见模态，`0` 表示 RGB，`1` 表示事件。EventPAR 的训练集和测试集分别从表首开始读取。Duke 的 `trainval` 和 `test` 各有一份独立数组。

代码直接读取 EventPAR 的两份文件。Duke 的索引和随机表由代码按固定种子 605 生成，可与上述文件逐项核对。

### 论文模型权重

| 内容 | 百度网盘链接 | 提取码 |
|---|---|---|
| 教师模型、学生模型、消融实验及对比方法的权重 | https://pan.baidu.com/s/1x3fBdiHNwwBC5Bm8dWB0Gg?pwd=g154  | g154  |

根据 `models.csv` 中的 `group` 和 `parts` 两列选择需要下载的分卷。下列主模型编号依次对应**教师、事件单模态学生、模态缺失学生**。

- **EventPAR**（`01_EventPAR`）— `teacher_eventpar`、`e_ref`、`m_r02`
- **Duke**（`02_Duke`）— `teacher_duke`、`d14_e_k100`、`d2_smooth_near`

将 `catalog.json`、`restore.py` 和所需分卷放在同一目录。以 EventPAR 的两个学生模型为例，在该目录运行 `python restore.py e_ref m_r02 --to ./restored` 即可提取并校验权重。

## 准备环境

在仓库根目录运行以下命令。论文使用 Python 3.9.19 和 PyTorch 2.6.0。使用 GPU 训练时，请预先安装适合本机 CUDA 环境的 PyTorch 2.6.0。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

测试使用合成输入和小型网络，无需下载数据或权重。完整训练前请准备好[数据集](#数据集与实验设置)，并将 [ViT-B/16 初始化权重](https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth)放在 `weights/` 下。

只使用可信来源的标注和权重。请勿将数据集、权重或生成的图谱上传到代码仓库。

## 选择实验配置

| 数据集 | 学生输入 | 配置文件 | 论文实例 F1 |
|---|---|---|---:|
| EventPAR | 事件单模态 | [eventpar_event.json](configs/eventpar_event.json) | 88.90% |
| EventPAR | 模态缺失 | [eventpar_missing.json](configs/eventpar_missing.json) | 89.29% |
| Duke | 事件单模态 | [duke_event.json](configs/duke_event.json) | 73.05% |
| Duke | 模态缺失 | [duke_missing.json](configs/duke_missing.json) | 76.59% |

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
