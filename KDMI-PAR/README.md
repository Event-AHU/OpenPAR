# KDPAR

**Knowledge Graph-Guided Distillation for Modality-Incomplete RGB-Event Pedestrian Attribute Recognition**

[中文指南](README_zh.md) · [Data and protocols](docs/protocol.md) · [Reference configurations](configs)

KDPAR trains a student to recognize pedestrian attributes from **one visible frame**. A two-branch teacher sees paired RGB and event frames during training. The student learns the teacher's token features, attribute-specific retrieval behavior and logits. At inference the student runs on its own.

```mermaid
flowchart LR
  R[Paired RGB and event frames] --> T[Frozen teacher]
  V[One visible frame] --> S[Student]
  T --> D[Feature and response losses]
  S --> D
  T --> K[Attribute retrieval loss]
  S --> K
  G[Graph of training positives] --> K
  S --> A[Attribute probabilities]
```

## Results

The following instance F1 scores (%) are the reference results reported in the manuscript. Each row links to a complete student configuration. The training and evaluation code covers the proposed method on both datasets.

| Dataset | Visible input | F1 | Configuration |
|---|---|---:|---|
| EventPAR | Event only | 88.90 | [eventpar_event.json](configs/eventpar_event.json) |
| EventPAR | Fixed RGB or event | 89.29 | [eventpar_missing.json](configs/eventpar_missing.json) |
| DukeMTMC-VID-Attribute | Event only | 73.05 | [duke_event.json](configs/duke_event.json) |
| DukeMTMC-VID-Attribute | Fixed RGB or event | 76.59 | [duke_missing.json](configs/duke_missing.json) |

## Install and run a CPU check

Run the commands from the repository root. The reference environment uses Python 3.9.19, PyTorch 2.6.0 and CUDA 12.4. For GPU training, install the PyTorch 2.6.0 build appropriate for your system.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m kdpar --help
```

The tests use small synthetic inputs and reduced-width models. They cover teacher and student updates, graph construction, both retrieval objectives, visibility, interpolation and metrics. No dataset or GPU is required for these checks.

## Reproduce a run

Obtain the annotations and paired frames from the dataset providers. Follow the [directory layout](docs/protocol.md) and provide the original [ViT-B/16 initialization](https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth). The repository contains protocol indices and code. Datasets, pretrained weights, trained checkpoints and third-party comparison methods are excluded.

The example below trains one teacher and both students on EventPAR. Change `DATASET` and `ROOT` to use Duke. Use a fresh output directory for each experiment.

```bash
set -eu
DATASET=eventpar                    # eventpar or duke
ROOT="data/$DATASET"
INIT=weights/jx_vit_base_p16_224-80ecf9dd.pth
RUN="runs/$DATASET"
CFG="configs/${DATASET}_event.json"

python -m kdpar check --config "$CFG" --data "$ROOT"

# Both students on this dataset share one teacher and one fixed graph.
python -m kdpar teacher --config "$CFG" --data "$ROOT" \
  --init "$INIT" --output "$RUN/teacher"
python -m kdpar graph --config "$CFG" --data "$ROOT" \
  --init "$INIT" --output "$RUN/graph.pt"

for INPUT in event missing; do
  CFG="configs/${DATASET}_${INPUT}.json"
  python -m kdpar student --config "$CFG" --data "$ROOT" \
    --init "$INIT" --teacher "$RUN/teacher/best.pt" \
    --graph "$RUN/graph.pt" --output "$RUN/$INPUT"
  python -m kdpar evaluate --config "$CFG" --data "$ROOT" \
    --checkpoint "$RUN/$INPUT/best.pt"
done
```

For a single student, run the loop with just `event` or `missing`. To evaluate a teacher, pass `--role teacher` and the teacher checkpoint to `evaluate`. The device defaults to CUDA when available. Use `--device cpu` to select the CPU and `--workers 0` to debug the loader.

Each training run writes `config.json`, `metrics.jsonl`, `best.pt` and `best.json`. The checkpoint is selected by **highest unrounded test instance F1**, retaining the earliest epoch on an exact tie. Evaluation reports fractions. Multiply by 100 to compare with the table.

## Predict from a single frame

Use an event frame with the Event-only student or either kind of frame with the missing-modality student. Supply a rendered three-channel frame. The command reads the vocabulary and threshold from a student checkpoint saved by this repository.

```bash
python -m kdpar predict --checkpoint runs/eventpar/missing/best.pt \
  --image data/example.png
```

The result is JSON with one probability per attribute and the list of positive attributes. Neither the graph nor the teacher is loaded during prediction.

## Implementation

- [Backbone and heads](kdpar/networks.py) use a [ViT-B/16](kdpar/backbone.py) with a feature tap after block 11.
- [Graph construction](kdpar/graph.py) records the training row, source frame and body region for each exemplar.
- [Distillation](kdpar/losses.py) compares similarity scores or retrieved prototypes according to the visible-input setting.
- [Protocol details](docs/protocol.md) describe the loss weights, data splits, frame selection, metrics and ablations.

The ViT weight layout follows Ross Wightman's [pytorch-image-models](https://github.com/huggingface/pytorch-image-models). For the RGB-event benchmark, see the [EventPAR project](https://github.com/Event-AHU/OpenPAR/tree/main/EventPAR_Benchmark). Please follow the original providers' terms for data and pretrained models.
