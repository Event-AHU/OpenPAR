# Data and experimental protocol

## Data layout

Choose a data root for each dataset. The examples use `data/eventpar` and `data/duke`. Only load annotation pickles and checkpoints from trusted sources. The code expects RGB frames and pre-rendered three-channel event frames.

```text
data/
├── eventpar/
│   ├── annotation/dataset_reorder.pkl
│   └── EventPAR/<sample>/
│       ├── rgb/<frame>.bmp
│       └── event/<frame>.bmp
└── duke/
    ├── DUKE_pre/duke_annotation/pad_duke.pkl
    └── pad_duke_dataset/
        ├── <track>/<frame>
        └── <track>_event/<frame>
```

EventPAR uses `attr_name`, `image_name`, `label` and `partition` with the provider's `train` and `test` order. Duke uses `attr_name`, `track_name`, `result_dict` and `partition` with `trainval` and `test`. The latter requires the simulated event view and its matching RGB filenames. Keep the benchmark's original attribute spellings and order.

| Dataset | Attributes | Training | Test | RGB-visible / event-visible on missing test | Training exemplars |
|---|---:|---:|---:|---:|---:|
| EventPAR | 50 | 90,000 | 10,000 | 4,996 / 5,004 | 1,000 |
| Duke | 36 | 2,196 | 2,636 | 1,318 / 1,318 | 642 |

Run `python -m kdpar check --config configs/duke_event.json --data data/duke` to check annotation consistency, counts, visibility and the training-positive inventory. This checks metadata. Frame files are opened during graph construction, training and evaluation.

### Frame selection and missing modalities

- **EventPAR** uses the third frame in filename order within each sensor folder. The fixed [visibility sequence](../kdpar/protocols/eventpar_visibility.json) is stored as consecutive 100-digit strings. Concatenate them and index from zero **within each split**. A 0 selects RGB and a 1 selects event. The first 10,000 flags apply to the test split.
- **Duke** uses the intersection of RGB and event filenames. Training samples a synchronized pair per track per epoch. Student evaluation uses index `len(pairs) // 2` in sorted order, choosing the later midpoint for even lengths. The original teacher checkpoint selection uses the third RGB filename when paired, with a fallback to the third available pair. A seed-605 permutation assigns half the tracks in each split to RGB and the rest to event.
- **Student inference** consumes one frame. The Event-only configuration always selects event. The missing-modality configuration uses the same assignment across epochs and evaluations. The teacher has access to both views during training.

### Graph construction

The graph uses the **frozen pretrained ViT** to encode one observed sensor per slot. The independently trained teacher supplies the queries and targets during distillation. For each slot, encoding takes the third frame in the assigned sensor folder, including on Duke.

The [EventPAR slot list](../kdpar/protocols/eventpar_slots.json) stores zero-based **global annotation row indices**. For each attribute the first ten are RGB and the next ten are event. The builder maps each index into the official training partition and verifies the positive label and global uniqueness. Duke allocates rare attributes first and samples up to 20 distinct positives per attribute, balancing the sensors across odd-sized groups. Graphs contain 500 + 500 and 321 + 321 exemplars respectively.

Each slot has 129 tokens of width 768. The class token is retained. Outside the designated patch rows, tokens are zeroed. The row intervals on the 16 × 8 patch grid are half-open.

| Region | Full | Head | Upper | Lower | Foot | Body |
|---|---|---|---|---|---|---|
| Rows | [0,16) | [0,5) | [3,8) | [6,12) | [10,16) | [3,12) |

The teacher adds the two raw token sequences before classification. Its normalized sum supplies feature and retrieval targets. The student normalizes its own tokens before classification. Attribute head `i` reads token `i`, starting with CLS at index zero. Each graph score is the mean cosine similarity over corresponding positions, including zeroed patches. Event-only training matches the score vectors. Missing-modality training matches a soft student prototype to the teacher's highest-scoring exemplar for each attribute. In both settings the graph is fixed.

## Reference settings

The reference initialization is `jx_vit_base_p16_224-80ecf9dd.pth` with SHA-256 `80ecf9dd5e3a58895e959af554c5666c4e7b4da4410de4f1f2b0025e93435d8c`. The position grid is interpolated from 14 × 14 to 16 × 8. Both encoders and the student retain the 12-block checkpoint layout and execute the first 11 blocks.

Train the teacher for 60 epochs and the student for 100 epochs, with FP32, batch size 64, SGD, momentum 0.9, weight decay 0.0001 and seed 605. The base learning rate is 0.004 with five warmup epochs and cosine decay. All frames use 256 × 128 resolution and channel mean and standard deviation 0.5. EventPAR training independently draws each view's crop and flip with 10-pixel padding. Duke uses shared geometry within each pair. Student horizontal crop limits are 4 pixels for Event-only and 0 for missing. Vertical limits are 10 pixels. Duke Event-only training uses white event padding. Test images are resized and normalized.

| Dataset and input | Feature | Retrieval | Response | Drop path |
|---|---|---|---|---:|
| EventPAR Event | 1000 × MSE | 1000 × MSE | 5 × Smooth L1 | 0.1 |
| EventPAR Missing | 1000 × MSE | 0.1 × L1 | 0.2 × MSE | 0.1 |
| Duke Event | 1000 × MSE | 100 × L1 | 60 × Smooth L1 | 0.1 |
| Duke Missing | 1000 × MSE | 30 × L1 | 52.5 × Smooth L1 | 0.2 |

The supervised objective is frequency-weighted binary cross-entropy. Retrieval temperature is 1.0. To run a controlled ablation, copy a JSON configuration, change just the desired coefficient or distance, and choose a fresh output directory. Available distances are `mse`, `l1`, `smooth_l1` and `cos`. A zero retrieval weight removes the graph requirement. Setting all three coefficients to zero also removes the teacher requirement and trains a supervised control with the selected student architecture.

Probabilities strictly above 0.45 are positive. We report mean attribute accuracy, instance accuracy, precision, recall and F1. F1 is computed per sample and averaged. All metrics come from the epoch with maximum unrounded test instance F1. An exact tie retains the earlier checkpoint.
