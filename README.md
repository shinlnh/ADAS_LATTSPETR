# LATTStreamPETR — Joint 3D Object Detection + Lane Detection

> Research project: combining **StreamPETR** (ICCV 2023, 3D object detection) with
> **LaneATT** (CVPR 2021, 2D lane detection) into a single multi-task model.

---

## Architecture

```
Multi-view Images  [B × T × N_cam × C × H × W]
          │
          ▼
┌─────────────────────────────────────────┐
│   Shared Backbone  (ResNet-50)          │  ← ImageNet pretrained
│   out_indices = (2, 3)                  │
│   stage3 → 1024 ch   stage4 → 2048 ch  │
└─────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────┐
│   CPFPN Neck                            │
│   FPN[0]  stride-16  256 ch  ──────────►│──► StreamPETRHead  (3D objects)
│   FPN[1]  stride-32  256 ch  ──────────►│──► LaneATTHead     (2D lanes)
└─────────────────────────────────────────┘        ▲
                                              front cam only

Multi-task loss:
  L_total = L_3d  +  λ_lane · L_lane
```

### StreamPETR branch (3D object detection)
- Transformer decoder with **object queries** (DETR-style)
- **Temporal memory queue** propagates historical object queries across frames
- **Motion-aware LayerNorm** encodes ego-motion & object velocity
- 3D bounding boxes + class labels on nuScenes 10 categories

### LaneATT branch (2D lane detection)
- Uses **FPN[1]** (stride-32, 256 ch) of the **front camera only**
- Line-shaped **anchor pooling** (column-wise ROI extraction)
- **Cross-anchor attention** → global lane context
- Classification + regression heads
- Binary cross-entropy (focal loss) + SmoothL1

---

## Directory structure

```
LATTSPETR/
├── StreamPETR/                  ← cloned from exiawsh/StreamPETR
├── LaneATT/                     ← cloned from lucastabelini/LaneATT
├── projects/
│   └── mmdet3d_plugin/
│       ├── __init__.py
│       └── models/
│           ├── __init__.py
│           ├── detectors/
│           │   ├── __init__.py
│           │   └── latt_streampetr.py       ★ combined detector
│           └── dense_heads/
│               ├── __init__.py
│               └── laneatt_head_mmdet.py    ★ LaneATT head (adapted)
├── configs/
│   └── latt_streampetr_r50_256x704_bs2_seq_24e.py  ★ combined config
└── README.md
```

---

## Key design decisions

| Decision | Choice | Reason |
|---|---|---|
| Backbone sharing | Yes (single forward pass) | No extra compute; feature reuse |
| FPN level for 3D | FPN[0] stride-16 | Same as StreamPETR baseline |
| FPN level for lane | FPN[1] stride-32 | Matches LaneATT's original stride |
| Lane view | Front camera only (idx=0) | Lanes are 2D perspective → front cam |
| Temporal lane | No (only current frame) | Lanes are quasi-static; memory not needed |
| Lane loss weight λ | 1.0 (tunable) | Equal weighting by default |

---

## Environment setup

```bash
# 1. Install StreamPETR dependencies
cd StreamPETR
pip install -r requirements.txt   # mmdet3d, mmdet, mmcv-full, flash-attn, ...

# 2. Build LaneATT custom NMS (optional but faster)
cd ../LaneATT/lib/nms
python setup.py build_ext --inplace
cd ../../..

# 3. Add both plugins to PYTHONPATH
export PYTHONPATH=$PWD/StreamPETR:$PWD/LaneATT:$PWD:$PYTHONPATH
```

---

## Data preparation

### nuScenes (3D object detection)
Follow [StreamPETR data prep](StreamPETR/docs/data_preparation.md):
```bash
python StreamPETR/tools/create_data_nusc.py
```

### Lane annotations

**Option A — OpenLaneV2 (recommended)**
OpenLaneV2 provides lane centerline annotations on nuScenes images.
```bash
# Download from https://github.com/OpenDriveLab/OpenLane-V2
# Annotations include front-camera lane GT compatible with this model
```

**Option B — nuScenes HD-map**
nuScenes provides HD-map polygon annotations (lane dividers) via `nuscenes-devkit`.
A preprocessing script can project these to 2D image space.

**Option C — CULane pretrain (standalone lane head)**
Pretrain the lane head alone on CULane (Phase 2), then fine-tune jointly:
```bash
# Phase 2 example (lane head only, backbone + 3D head frozen)
python tools/train.py configs/latt_streampetr_r50_256x704_bs2_seq_24e.py \
  --cfg-options model.lane_loss_weight=1.0 \
                model.img_backbone.frozen_stages=4
```

---

## Training

### Phase 1 — 3D detection only (warm up backbone + 3D head)
```bash
# Use the original StreamPETR config or set lane_loss_weight=0
python StreamPETR/tools/train.py \
  StreamPETR/projects/configs/StreamPETR/stream_petr_r50_flash_704_bs2_seq_24e.py
```

### Phase 2 — Lane head only (freeze everything else)
```bash
python StreamPETR/tools/train.py \
  configs/latt_streampetr_r50_256x704_bs2_seq_24e.py \
  --cfg-options \
    model.lane_loss_weight=1.0 \
    model.img_backbone.frozen_stages=4 \
    model.img_neck.frozen=true
```

### Phase 3 — Joint fine-tuning (default config)
```bash
bash StreamPETR/tools/dist_train.sh \
  configs/latt_streampetr_r50_256x704_bs2_seq_24e.py \
  8                                   # 8 GPUs
  --work-dir work_dirs/latt_streampetr_r50_24e
```

Load a StreamPETR pretrained checkpoint:
```bash
# Edit configs/... and set:
#   load_from = 'path/to/streampetr_r50.pth'
```

---

## Evaluation

```bash
# 3D object detection (nuScenes NDS / mAP)
bash StreamPETR/tools/dist_test.sh \
  configs/latt_streampetr_r50_256x704_bs2_seq_24e.py \
  work_dirs/latt_streampetr_r50_24e/latest.pth \
  8 --eval bbox

# Lane detection metrics depend on your annotation source:
# - OpenLaneV2: use the official eval script
# - CULane:     use LaneATT/utils/culane_metric.py
```

---

## Implementation notes

### How features are routed

```python
# In LATTStreamPETR.extract_img_feat_with_lane():

all_feats = self.img_neck(self.img_backbone(img))
# all_feats[0] → [B*T*N, 256, H/16, W/16]  → 3D head (all cameras)
# all_feats[1] → [B*T*N, 256, H/32, W/32]  → lane head (front cam only)

lane_feats = all_feats[1].view(B, T, N_cam, C, Hl, Wl)
lane_feats = lane_feats[:, -1, front_cam_idx]  # [B, C, Hl, Wl]
```

### Lane GT format

Each image's lane GT is a `torch.Tensor` of shape `[M, 5 + S]` where:

| Col | Meaning |
|-----|---------|
| 0 | score_negative (negative probability — for focal loss) |
| 1 | score_positive (1 = lane exists) |
| 2 | start_y  (normalised 0–1, 0 = top) |
| 3 | start_x  (normalised 0–1, image width) |
| 4 | length   (number of valid strips) |
| 5…5+S | x coordinates in image pixels for each of the S strips |

This is the exact same format as LaneATT. Use `LaneATT/utils/gen_anchor_mask.py`
to pre-compute the anchor frequency file for anchor filtering.

---

## References

- **StreamPETR**: [Exploring Object-Centric Temporal Modeling for Efficient Multi-View 3D Object Detection](https://arxiv.org/abs/2303.11926), Wang et al., ICCV 2023. [[code]](https://github.com/exiawsh/StreamPETR)
- **LaneATT**: [Keep your Eyes on the Lane: Real-time Attention-guided Lane Detection](https://arxiv.org/abs/2010.12035), Tabelini et al., CVPR 2021. [[code]](https://github.com/lucastabelini/LaneATT)
- **nuScenes**: [nuScenes: A multimodal dataset for autonomous driving](https://arxiv.org/abs/1929.05539)
- **OpenLaneV2**: [OpenLane-V2: A Topology Reasoning Benchmark for Unified 3D HD Mapping](https://arxiv.org/abs/2304.10440)
