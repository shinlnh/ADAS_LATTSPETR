"""
Config for StreamLaneATT (Level 3 unified detector).

Pure Python dict — loaded by train_level3.py via exec / importlib.
No mmcv config dependency.

Tuned for RTX 5060 (8GB VRAM):
  - batch_size=2
  - num_obj_queries=300 (reduced from StreamPETR's 644)
  - num_lanes=25
  - 6 decoder layers
  - mixed precision (fp16)
"""

PROJECT_ROOT = '/home/helios/Robotics/ADAS/LaneObject/LATTSPETR'

config = dict(
    # ── Model ─────────────────────────────────────────────────────────────
    model=dict(
        embed_dims=256,
        num_classes=10,
        num_obj_queries=300,             # reduced for 8GB VRAM
        num_lanes=25,
        num_lane_points=200,

        num_decoder_layers=6,
        num_heads=8,
        ffn_channels=2048,
        dropout=0.1,

        # 3D Position Encoder
        depth_num=64,
        depth_start=1.0,
        LID=True,
        with_fpe=True,

        # Geometry
        pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
        position_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],

        # Lane query
        lane_init_strategy='uniform',

        # Memory queue
        memory_len=4,
        code_size=10,

        # Loss weights
        obj_cls_weight=2.0,
        obj_reg_weight=0.25,
        lane_loss_weight=0.3,
        lane_cls_weight_internal=1.0,
        lane_reg_weight_internal=1.0,
    ),

    # ── Data ──────────────────────────────────────────────────────────────
    data=dict(
        nusc_data_root=f'{PROJECT_ROOT}/data/nuscenes',
        train_pkl=f'{PROJECT_ROOT}/data/nuscenes/nuscenes2d_temporal_infos_train.pkl',
        val_pkl=f'{PROJECT_ROOT}/data/nuscenes/nuscenes2d_temporal_infos_val.pkl',
        openlanev2_root=f'{PROJECT_ROOT}/data/OpenLane-V2/data/OpenLane-V2',
        img_size=(256, 704),
        num_lane_points=200,
        max_lanes=25,
        with_lane=True,
    ),

    # ── Training ──────────────────────────────────────────────────────────
    train=dict(
        batch_size=2,                    # higher GPU/VRAM usage on RTX 5060
        num_workers=6,
        prefetch_factor=4,
        persistent_workers=True,
        num_epochs=24,
        accumulate_grad_batches=2,       # effective bs=4
        use_amp=False,                   # fp32 is slower but avoids AMP NaNs here
        amp_init_scale=256.0,
        amp_growth_interval=1000,
        grad_clip=2.0,
        max_nonfinite_skips=10,

        optimizer=dict(
            type='AdamW',
            lr=5e-5,
            weight_decay=0.01,
            backbone_lr_mult=0.1,        # smaller LR for pretrained backbone
        ),

        lr_scheduler=dict(
            type='CosineAnnealing',
            warmup_iters=500,
            warmup_ratio=1/3,
            min_lr_ratio=1e-3,
        ),

        # Checkpoint to resume / pretrained init
        load_from=f'{PROJECT_ROOT}/checkpoints/stream_petr_r50_90e.pth',
        load_backbone_only=True,         # only init backbone weights

        # Logging
        work_dir=f'{PROJECT_ROOT}/work_dirs/level3_streamlaneatt',
        log_interval=50,                 # iters
        save_interval=1,                 # epochs
        save_optimizer=False,            # model-only checkpoints are much smaller
        keep_last_checkpoints=3,
        eval_interval=1,                 # epochs (0 = disabled)
    ),
)
