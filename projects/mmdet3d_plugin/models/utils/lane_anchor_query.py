"""
LaneAnchorQuery — Level 3 lane representation.

Mỗi "lane" được biểu diễn như một anchor line trong 3D BEV space,
sample đều thành N_points điểm 3D. Mỗi anchor line tương ứng 1 query D-dim
được học để cross-attend vào multi-view image features.

Inspired by:
  - PETRv2 lane queries (Liu et al., ICCV 2023)
  - TopoMLP (Wu et al., CVPR 2023 OpenLane-V2 winner)
  - LaneATT line anchors (Tabelini et al., CVPR 2021)
"""

import math
from typing import Optional

import torch
import torch.nn as nn


class LaneAnchorQuery(nn.Module):
    """
    Generates lane anchor queries as learnable embeddings tied to 3D anchor lines.

    Each lane query carries:
      - A *position prior*: N_points sampled along a 3D anchor line in BEV.
      - A *content embedding*: D-dim learnable feature.

    The position prior is encoded with a sinusoidal+MLP positional encoder
    (analogous to PETR's 3D position embedding), then summed with the content.

    Args:
        num_lanes (int):       Number of lane query slots (e.g. 25).
        num_points (int):      Points sampled per lane (e.g. 200).
        embed_dims (int):      Query feature dimension (default 256).
        pc_range (list[float]): [x_min, y_min, z_min, x_max, y_max, z_max].
        init_strategy (str):   "uniform" | "grid" | "learnable_free".
            "uniform"  — N_lanes anchor lines spaced laterally across the BEV
                          front strip, parallel to ego x-axis (highway prior).
            "grid"     — anchor lines with various angles, like LaneATT's bank.
            "learnable_free" — pure learnable positions (no geometric prior).
    """

    def __init__(self,
                 num_lanes: int = 25,
                 num_points: int = 200,
                 embed_dims: int = 256,
                 pc_range=(-51.2, -51.2, -5.0, 51.2, 51.2, 3.0),
                 init_strategy: str = "uniform"):
        super().__init__()
        self.num_lanes = num_lanes
        self.num_points = num_points
        self.embed_dims = embed_dims
        self.pc_range = pc_range
        self.init_strategy = init_strategy

        # ---- Position prior: [num_lanes, num_points, 3] in BEV coords ----
        anchor_xyz = self._build_anchor_lines()
        # Normalised to [0, 1] for positional encoder
        anchor_xyz_norm = self._normalise(anchor_xyz)
        self.register_buffer("anchor_xyz", anchor_xyz)            # raw, for loss/decode
        # Make normalised positions learnable so the model can deform anchors
        self.anchor_xyz_norm = nn.Parameter(anchor_xyz_norm.clone())

        # ---- Content embeddings ----
        self.lane_embed = nn.Embedding(num_lanes, embed_dims)

        # ---- Positional encoder: 3D -> D ----
        # 3 coords * num_points -> hidden -> embed_dims
        self.position_encoder = nn.Sequential(
            nn.Linear(num_points * 3, embed_dims * 2),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims * 2, embed_dims),
        )

        self._init_weights()

    # ------------------------------------------------------------------ #
    def _build_anchor_lines(self) -> torch.Tensor:
        """Returns [num_lanes, num_points, 3] in metres (BEV)."""
        x_min, y_min, z_min, x_max, y_max, z_max = self.pc_range

        if self.init_strategy == "uniform":
            # Anchor lines run forward (+x), spread across y
            y_starts = torch.linspace(y_min * 0.6, y_max * 0.6, self.num_lanes)
            # Each lane: x in [0, x_max], y constant, z = ground level
            xs = torch.linspace(0.0, x_max * 0.9, self.num_points)
            anchors = torch.zeros(self.num_lanes, self.num_points, 3)
            for i, y in enumerate(y_starts):
                anchors[i, :, 0] = xs
                anchors[i, :, 1] = y
                anchors[i, :, 2] = 0.0
            return anchors

        elif self.init_strategy == "grid":
            # Lane bank with varying angles (LaneATT style, lifted to 3D)
            angles_deg = torch.linspace(-30.0, 30.0, self.num_lanes)
            xs_base = torch.linspace(0.0, x_max * 0.9, self.num_points)
            anchors = torch.zeros(self.num_lanes, self.num_points, 3)
            for i, ang in enumerate(angles_deg):
                rad = ang * math.pi / 180.0
                anchors[i, :, 0] = xs_base * math.cos(rad)
                anchors[i, :, 1] = xs_base * math.sin(rad)
                anchors[i, :, 2] = 0.0
            return anchors

        elif self.init_strategy == "learnable_free":
            # Random init in BEV front half
            anchors = torch.zeros(self.num_lanes, self.num_points, 3)
            anchors[..., 0] = torch.rand(self.num_lanes, self.num_points) * x_max
            anchors[..., 1] = (torch.rand(self.num_lanes, self.num_points) - 0.5) * (y_max - y_min) * 0.6
            return anchors

        else:
            raise ValueError(f"Unknown init_strategy: {self.init_strategy}")

    def _normalise(self, xyz: torch.Tensor) -> torch.Tensor:
        x_min, y_min, z_min, x_max, y_max, z_max = self.pc_range
        out = torch.empty_like(xyz)
        out[..., 0] = (xyz[..., 0] - x_min) / (x_max - x_min)
        out[..., 1] = (xyz[..., 1] - y_min) / (y_max - y_min)
        out[..., 2] = (xyz[..., 2] - z_min) / (z_max - z_min)
        return out.clamp(0.0, 1.0)

    def _init_weights(self):
        nn.init.normal_(self.lane_embed.weight, std=0.02)
        for m in self.position_encoder:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------ #
    def forward(self, batch_size: int) -> dict:
        """
        Returns:
            dict with:
                queries        — [B, num_lanes, embed_dims]   for decoder
                ref_points     — [B, num_lanes, num_points, 3] normalised refs
                anchor_xyz     — [B, num_lanes, num_points, 3] absolute metres
        """
        # Positional encoding from anchor positions
        flat_pos = self.anchor_xyz_norm.flatten(start_dim=1)  # [num_lanes, num_points*3]
        pos_embed = self.position_encoder(flat_pos)           # [num_lanes, embed_dims]

        # Combine content + position
        queries = self.lane_embed.weight + pos_embed          # [num_lanes, embed_dims]

        # Repeat for batch
        queries = queries.unsqueeze(0).expand(batch_size, -1, -1)
        ref_points = self.anchor_xyz_norm.unsqueeze(0).expand(batch_size, -1, -1, -1)
        anchor_xyz = self.anchor_xyz.unsqueeze(0).expand(batch_size, -1, -1, -1)

        return {
            "queries":     queries.contiguous(),
            "ref_points":  ref_points,
            "anchor_xyz":  anchor_xyz,
        }
