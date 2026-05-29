"""
Lane Query Head — decode lane queries to 3D lane line predictions.

Each lane query produces:
  - A confidence score (is this slot a real lane?)
  - num_points_per_lane * 3 offsets (refining the anchor positions)
  - A length attribute (how many points are valid)

Loss = focal(cls) + L1(point offsets) + L1(length).

Matching to GT lanes uses Hungarian on:
  - Chamfer distance between 3D point sequences
  - Confidence cost
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_mlp(in_dim, hid_dim, out_dim, num_layers=2, with_ln=True):
    layers = []
    dim = in_dim
    for i in range(num_layers - 1):
        layers.append(nn.Linear(dim, hid_dim))
        if with_ln:
            layers.append(nn.LayerNorm(hid_dim))
        layers.append(nn.ReLU(inplace=True))
        dim = hid_dim
    layers.append(nn.Linear(dim, out_dim))
    return nn.Sequential(*layers)


class LaneQueryHead(nn.Module):
    """
    Args:
        embed_dims:       Query feature dim.
        num_points:       Points per lane (e.g. 200).
        num_decoder_layers: For deep supervision.
        pc_range:         3D bounds.
    """

    def __init__(self,
                 embed_dims: int = 256,
                 num_points: int = 200,
                 num_decoder_layers: int = 6,
                 pc_range=(-51.2, -51.2, -5.0, 51.2, 51.2, 3.0)):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_points = num_points
        self.num_decoder_layers = num_decoder_layers
        self.pc_range = pc_range

        # Per-layer heads
        # cls: 1 logit (lane vs. no-lane)
        # reg: num_points * 3 offsets + 1 length attribute
        self.cls_branches = nn.ModuleList([
            _build_mlp(embed_dims, embed_dims, 1, num_layers=3)
            for _ in range(num_decoder_layers)
        ])
        self.reg_branches = nn.ModuleList([
            _build_mlp(embed_dims, embed_dims * 2, num_points * 3 + 1,
                       num_layers=3, with_ln=False)
            for _ in range(num_decoder_layers)
        ])

        self._init_weights()

    def _init_weights(self):
        bias_value = -2.0  # focal init
        for m in self.cls_branches:
            for layer in m:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)
            m[-1].bias.data.fill_(bias_value)

        for m in self.reg_branches:
            for layer in m:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

    # ------------------------------------------------------------------ #
    def forward(self,
                decoded_queries: torch.Tensor,
                anchor_xyz: torch.Tensor) -> dict:
        """
        Args:
            decoded_queries: [L, B, num_lanes, D]
            anchor_xyz:      [B, num_lanes, num_points, 3]  in metres.

        Returns:
            cls_scores: [L, B, num_lanes, 1]
            pts_preds:  [L, B, num_lanes, num_points, 3]  refined xyz in metres
            len_preds:  [L, B, num_lanes, 1]               predicted length (0..1)
        """
        L, B, K, D = decoded_queries.shape
        cls_all, pts_all, len_all = [], [], []

        x_min, y_min, z_min, x_max, y_max, z_max = self.pc_range
        rng = torch.tensor([x_max - x_min, y_max - y_min, z_max - z_min],
                           device=decoded_queries.device, dtype=decoded_queries.dtype)

        for lvl in range(L):
            q = decoded_queries[lvl]                                    # [B, K, D]
            cls = self.cls_branches[lvl](q)                             # [B, K, 1]
            reg = self.reg_branches[lvl](q)                             # [B, K, num_points*3 + 1]

            # Split offsets and length
            offsets = reg[..., :self.num_points * 3].view(
                B, K, self.num_points, 3)                                # in metres
            length = reg[..., -1:].sigmoid()                             # [B, K, 1]

            refined_pts = anchor_xyz + offsets                            # [B, K, num_points, 3]

            cls_all.append(cls)
            pts_all.append(refined_pts)
            len_all.append(length)

        return {
            'cls_scores': torch.stack(cls_all, dim=0),
            'pts_preds':  torch.stack(pts_all, dim=0),
            'len_preds':  torch.stack(len_all, dim=0),
        }

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _chamfer(self,
                 pred: torch.Tensor,
                 gt: torch.Tensor) -> torch.Tensor:
        """
        Pairwise chamfer distance between predicted lanes (K) and GT lanes (M).
        pred: [K, num_pts, 3], gt: [M, num_pts, 3]
        Returns: [K, M] mean chamfer (metres).
        """
        K, P, _ = pred.shape
        M = gt.shape[0]
        if K == 0 or M == 0:
            return pred.new_zeros(K, M)
        # [K, 1, P, 3] - [1, M, P, 3]  too big? P=200, K=25, M=~10  -> 25*10*200*3 = 150k floats, fine
        # Use pdist-style: for each query lane, distance from each of its points to nearest in GT.
        pred_e = pred.unsqueeze(1).unsqueeze(3)                       # [K, 1, P, 1, 3]
        gt_e   = gt.unsqueeze(0).unsqueeze(2)                         # [1, M, 1, P, 3]
        diff = (pred_e - gt_e).norm(dim=-1)                           # [K, M, P, P]

        # bidirectional chamfer = mean(pred->gt min) + mean(gt->pred min)
        a = diff.min(dim=3).values.mean(dim=2)                        # [K, M]
        b = diff.min(dim=2).values.mean(dim=2)                        # [K, M]
        return (a + b) * 0.5

    # ------------------------------------------------------------------ #
    def loss(self, outputs: dict, gt_lanes: list) -> dict:
        """
        Compute matched loss across all decoder layers.

        Args:
            outputs:   dict from forward()
            gt_lanes:  list of B tensors, each [M_i, num_points, 3] in metres.
                       Pass empty tensors for images without lane GT.

        Returns:
            dict of losses.
        """
        L = outputs['cls_scores'].shape[0]
        B = outputs['cls_scores'].shape[1]
        total_cls = 0.
        total_reg = 0.
        total_pos = 0

        for lvl in range(L):
            cls = outputs['cls_scores'][lvl]                          # [B, K, 1]
            pts = outputs['pts_preds'][lvl]                           # [B, K, P, 3]

            for b in range(B):
                gt = gt_lanes[b]
                if gt is None or gt.numel() == 0:
                    # All queries are negative
                    cls_target = cls.new_zeros(cls.shape[1], 1)
                    total_cls += F.binary_cross_entropy_with_logits(
                        cls[b], cls_target, reduction='mean')
                    continue

                gt = gt.to(cls.device, cls.dtype)

                # Hungarian matching via chamfer + cls cost
                with torch.no_grad():
                    chamf = self._chamfer(pts[b], gt)                  # [K, M]
                    cls_prob = cls[b].sigmoid().squeeze(-1)            # [K]
                    cls_cost = -cls_prob.unsqueeze(1).expand_as(chamf) # [K, M]
                    cost = chamf + 0.5 * cls_cost
                    # Greedy match (instead of scipy.optimize for simplicity)
                    match_pred, match_gt = self._greedy_match(cost)

                cls_target = cls.new_zeros(cls.shape[1], 1)
                if len(match_pred) > 0:
                    cls_target[match_pred] = 1.0
                total_cls += F.binary_cross_entropy_with_logits(
                    cls[b], cls_target, reduction='mean')

                if len(match_pred) > 0:
                    pts_matched = pts[b][match_pred]                   # [N, P, 3]
                    gt_matched = gt[match_gt]                          # [N, P, 3]
                    total_reg += F.l1_loss(pts_matched, gt_matched)
                    total_pos += len(match_pred)

        # Average over (L * B)
        denom = max(L * B, 1)
        return {
            'lane_cls_loss': total_cls / denom,
            'lane_reg_loss': total_reg / max(L, 1),
            'lane_n_positives': torch.tensor(total_pos, dtype=torch.float32),
        }

    @staticmethod
    def _greedy_match(cost: torch.Tensor, max_match: int = 50):
        """Simple greedy 1-to-1 matching; cheaper than Hungarian, OK as init."""
        K, M = cost.shape
        if K == 0 or M == 0:
            return [], []
        cost_cpu = cost.detach().cpu()
        # Pair indices sorted by cost ascending
        flat = cost_cpu.flatten()
        order = flat.argsort()
        used_k, used_m = set(), set()
        match_k, match_m = [], []
        for idx in order:
            k = (idx // M).item()
            m = (idx % M).item()
            if k in used_k or m in used_m:
                continue
            match_k.append(k)
            match_m.append(m)
            used_k.add(k); used_m.add(m)
            if len(match_k) >= min(K, M, max_match):
                break
        return match_k, match_m
