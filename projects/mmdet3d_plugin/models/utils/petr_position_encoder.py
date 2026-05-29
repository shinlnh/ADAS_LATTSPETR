"""
3D Position Encoder for PETR-style models.

Each pixel (u, v) in the multi-view feature map is lifted to a frustum of 3D
points sampled along the camera ray. The frustum's 3D coords (in ego frame)
are encoded via a small MLP and added to the image features, producing
"3D-aware" features that the transformer decoder can attend to.

References:
  - PETR (ECCV 2022) — original 3D PE
  - StreamPETR (ICCV 2023) — same PE module
"""
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PETR3DPositionEncoder(nn.Module):
    """
    Args:
        feat_channels:  Channels of input feature map (FPN output, e.g. 256).
        embed_dims:     Output feature channels (typically same as feat_channels).
        depth_num:      Number of depth samples along each camera ray (e.g. 64).
        depth_start:    Min depth in metres (e.g. 1.0).
        position_range: [x_min, y_min, z_min, x_max, y_max, z_max] in ego frame.
        LID:            If True, depth bins are spaced by Linear-Increasing Discretization
                        (denser near, sparser far). Else uniform spacing.
        with_fpe:       If True, multiply position embed by a "feature-guided"
                        sigmoid gate (PETRv2's FeatureGuidedPE).
    """

    def __init__(self,
                 feat_channels: int = 256,
                 embed_dims: int = 256,
                 depth_num: int = 64,
                 depth_start: float = 1.0,
                 position_range=(-61.2, -61.2, -10.0, 61.2, 61.2, 10.0),
                 LID: bool = True,
                 with_fpe: bool = True):
        super().__init__()
        self.feat_channels = feat_channels
        self.embed_dims = embed_dims
        self.depth_num = depth_num
        self.depth_start = depth_start
        self.position_range = position_range
        self.LID = LID
        self.with_fpe = with_fpe

        # Position embedding MLP: 3*depth_num -> 4*embed_dims -> embed_dims
        position_dim = 3 * depth_num
        self.position_encoder = nn.Sequential(
            nn.Conv2d(position_dim, embed_dims * 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dims * 4, embed_dims, 1),
        )

        if with_fpe:
            # Feature-guided gate (PETRv2)
            self.fpe = nn.Sequential(
                nn.Conv2d(feat_channels, embed_dims, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(embed_dims, embed_dims, 1),
                nn.Sigmoid(),
            )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------ #
    def _depth_bins(self, device, dtype) -> torch.Tensor:
        """Returns [depth_num] depth values in metres."""
        x_max = self.position_range[3]
        depth_end = x_max
        if self.LID:
            # bin_idx² style spacing — denser near, sparser far
            idx = torch.arange(self.depth_num, device=device, dtype=dtype)
            bin_size = (depth_end - self.depth_start) / (
                self.depth_num * (1 + self.depth_num))
            depths = self.depth_start + bin_size * idx * (idx + 1)
        else:
            depths = torch.linspace(
                self.depth_start, depth_end, self.depth_num,
                device=device, dtype=dtype)
        return depths

    def _build_frustum(self,
                       B: int, N: int, H: int, W: int,
                       img_metas,
                       device, dtype) -> torch.Tensor:
        """
        Build the 3D position grid for each (cam, pixel) location.

        Returns:
            ego_xyz_norm: [B, N, depth_num*3, H, W]  normalised to position_range
        """
        # 1. Pixel grid in image (assumed pre-resize) coords
        # FPN feature is at H x W, stride=16 by default, image was padded to (pad_H, pad_W)
        pad_h, pad_w = img_metas['pad_h'], img_metas['pad_w']
        stride_h = pad_h / H
        stride_w = pad_w / W

        u = (torch.arange(W, device=device, dtype=dtype) + 0.5) * stride_w
        v = (torch.arange(H, device=device, dtype=dtype) + 0.5) * stride_h
        vv, uu = torch.meshgrid(v, u, indexing='ij')                    # [H, W]

        depths = self._depth_bins(device, dtype)                        # [D]
        D = self.depth_num

        # Pixel rays at all depths: cam_xyz = (u*d, v*d, d)  [D, H, W, 3]
        cam_xyz = torch.stack([
            uu.unsqueeze(0) * depths.view(D, 1, 1),
            vv.unsqueeze(0) * depths.view(D, 1, 1),
            depths.view(D, 1, 1).expand(D, H, W),
        ], dim=-1)                                                      # [D, H, W, 3]

        # Lift each cam's pixels into ego frame
        # img_metas should contain 'lidar2img': [B, N, 4, 4] mapping ego -> image
        lidar2img = img_metas['lidar2img'].to(device=device, dtype=dtype)  # [B, N, 4, 4]
        img2lidar = torch.inverse(lidar2img)                            # [B, N, 4, 4]

        # cam_xyz to homog: append ones
        cam_xyz_h = torch.cat([cam_xyz, torch.ones_like(cam_xyz[..., :1])],
                              dim=-1)                                   # [D, H, W, 4]

        # Apply per-cam inverse projection
        # ego = img2lidar @ cam_xyz_h^T  -> need to broadcast
        # cam_xyz_h: [D, H, W, 4] -> [1, 1, D, H, W, 4, 1]
        # img2lidar: [B, N, 4, 4] -> [B, N, 1, 1, 1, 4, 4]
        ego = torch.einsum(
            'bnij,dhwj->bndhwi',
            img2lidar, cam_xyz_h)                                       # [B, N, D, H, W, 4]
        ego_xyz = ego[..., :3] / ego[..., 3:4].clamp_min(1e-5)          # [B, N, D, H, W, 3]

        # Normalise to [0, 1] over position_range
        x_min, y_min, z_min, x_max, y_max, z_max = self.position_range
        ego_xyz_norm = ego_xyz.clone()
        ego_xyz_norm[..., 0] = (ego_xyz[..., 0] - x_min) / (x_max - x_min)
        ego_xyz_norm[..., 1] = (ego_xyz[..., 1] - y_min) / (y_max - y_min)
        ego_xyz_norm[..., 2] = (ego_xyz[..., 2] - z_min) / (z_max - z_min)
        ego_xyz_norm = ego_xyz_norm.clamp(0.0, 1.0)

        # Reshape to [B, N, D*3, H, W]
        ego_xyz_norm = ego_xyz_norm.permute(0, 1, 2, 5, 3, 4).reshape(
            B, N, D * 3, H, W)
        return ego_xyz_norm

    # ------------------------------------------------------------------ #
    def forward(self,
                img_feats: torch.Tensor,
                img_metas: dict) -> torch.Tensor:
        """
        Args:
            img_feats:  [B, N, C, H, W]  multi-view FPN features (single level).
            img_metas:  dict with keys:
                          'lidar2img' [B, N, 4, 4]
                          'pad_h', 'pad_w' (int)

        Returns:
            img_feats_pe: [B, N, embed_dims, H, W]  features + 3D position embed.
        """
        B, N, C, H, W = img_feats.shape
        device, dtype = img_feats.device, img_feats.dtype

        # Build geometric coordinates in fp32. Matrix inverse is not supported
        # for fp16 and should stay numerically stable even under AMP.
        coords_norm = self._build_frustum(
            B, N, H, W, img_metas, device, torch.float32).to(dtype=dtype)
        # [B, N, D*3, H, W] -> apply MLP per (B*N) sample
        coords_flat = coords_norm.flatten(0, 1)                         # [B*N, D*3, H, W]
        pos_embed = self.position_encoder(coords_flat)                  # [B*N, E, H, W]

        if self.with_fpe:
            feat_flat = img_feats.flatten(0, 1)                         # [B*N, C, H, W]
            gate = self.fpe(feat_flat)                                  # [B*N, E, H, W]
            pos_embed = pos_embed * gate

        # Add to image features (assumes C == embed_dims)
        feat_flat = img_feats.flatten(0, 1)
        if feat_flat.shape[1] != pos_embed.shape[1]:
            raise ValueError(
                f'feat_channels ({feat_flat.shape[1]}) must match embed_dims '
                f'({pos_embed.shape[1]})')
        feat_pe = feat_flat + pos_embed

        return feat_pe.reshape(B, N, -1, H, W)
