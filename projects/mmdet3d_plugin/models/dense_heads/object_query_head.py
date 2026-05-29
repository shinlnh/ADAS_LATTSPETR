"""
Object Query Head — decode object queries to 3D bounding boxes.

After the shared decoder, the object portion of the unified queries is
passed through:
  - A classification branch  -> num_classes logits
  - A regression branch      -> (dx, dy, dz, w, l, h, sin(yaw), cos(yaw), vx, vy)

Compatible with StreamPETR's bbox coder / loss conventions.
"""
from typing import List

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


class ObjectQueryHead(nn.Module):
    """
    Args:
        embed_dims:    Query feature dim (e.g. 256).
        num_classes:   Number of object classes (10 for nuScenes).
        code_size:     Regression dims (10 for nuScenes: xyz + wlh + sin/cos yaw + vxvy).
        num_decoder_layers: Number of decoder layers (for aux losses).
        pc_range:      [x_min, y_min, z_min, x_max, y_max, z_max].
    """

    def __init__(self,
                 embed_dims: int = 256,
                 num_classes: int = 10,
                 code_size: int = 10,
                 num_decoder_layers: int = 6,
                 pc_range=(-51.2, -51.2, -5.0, 51.2, 51.2, 3.0)):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_classes = num_classes
        self.code_size = code_size
        self.num_decoder_layers = num_decoder_layers
        self.pc_range = pc_range

        # One classification and one regression head per decoder layer (deep supervision)
        self.cls_branches = nn.ModuleList([
            _build_mlp(embed_dims, embed_dims, num_classes, num_layers=3)
            for _ in range(num_decoder_layers)
        ])
        self.reg_branches = nn.ModuleList([
            _build_mlp(embed_dims, embed_dims, code_size, num_layers=3, with_ln=False)
            for _ in range(num_decoder_layers)
        ])

        self._init_weights()

    def _init_weights(self):
        # Focal-loss style bias init for cls
        bias_value = -2.0  # ~= log(prior / (1 - prior)), prior=0.01
        for m in self.cls_branches:
            for layer in m:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)
            # Final layer bias
            m[-1].bias.data.fill_(bias_value)

        for m in self.reg_branches:
            for layer in m:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

    # ------------------------------------------------------------------ #
    def forward(self, decoded_queries: torch.Tensor,
                ref_xyz_norm: torch.Tensor) -> dict:
        """
        Args:
            decoded_queries: [L, B, num_obj_q, D]  per-layer outputs from decoder.
            ref_xyz_norm:    [B, num_obj_q, 3]    initial reference points (normalised).

        Returns:
            dict with:
                cls_scores: [L, B, num_obj_q, num_classes]
                bbox_preds: [L, B, num_obj_q, code_size]  in *real-world metres*.
        """
        L, B, Q, D = decoded_queries.shape
        cls_outs = []
        reg_outs = []

        # Inverse-sigmoid reference (so the model can add deltas in logit space)
        def _inv_sigmoid(x, eps=1e-5):
            x = x.clamp(eps, 1 - eps)
            return torch.log(x / (1 - x))

        ref_logit = _inv_sigmoid(ref_xyz_norm)                          # [B, Q, 3]
        x_min, y_min, z_min, x_max, y_max, z_max = self.pc_range
        rng = torch.tensor([x_max - x_min, y_max - y_min, z_max - z_min],
                           device=decoded_queries.device, dtype=decoded_queries.dtype)
        org = torch.tensor([x_min, y_min, z_min],
                           device=decoded_queries.device, dtype=decoded_queries.dtype)

        for lvl in range(L):
            q = decoded_queries[lvl]                                    # [B, Q, D]
            cls = self.cls_branches[lvl](q)                             # [B, Q, num_classes]
            reg = self.reg_branches[lvl](q)                             # [B, Q, code_size]

            # Refine xyz: ref + delta in logit space, then sigmoid -> world coords
            refined_xyz_logit = ref_logit + reg[..., :3]
            refined_xyz_norm = refined_xyz_logit.sigmoid()
            refined_xyz_world = refined_xyz_norm * rng + org
            reg = torch.cat([refined_xyz_world, reg[..., 3:]], dim=-1)

            cls_outs.append(cls)
            reg_outs.append(reg)

        return {
            'cls_scores': torch.stack(cls_outs, dim=0),
            'bbox_preds': torch.stack(reg_outs, dim=0),
        }
