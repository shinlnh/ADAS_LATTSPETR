"""
Memory Queue for streaming temporal modeling.

Stores historical query features + their 3D reference points across past
frames, with motion-aware compensation when retrieving them in the current
frame's ego coordinate system.

Used in StreamPETR for objects, here generalised to also handle lane queries.
"""
from typing import Optional

import torch
import torch.nn as nn


class MemoryQueue(nn.Module):
    """
    Args:
        max_len:      Number of past frames to remember (memory window).
        embed_dims:   Query feature dim.
        with_ego_pos: If True, store ego_pose with each entry and rotate
                      ref_points into the current ego frame on read.
    """

    def __init__(self,
                 max_len: int = 4,
                 embed_dims: int = 256,
                 with_ego_pos: bool = True):
        super().__init__()
        self.max_len = max_len
        self.embed_dims = embed_dims
        self.with_ego_pos = with_ego_pos

        # Initialise empty — will hold tensors at run time
        self._reset_state()

    # ------------------------------------------------------------------ #
    def _reset_state(self):
        self.queries_buf = None              # [B, max_len, num_q, D]
        self.ref_xyz_buf = None              # [B, max_len, num_q, 3]
        self.ego_pose_buf = None             # [B, max_len, 4, 4]
        self.timestamp_buf = None            # [B, max_len]
        self.valid_mask = None               # [B, max_len]  (bool)
        self.current_len = 0

    @torch.no_grad()
    def reset(self, batch_size: int, device, dtype=torch.float32):
        """Clear memory at start of a new sequence (e.g., new scene)."""
        self.queries_buf = torch.zeros(
            batch_size, self.max_len, 1, self.embed_dims,
            device=device, dtype=dtype)
        self.ref_xyz_buf = torch.zeros(
            batch_size, self.max_len, 1, 3, device=device, dtype=dtype)
        self.ego_pose_buf = torch.eye(4, device=device, dtype=dtype).unsqueeze(0).unsqueeze(0).expand(
            batch_size, self.max_len, 4, 4).clone()
        self.timestamp_buf = torch.zeros(
            batch_size, self.max_len, device=device, dtype=dtype)
        self.valid_mask = torch.zeros(
            batch_size, self.max_len, device=device, dtype=torch.bool)
        self.current_len = 0

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def push(self,
             queries: torch.Tensor,
             ref_xyz: torch.Tensor,
             ego_pose: torch.Tensor,
             timestamp: torch.Tensor):
        """
        Store the latest frame's queries (only the top-K confident ones are
        usually pushed — caller responsible for selection).

        Args:
            queries:    [B, num_q, D]
            ref_xyz:    [B, num_q, 3]  in this frame's ego coords (metres)
            ego_pose:   [B, 4, 4]  this frame's ego->global
            timestamp:  [B]
        """
        B, num_q, D = queries.shape

        # Lazy init / resize if buffers have wrong shape
        if self.queries_buf is None or self.queries_buf.shape[2] != num_q:
            self.queries_buf = queries.new_zeros(B, self.max_len, num_q, D)
            self.ref_xyz_buf = ref_xyz.new_zeros(B, self.max_len, num_q, 3)
            self.ego_pose_buf = ego_pose.new_zeros(B, self.max_len, 4, 4)
            for b in range(B):
                for t in range(self.max_len):
                    self.ego_pose_buf[b, t] = torch.eye(4, device=ego_pose.device)
            self.timestamp_buf = timestamp.new_zeros(B, self.max_len)
            self.valid_mask = torch.zeros(B, self.max_len,
                                          device=queries.device, dtype=torch.bool)
            self.current_len = 0

        # Shift FIFO: pop oldest, push newest at the end
        self.queries_buf   = torch.roll(self.queries_buf,   -1, dims=1)
        self.ref_xyz_buf   = torch.roll(self.ref_xyz_buf,   -1, dims=1)
        self.ego_pose_buf  = torch.roll(self.ego_pose_buf,  -1, dims=1)
        self.timestamp_buf = torch.roll(self.timestamp_buf, -1, dims=1)
        self.valid_mask    = torch.roll(self.valid_mask,    -1, dims=1)

        self.queries_buf[:, -1]   = queries.detach()
        self.ref_xyz_buf[:, -1]   = ref_xyz.detach()
        self.ego_pose_buf[:, -1]  = ego_pose.detach()
        self.timestamp_buf[:, -1] = timestamp.detach()
        self.valid_mask[:, -1]    = True

        self.current_len = min(self.current_len + 1, self.max_len)

    # ------------------------------------------------------------------ #
    def propagate(self,
                  current_ego_pose: torch.Tensor,
                  current_timestamp: Optional[torch.Tensor] = None) -> dict:
        """
        Retrieve historical queries + propagate ref_points into current ego frame.

        Returns:
            dict with:
                queries:  [B, max_len * num_q, D]
                ref_xyz:  [B, max_len * num_q, 3]  in current ego frame
                mask:     [B, max_len * num_q]    True = valid history slot
        """
        if self.queries_buf is None or self.current_len == 0:
            # No history yet — return empty tensors
            B = current_ego_pose.shape[0]
            device = current_ego_pose.device
            dtype = current_ego_pose.dtype
            return {
                'queries': torch.zeros(B, 0, self.embed_dims, device=device, dtype=dtype),
                'ref_xyz': torch.zeros(B, 0, 3, device=device, dtype=dtype),
                'mask':    torch.zeros(B, 0, dtype=torch.bool, device=device),
            }

        B, T, num_q, D = self.queries_buf.shape

        # Transform each past frame's ref_xyz into current ego frame
        # past_ego_to_global = ego_pose_buf[b, t]
        # current_global_to_ego = inv(current_ego_pose[b])
        # past_to_current = current_global_to_ego @ past_ego_to_global
        cur_inv = torch.inverse(current_ego_pose)                       # [B, 4, 4]

        # [B, T, 4, 4]
        past_to_cur = torch.einsum('bij,btjk->btik', cur_inv, self.ego_pose_buf)

        # Apply to ref_xyz: [B, T, num_q, 3] -> homog -> transform
        ones = torch.ones_like(self.ref_xyz_buf[..., :1])
        ref_h = torch.cat([self.ref_xyz_buf, ones], dim=-1)              # [B, T, num_q, 4]
        ref_xyz_cur = torch.einsum('btij,btqj->btqi', past_to_cur, ref_h)[..., :3]

        # Flatten temporal dim
        queries_flat = self.queries_buf.reshape(B, T * num_q, D)
        ref_flat = ref_xyz_cur.reshape(B, T * num_q, 3)

        # Validity mask
        mask_per_t = self.valid_mask.unsqueeze(-1).expand(B, T, num_q).reshape(B, T * num_q)

        return {
            'queries': queries_flat,
            'ref_xyz': ref_flat,
            'mask':    mask_per_t,
        }
