"""
Shared transformer decoder for object queries + lane queries.

A stack of standard transformer decoder layers (self-attn + cross-attn + FFN).
Both object queries and lane queries are concatenated along the query
dimension and pass through the same layers — this is the core Level 3
"unification" design.

Cross-attention key/value = multi-view image features (flattened spatially).
"""
from typing import Optional

import torch
import torch.nn as nn


class StreamPETRDecoderLayer(nn.Module):
    """One decoder layer: self-attn -> cross-attn -> FFN."""

    def __init__(self,
                 embed_dims: int = 256,
                 num_heads: int = 8,
                 ffn_channels: int = 2048,
                 dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dims, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(
            embed_dims, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, ffn_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(ffn_channels, embed_dims),
        )
        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.norm3 = nn.LayerNorm(embed_dims)
        self.dropout = nn.Dropout(dropout)

    def forward(self,
                queries: torch.Tensor,
                memory: torch.Tensor,
                query_pos: Optional[torch.Tensor] = None,
                memory_pos: Optional[torch.Tensor] = None,
                memory_mask: Optional[torch.Tensor] = None,
                query_attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            queries:    [B, Q, D]
            memory:     [B, M, D]  (flattened multi-view image features)
            query_pos:  [B, Q, D]  query positional embed
            memory_pos: [B, M, D]  memory (image) positional embed
            memory_mask: [B, M]   True => ignore
            query_attn_mask: [B, Q, Q] or [Q, Q]  True => block

        Returns:
            queries: [B, Q, D]
        """
        # Self-attention among queries
        q = k = self._add_pos(queries, query_pos)
        attn_out, _ = self.self_attn(
            q, k, queries,
            attn_mask=query_attn_mask if query_attn_mask is not None and query_attn_mask.dim() == 2 else None,
            need_weights=False,
        )
        queries = self.norm1(queries + self.dropout(attn_out))

        # Cross-attention to image features
        q = self._add_pos(queries, query_pos)
        k = self._add_pos(memory, memory_pos)
        attn_out, _ = self.cross_attn(
            q, k, memory,
            key_padding_mask=memory_mask,
            need_weights=False,
        )
        queries = self.norm2(queries + self.dropout(attn_out))

        # FFN
        ffn_out = self.ffn(queries)
        queries = self.norm3(queries + self.dropout(ffn_out))

        return queries

    @staticmethod
    def _add_pos(x: torch.Tensor, pos: Optional[torch.Tensor]) -> torch.Tensor:
        return x if pos is None else x + pos


class StreamPETRDecoder(nn.Module):
    """Stack of decoder layers. Returns intermediate outputs for deep supervision."""

    def __init__(self,
                 num_layers: int = 6,
                 embed_dims: int = 256,
                 num_heads: int = 8,
                 ffn_channels: int = 2048,
                 dropout: float = 0.1,
                 return_intermediate: bool = True):
        super().__init__()
        self.layers = nn.ModuleList([
            StreamPETRDecoderLayer(embed_dims, num_heads, ffn_channels, dropout)
            for _ in range(num_layers)
        ])
        self.return_intermediate = return_intermediate

    def forward(self,
                queries: torch.Tensor,
                memory: torch.Tensor,
                query_pos: Optional[torch.Tensor] = None,
                memory_pos: Optional[torch.Tensor] = None,
                memory_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Returns:
            If return_intermediate: [num_layers, B, Q, D]
            Else: [B, Q, D]
        """
        intermediates = []
        for layer in self.layers:
            queries = layer(queries, memory,
                            query_pos=query_pos,
                            memory_pos=memory_pos,
                            memory_mask=memory_mask)
            if self.return_intermediate:
                intermediates.append(queries)

        if self.return_intermediate:
            return torch.stack(intermediates, dim=0)
        return queries
