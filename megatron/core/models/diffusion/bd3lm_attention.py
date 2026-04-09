# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
BD3LM-specific attention implementations.

Provides DotProductAttention variants that support BD3LM's block-sparse
attention mask via:
  1. Dense SDPA (default): [1, 1, 2L, 2L] boolean mask → O(L^2) memory
  2. flex_attention (PyTorch 2.5+): BlockMask → compiled block-sparse kernel

The flex_attention backend is significantly more memory-efficient and faster
for long sequences since it exploits the block-sparse structure of BD3LM's
three-part mask (M_BD | M_OBC | M_BC) without materializing the full matrix.

Usage:
    In pretrain_bd3lm.py, select the backend via --diffusion-attn-backend:
      - "dense" (default): uses standard DotProductAttention with 4D mask
      - "flex": uses FlexDotProductAttention with compiled BlockMask
"""

from typing import Optional

import torch
from torch import Tensor

from megatron.core import parallel_state, tensor_parallel
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.transformer_config import TransformerConfig

try:
    from torch.nn.attention.flex_attention import (
        BlockMask,
        flex_attention as _torch_flex_attention,
    )
    _FLEX_AVAILABLE = True
except ImportError:
    _FLEX_AVAILABLE = False
    BlockMask = None


class FlexDotProductAttention(DotProductAttention):
    """DotProductAttention variant that supports flex_attention with BlockMask.

    When the attention_mask is a flex_attention BlockMask, this module uses
    torch.nn.attention.flex_attention for efficient block-sparse computation.
    Otherwise, it falls back to the parent DotProductAttention (dense SDPA).

    This enables BD3LM training with O(L) memory for attention instead of O(L^2).
    """

    def __init__(self, config: TransformerConfig, layer_number: int, attn_mask_type: AttnMaskType, **kwargs):
        super().__init__(config, layer_number, attn_mask_type, **kwargs)
        if not _FLEX_AVAILABLE:
            raise ImportError(
                "flex_attention requires PyTorch >= 2.5. "
                "Install a newer PyTorch or use --diffusion-attn-backend dense."
            )
        # Compile flex_attention for performance (optional, can be disabled for debugging)
        self._flex_attention = torch.compile(_torch_flex_attention)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Optional[Tensor],
        attn_mask_type: Optional[AttnMaskType] = None,
        attention_bias: Optional[Tensor] = None,
        packed_seq_params=None,
    ):
        """Forward pass with flex_attention dispatch.

        If attention_mask is a BlockMask, uses flex_attention.
        Otherwise, falls back to parent DotProductAttention.

        Tensor layout expected by Megatron (input):
            query, key, value: [s, b, np, hn]  (seq_len, batch, num_heads, head_dim)

        flex_attention expects:
            [b, np, s, hn]  (batch, num_heads, seq_len, head_dim)
        """
        if _FLEX_AVAILABLE and isinstance(attention_mask, BlockMask):
            return self._forward_flex(query, key, value, attention_mask)
        else:
            # Fallback to dense SDPA via parent class
            return super().forward(
                query, key, value, attention_mask,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
            )

    def _forward_flex(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        block_mask: 'BlockMask',
    ) -> Tensor:
        """Forward pass using flex_attention with BlockMask.

        Args:
            query: [s, b, np, hn]
            key: [s, b, nkv, hn]
            value: [s, b, nkv, hn]
            block_mask: flex_attention BlockMask

        Returns:
            context: [s, b, np * hn]  (Megatron's expected output format)
        """
        # Expand KV heads for GQA
        if self.num_attention_heads_per_partition // self.num_query_groups_per_partition > 1:
            key = key.repeat_interleave(
                self.num_attention_heads_per_partition // self.num_query_groups_per_partition, dim=2
            )
            value = value.repeat_interleave(
                self.num_attention_heads_per_partition // self.num_query_groups_per_partition, dim=2
            )

        # Transpose from Megatron layout [s, b, np, hn] to flex layout [b, np, s, hn]
        sq, b, np, hn = query.shape
        query = query.permute(1, 2, 0, 3).contiguous()   # [b, np, s, hn]
        key = key.permute(1, 2, 0, 3).contiguous()       # [b, np, s, hn]
        value = value.permute(1, 2, 0, 3).contiguous()    # [b, np, s, hn]

        # flex_attention: [b, np, s, hn] -> [b, np, s, hn]
        context = self._flex_attention(
            query, key, value,
            block_mask=block_mask,
            scale=self.softmax_scale,
        )

        # Apply attention dropout (if training)
        if self.training and self.config.attention_dropout > 0:
            if not self.config.sequence_parallel:
                with tensor_parallel.get_cuda_rng_tracker().fork():
                    context = self.attention_dropout(context)
            else:
                context = self.attention_dropout(context)

        # Transpose back to Megatron layout [b, np, s, hn] -> [s, b, np * hn]
        context = context.permute(2, 0, 1, 3).contiguous()  # [s, b, np, hn]
        context = context.view(sq, b, np * hn)               # [s, b, np * hn]

        return context
