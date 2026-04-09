# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
Layer specifications for Diffusion Language Models.

Diffusion LMs use bidirectional (non-causal) attention, similar to BERT.
We reuse the BERT-style layer specs with AttnMaskType.padding.
"""

import warnings

from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules

try:
    import transformer_engine as te  # noqa: F401

    from megatron.core.extensions.transformer_engine import (
        TEDotProductAttention,
        TELayerNormColumnParallelLinear,
        TERowParallelLinear,
    )

    HAVE_TE = True
except ImportError:
    TEDotProductAttention = None
    TELayerNormColumnParallelLinear = None
    TERowParallelLinear = None
    HAVE_TE = False

from megatron.core.transformer.torch_norm import WrappedTorchNorm

try:
    import apex  # noqa: F401

    from megatron.core.fusions.fused_layer_norm import FusedLayerNorm

    HAVE_APEX = True
except ImportError:
    HAVE_APEX = False


def _get_norm_impl(config=None):
    """Return the appropriate norm implementation based on config.normalization.

    FusedLayerNorm (apex) only supports LayerNorm. For RMSNorm and other norms,
    fall back to WrappedTorchNorm which supports LayerNorm, RMSNorm, and L2Norm.
    """
    if HAVE_APEX and (config is None or getattr(config, 'normalization', 'LayerNorm') == 'LayerNorm'):
        return FusedLayerNorm
    return WrappedTorchNorm


# Default for static spec construction (config not yet available).
# This will be overridden at runtime if RMSNorm is requested.
LNImpl = WrappedTorchNorm


def get_diffusion_layer_with_transformer_engine_spec():
    """Diffusion LM layer spec using Transformer Engine (required for fp8 training).

    Uses bidirectional attention (AttnMaskType.padding) instead of causal masking.
    """
    if not HAVE_TE:
        raise ImportError(
            "Transformer Engine is not installed. Use get_diffusion_layer_local_spec() instead."
        )

    return ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            self_attention=ModuleSpec(
                module=SelfAttention,
                params={"attn_mask_type": AttnMaskType.padding},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=TELayerNormColumnParallelLinear,
                    core_attention=TEDotProductAttention,
                    linear_proj=TERowParallelLinear,
                    q_layernorm=IdentityOp,
                    k_layernorm=IdentityOp,
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            mlp=ModuleSpec(
                module=MLP,
                submodules=MLPSubmodules(
                    linear_fc1=TELayerNormColumnParallelLinear,
                    linear_fc2=TERowParallelLinear,
                ),
            ),
            mlp_bda=get_bias_dropout_add,
        ),
    )


def get_diffusion_layer_local_spec(qk_layernorm: bool = False):
    """Diffusion LM layer spec using only MCore modules (no TE dependency).

    Uses bidirectional attention (AttnMaskType.padding) instead of causal masking.

    Args:
        qk_layernorm: Whether to apply layernorm to queries/keys (e.g. Qwen3).
    """
    qk_norm = LNImpl if qk_layernorm else IdentityOp

    return ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=LNImpl,
            self_attention=ModuleSpec(
                module=SelfAttention,
                params={"attn_mask_type": AttnMaskType.padding},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=ColumnParallelLinear,
                    core_attention=DotProductAttention,
                    linear_proj=RowParallelLinear,
                    q_layernorm=qk_norm,
                    k_layernorm=qk_norm,
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=LNImpl,
            mlp=ModuleSpec(
                module=MLP,
                submodules=MLPSubmodules(
                    linear_fc1=ColumnParallelLinear,
                    linear_fc2=RowParallelLinear,
                ),
            ),
            mlp_bda=get_bias_dropout_add,
            sharded_state_dict_keys_map={
                "input_layernorm.": "self_attention.linear_qkv.layer_norm_",
                "pre_mlp_layernorm.": "mlp.linear_fc1.layer_norm_",
            },
        ),
    )


def get_bd3lm_flex_layer_local_spec(qk_layernorm: bool = False):
    """BD3LM layer spec using flex_attention for block-sparse attention.

    Uses FlexDotProductAttention which dispatches to torch.nn.attention.flex_attention
    when a BlockMask is provided. This avoids materializing the full O(L^2) dense
    attention mask and is significantly faster for long sequences.

    Requires PyTorch >= 2.5.

    Args:
        qk_layernorm: Whether to apply layernorm to queries/keys (e.g. Qwen3/SDAR).
    """
    from megatron.core.models.diffusion.bd3lm_attention import FlexDotProductAttention

    qk_norm = LNImpl if qk_layernorm else IdentityOp

    return ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=LNImpl,
            self_attention=ModuleSpec(
                module=SelfAttention,
                params={"attn_mask_type": AttnMaskType.padding},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=ColumnParallelLinear,
                    core_attention=FlexDotProductAttention,
                    linear_proj=RowParallelLinear,
                    q_layernorm=qk_norm,
                    k_layernorm=qk_norm,
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=LNImpl,
            mlp=ModuleSpec(
                module=MLP,
                submodules=MLPSubmodules(
                    linear_fc1=ColumnParallelLinear,
                    linear_fc2=RowParallelLinear,
                ),
            ),
            mlp_bda=get_bias_dropout_add,
            sharded_state_dict_keys_map={
                "input_layernorm.": "self_attention.linear_qkv.layer_norm_",
                "pre_mlp_layernorm.": "mlp.linear_fc1.layer_norm_",
            },
        ),
    )
