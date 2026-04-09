# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from megatron.core.models.diffusion.diffusion_model import DiffusionLanguageModel
from megatron.core.models.diffusion.editflow_model import EditFlowLanguageModel
from megatron.core.models.diffusion.diffusion_layer_specs import (
    get_diffusion_layer_local_spec,
    get_diffusion_layer_with_transformer_engine_spec,
)

try:
    from megatron.core.models.diffusion.diffusion_layer_specs import get_bd3lm_flex_layer_local_spec
    _HAS_FLEX_SPEC = True
except ImportError:
    _HAS_FLEX_SPEC = False
from megatron.training import print_rank_0
from megatron.training.arguments import core_transformer_config_from_args


def diffusion_builder(args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None):
    print_rank_0('building Diffusion Language Model ...')
    if config is None:
        config = core_transformer_config_from_args(args)

    use_te = args.transformer_impl == "transformer_engine"
    if use_te:
        transformer_layer_spec = get_diffusion_layer_with_transformer_engine_spec()
    else:
        transformer_layer_spec = get_diffusion_layer_local_spec(
            qk_layernorm=config.qk_layernorm,
        )

    model = DiffusionLanguageModel(
        config=config,
        transformer_layer_spec=transformer_layer_spec,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        parallel_output=True,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        position_embedding_type=args.position_embedding_type,
        rotary_percent=args.rotary_percent,
        rotary_base=args.rotary_base,
        vp_stage=vp_stage,
        pg_collection=pg_collection,
    )

    return model


def bd3lm_builder(args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None):
    """Build a DiffusionLanguageModel for BD3LM training.

    Selects flex_attention layer spec when --diffusion-attn-backend flex is set,
    otherwise uses the standard dense attention spec.
    """
    print_rank_0('building BD3LM Diffusion Language Model ...')
    if config is None:
        config = core_transformer_config_from_args(args)

    attn_backend = getattr(args, 'diffusion_attn_backend', 'dense')
    use_te = args.transformer_impl == "transformer_engine"

    if attn_backend == 'flex' and not use_te and _HAS_FLEX_SPEC:
        print_rank_0('  Using flex_attention backend for BD3LM block-sparse attention.')
        transformer_layer_spec = get_bd3lm_flex_layer_local_spec(
            qk_layernorm=config.qk_layernorm,
        )
    elif use_te:
        transformer_layer_spec = get_diffusion_layer_with_transformer_engine_spec()
    else:
        transformer_layer_spec = get_diffusion_layer_local_spec(
            qk_layernorm=config.qk_layernorm,
        )

    model = DiffusionLanguageModel(
        config=config,
        transformer_layer_spec=transformer_layer_spec,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        parallel_output=True,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        position_embedding_type=args.position_embedding_type,
        rotary_percent=args.rotary_percent,
        rotary_base=args.rotary_base,
        vp_stage=vp_stage,
        pg_collection=pg_collection,
    )

    return model


def editflow_builder(args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None):
    """Build an EditFlowLanguageModel.

    Identical architecture to DiffusionLanguageModel plus three extra output heads:
        sub_logits  : token distribution for substitutions  [b, s, v]
        ins_logits  : token distribution for insertions     [b, s, v]
        rate_heads  : per-position rates (sub/del/ins) via Softplus  [b, s, 3]

    The EditFlow loss (survival + positive edit terms) is computed externally
    in pretrain_editflow.py, not inside the model.
    """
    print_rank_0('building EditFlow Language Model ...')
    if config is None:
        config = core_transformer_config_from_args(args)

    use_te = args.transformer_impl == "transformer_engine"
    if use_te:
        transformer_layer_spec = get_diffusion_layer_with_transformer_engine_spec()
    else:
        transformer_layer_spec = get_diffusion_layer_local_spec(
            qk_layernorm=config.qk_layernorm,
        )

    model = EditFlowLanguageModel(
        config=config,
        transformer_layer_spec=transformer_layer_spec,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        parallel_output=True,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        position_embedding_type=args.position_embedding_type,
        rotary_percent=args.rotary_percent,
        rotary_base=args.rotary_base,
        vp_stage=vp_stage,
        pg_collection=pg_collection,
    )

    return model
