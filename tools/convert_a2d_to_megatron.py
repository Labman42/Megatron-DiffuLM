#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
Convert a HuggingFace AR model (e.g. Qwen3-1.7B-Base) to Megatron-LM
DiffusionLanguageModel checkpoint format.

A2D (AutoRegressive-to-Diffusion) conversion:
  - Loads HF AR model weights
  - Maps weight names to Megatron's DiffusionLanguageModel parameter paths
  - Handles GQA: Q/K/V are interleaved into [Q,K,V] per group for Megatron
  - Extends vocabulary by 1 token for [MASK] (randomly initialized)
  - Saves a Megatron-style checkpoint (release format, no TP/PP sharding)

Supported source architectures:
  - Qwen3 (num_heads=16, num_kv_heads=8 for 1.7B)
  - Any GQA model with the same HF naming convention (llama-style)

Usage:
    python tools/convert_a2d_to_megatron.py \\
        --hf-model-path /path/to/Qwen3-1.7B \\
        --output-path /path/to/megatron-ckpt \\
        --mask-token-id 151667

Weight mapping (HF -> Megatron):
    model.embed_tokens.weight              -> embedding.word_embeddings.weight
    model.layers.{i}.self_attn.{q,k,v}_proj.weight
                                           -> encoder.layers.{i}.self_attention.linear_qkv.weight
    model.layers.{i}.self_attn.o_proj.weight
                                           -> encoder.layers.{i}.self_attention.linear_proj.weight
    model.layers.{i}.mlp.{gate,up}_proj.weight
                                           -> encoder.layers.{i}.mlp.linear_fc1.weight
    model.layers.{i}.mlp.down_proj.weight  -> encoder.layers.{i}.mlp.linear_fc2.weight
    model.layers.{i}.input_layernorm.weight
                                           -> encoder.layers.{i}.input_layernorm.weight
    model.layers.{i}.post_attention_layernorm.weight
                                           -> encoder.layers.{i}.pre_mlp_layernorm.weight
    model.norm.weight                      -> encoder.final_layernorm.weight
    lm_head.weight                         -> output_layer.weight
"""

import argparse
import json
import os

import torch


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert a HuggingFace AR model to Megatron DiffusionLanguageModel format.'
    )
    parser.add_argument(
        '--hf-model-path', type=str, required=True,
        help='Path to the HuggingFace model directory (must contain config.json and weights).'
    )
    parser.add_argument(
        '--output-path', type=str, required=True,
        help='Directory to save the converted Megatron checkpoint.'
    )
    parser.add_argument(
        '--mask-token-id', type=int, default=None,
        help=(
            'Token ID for the [MASK] token. If provided, the embedding table is extended '
            'by one row at this index (randomly initialized). If the token already exists '
            'in the vocab, no extension is performed.'
        )
    )
    parser.add_argument(
        '--dtype', type=str, default='bfloat16', choices=['float32', 'float16', 'bfloat16'],
        help='Data type for saved weights.'
    )
    parser.add_argument(
        '--add-mask-at-end', action='store_true', default=False,
        help=(
            'Append the [MASK] token embedding as the last row of the embedding table '
            'instead of inserting at --mask-token-id. Useful when mask_token_id == vocab_size.'
        )
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DTYPE_MAP = {
    'float32': torch.float32,
    'float16': torch.float16,
    'bfloat16': torch.bfloat16,
}


def load_hf_config(hf_model_path: str) -> dict:
    config_path = os.path.join(hf_model_path, 'config.json')
    with open(config_path) as f:
        return json.load(f)


def load_hf_state_dict(hf_model_path: str, dtype: torch.dtype) -> dict:
    """Load HF model weights, supporting both single-file and sharded safetensors."""
    try:
        from safetensors.torch import load_file
        have_safetensors = True
    except ImportError:
        have_safetensors = False

    # Try safetensors sharded index first
    index_path = os.path.join(hf_model_path, 'model.safetensors.index.json')
    if have_safetensors and os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
        shard_files = sorted(set(index['weight_map'].values()))
        state_dict = {}
        for shard_file in shard_files:
            shard_path = os.path.join(hf_model_path, shard_file)
            print(f'  Loading shard: {shard_file}')
            state_dict.update(load_file(shard_path, device='cpu'))
        return {k: v.to(dtype) for k, v in state_dict.items()}

    # Try single safetensors file
    single_st = os.path.join(hf_model_path, 'model.safetensors')
    if have_safetensors and os.path.exists(single_st):
        print('  Loading model.safetensors')
        state_dict = load_file(single_st, device='cpu')
        return {k: v.to(dtype) for k, v in state_dict.items()}

    # Fall back to pytorch_model.bin
    bin_index_path = os.path.join(hf_model_path, 'pytorch_model.bin.index.json')
    if os.path.exists(bin_index_path):
        with open(bin_index_path) as f:
            index = json.load(f)
        shard_files = sorted(set(index['weight_map'].values()))
        state_dict = {}
        for shard_file in shard_files:
            shard_path = os.path.join(hf_model_path, shard_file)
            print(f'  Loading shard: {shard_file}')
            state_dict.update(torch.load(shard_path, map_location='cpu'))
        return {k: v.to(dtype) for k, v in state_dict.items()}

    single_bin = os.path.join(hf_model_path, 'pytorch_model.bin')
    if os.path.exists(single_bin):
        print('  Loading pytorch_model.bin')
        state_dict = torch.load(single_bin, map_location='cpu')
        return {k: v.to(dtype) for k, v in state_dict.items()}

    raise FileNotFoundError(
        f'No HF model weights found in {hf_model_path}. '
        'Expected safetensors or pytorch_model.bin.'
    )


# ---------------------------------------------------------------------------
# QKV interleaving for GQA
# ---------------------------------------------------------------------------

def build_qkv_weight(
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Interleave Q, K, V projections into Megatron's [Q,K,V] layout.

    Megatron stores QKV as groups: for each KV group, all Q heads that share
    the KV head come first, then the K head, then the V head.

    Layout: [q_group_0, k_0, v_0, q_group_1, k_1, v_1, ..., q_group_G, k_G, v_G]
    where q_group_i has (num_heads // num_kv_heads) * head_dim rows.

    Args:
        q_weight: (num_heads * head_dim, hidden_size)
        k_weight: (num_kv_heads * head_dim, hidden_size)
        v_weight: (num_kv_heads * head_dim, hidden_size)
        num_heads: total query heads
        num_kv_heads: number of KV heads (GQA groups)
        head_dim: dimension per head

    Returns:
        Interleaved QKV weight of shape ((num_heads + 2*num_kv_heads) * head_dim, hidden_size)
    """
    q_per_kv = num_heads // num_kv_heads  # queries per KV group

    # Reshape: (num_kv_heads, q_per_kv, head_dim, hidden)
    q_reshaped = q_weight.view(num_kv_heads, q_per_kv, head_dim, -1)
    # Reshape: (num_kv_heads, 1, head_dim, hidden)
    k_reshaped = k_weight.view(num_kv_heads, 1, head_dim, -1)
    v_reshaped = v_weight.view(num_kv_heads, 1, head_dim, -1)

    # Concatenate along the Q/K/V axis: (num_kv_heads, q_per_kv+2, head_dim, hidden)
    qkv = torch.cat([q_reshaped, k_reshaped, v_reshaped], dim=1)

    # Flatten: ((num_kv_heads * (q_per_kv + 2)) * head_dim, hidden)
    hidden_size = q_weight.shape[1]
    return qkv.reshape(-1, hidden_size)


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------

def _detect_model_type(cfg: dict) -> str:
    """Detect model architecture from HF config."""
    model_type = cfg.get('model_type', '')
    if model_type in ('qwen3', 'qwen2', 'llama', 'sdar'):
        return 'qwen_llama'  # All use model.layers.{i}.self_attn pattern
    elif model_type == 'llada':
        return 'llada'  # Uses model.transformer.blocks.{i} pattern
    # Fallback: check for key naming patterns
    return 'qwen_llama'


def _convert_llada(hf_sd, cfg, megatron_sd, num_layers, num_heads, num_kv_heads, head_dim, hidden_size):
    """Convert LLaDA-specific weight names to Megatron format.

    LLaDA uses:
        model.transformer.wte.weight -> embedding
        model.transformer.blocks.{i}.q_proj.weight -> Q
        model.transformer.blocks.{i}.k_proj.weight -> K
        model.transformer.blocks.{i}.v_proj.weight -> V
        model.transformer.blocks.{i}.attn_out.weight -> output projection
        model.transformer.blocks.{i}.ff_proj.weight -> gate proj (SwiGLU)
        model.transformer.blocks.{i}.up_proj.weight -> up proj (SwiGLU)
        model.transformer.blocks.{i}.ff_out.weight -> down proj
        model.transformer.blocks.{i}.attn_norm.weight -> input layernorm
        model.transformer.blocks.{i}.ff_norm.weight -> pre-MLP layernorm
        model.transformer.ln_f.weight -> final layernorm
        model.transformer.ff_out.weight -> output layer (lm_head)
    """
    for i in range(num_layers):
        prefix_hf = f'model.transformer.blocks.{i}'
        prefix_mg = f'encoder.layers.{i}'

        # QKV
        q_w = hf_sd[f'{prefix_hf}.q_proj.weight']
        k_w = hf_sd[f'{prefix_hf}.k_proj.weight']
        v_w = hf_sd[f'{prefix_hf}.v_proj.weight']

        if num_kv_heads != num_heads:
            qkv_w = build_qkv_weight(q_w, k_w, v_w, num_heads, num_kv_heads, head_dim)
        else:
            qkv_w = torch.cat([q_w, k_w, v_w], dim=0)
        megatron_sd[f'{prefix_mg}.self_attention.linear_qkv.weight'] = qkv_w

        # Output projection
        megatron_sd[f'{prefix_mg}.self_attention.linear_proj.weight'] = (
            hf_sd[f'{prefix_hf}.attn_out.weight']
        )

        # MLP: ff_proj (gate) + up_proj concatenated, ff_out (down)
        gate_w = hf_sd[f'{prefix_hf}.ff_proj.weight']
        up_w = hf_sd[f'{prefix_hf}.up_proj.weight']
        megatron_sd[f'{prefix_mg}.mlp.linear_fc1.weight'] = torch.cat([gate_w, up_w], dim=0)
        megatron_sd[f'{prefix_mg}.mlp.linear_fc2.weight'] = hf_sd[f'{prefix_hf}.ff_out.weight']

        # Layer norms
        megatron_sd[f'{prefix_mg}.input_layernorm.weight'] = hf_sd[f'{prefix_hf}.attn_norm.weight']
        megatron_sd[f'{prefix_mg}.pre_mlp_layernorm.weight'] = hf_sd[f'{prefix_hf}.ff_norm.weight']

        if (i + 1) % 8 == 0 or i == num_layers - 1:
            print(f'  Converted layer {i + 1}/{num_layers}')

    # Final norm and output layer
    megatron_sd['encoder.final_layernorm.weight'] = hf_sd['model.transformer.ln_f.weight']
    if 'model.transformer.ff_out.weight' in hf_sd:
        megatron_sd['output_layer.weight'] = hf_sd['model.transformer.ff_out.weight']
    else:
        print('  LLaDA output weight not found; assuming tied embeddings.')


def convert(args):
    dtype = _DTYPE_MAP[args.dtype]

    print(f'Loading HF config from {args.hf_model_path}')
    cfg = load_hf_config(args.hf_model_path)

    # LLaDA uses different config keys
    num_layers = cfg.get('num_hidden_layers', cfg.get('n_layers'))
    hidden_size = cfg.get('hidden_size', cfg.get('d_model'))
    num_heads = cfg.get('num_attention_heads', cfg.get('n_heads'))
    num_kv_heads = cfg.get('num_key_value_heads', cfg.get('n_kv_heads', num_heads))
    head_dim = cfg.get('head_dim', hidden_size // num_heads)
    vocab_size = cfg.get('vocab_size', cfg.get('embedding_size'))

    print(
        f'Model config: layers={num_layers}, hidden={hidden_size}, '
        f'num_heads={num_heads}, num_kv_heads={num_kv_heads}, '
        f'head_dim={head_dim}, vocab_size={vocab_size}'
    )

    print(f'Loading HF weights from {args.hf_model_path}')
    hf_sd = load_hf_state_dict(args.hf_model_path, dtype)
    print(f'  Loaded {len(hf_sd)} tensors.')

    megatron_sd = {}
    model_type = _detect_model_type(cfg)
    print(f'  Detected model type: {model_type}')

    # ----- Embedding -----
    if model_type == 'llada':
        embed_weight = hf_sd['model.transformer.wte.weight']
    else:
        embed_weight = hf_sd['model.embed_tokens.weight']

    if args.mask_token_id is not None:
        if args.mask_token_id == vocab_size or args.add_mask_at_end:
            # Append new row at the end for [MASK]
            mask_embed = torch.empty(1, hidden_size, dtype=dtype)
            torch.nn.init.normal_(mask_embed, mean=0.0, std=0.02)
            embed_weight = torch.cat([embed_weight, mask_embed], dim=0)
            new_vocab_size = vocab_size + 1
            print(
                f'  Extended embedding: {vocab_size} -> {new_vocab_size} '
                f'(mask_token_id={new_vocab_size - 1})'
            )
        elif args.mask_token_id < vocab_size:
            # Re-initialize an existing slot (overwrite with random)
            mask_embed = torch.empty(1, hidden_size, dtype=dtype)
            torch.nn.init.normal_(mask_embed, mean=0.0, std=0.02)
            embed_weight = embed_weight.clone()
            embed_weight[args.mask_token_id] = mask_embed[0]
            new_vocab_size = vocab_size
            print(
                f'  Re-initialized mask embedding at index {args.mask_token_id} '
                f'(vocab size unchanged: {vocab_size})'
            )
        else:
            raise ValueError(
                f'--mask-token-id {args.mask_token_id} is greater than vocab_size {vocab_size}. '
                'Use --add-mask-at-end to append instead.'
            )
    else:
        new_vocab_size = vocab_size

    megatron_sd['embedding.word_embeddings.weight'] = embed_weight

    # ----- Transformer layers + final norm + output layer -----
    if model_type == 'llada':
        _convert_llada(hf_sd, cfg, megatron_sd, num_layers, num_heads, num_kv_heads, head_dim, hidden_size)
        # Extend LLaDA output_layer if vocab was extended
        if args.mask_token_id is not None and 'output_layer.weight' in megatron_sd:
            lm_head_w = megatron_sd['output_layer.weight']
            if lm_head_w.shape[0] == vocab_size and new_vocab_size > vocab_size:
                mask_out = torch.empty(1, hidden_size, dtype=dtype)
                torch.nn.init.normal_(mask_out, mean=0.0, std=0.02)
                megatron_sd['output_layer.weight'] = torch.cat([lm_head_w, mask_out], dim=0)
    else:
        # Qwen3/Qwen2/LLaMA/SDAR: model.layers.{i}.self_attn pattern
        for i in range(num_layers):
            prefix_hf = f'model.layers.{i}'
            prefix_mg = f'encoder.layers.{i}'

            # QKV projection (GQA-aware)
            q_w = hf_sd[f'{prefix_hf}.self_attn.q_proj.weight']
            k_w = hf_sd[f'{prefix_hf}.self_attn.k_proj.weight']
            v_w = hf_sd[f'{prefix_hf}.self_attn.v_proj.weight']

            # Handle optional q/k layernorm (Qwen3/SDAR style)
            q_norm_key = f'{prefix_hf}.self_attn.q_norm.weight'
            k_norm_key = f'{prefix_hf}.self_attn.k_norm.weight'

            if num_kv_heads != num_heads:
                qkv_w = build_qkv_weight(q_w, k_w, v_w, num_heads, num_kv_heads, head_dim)
            else:
                qkv_w = torch.cat([q_w, k_w, v_w], dim=0)

            megatron_sd[f'{prefix_mg}.self_attention.linear_qkv.weight'] = qkv_w

            # Q/K norms (Qwen3/SDAR has per-head RMS norms before RoPE)
            if q_norm_key in hf_sd:
                megatron_sd[f'{prefix_mg}.self_attention.q_layernorm.weight'] = hf_sd[q_norm_key]
            if k_norm_key in hf_sd:
                megatron_sd[f'{prefix_mg}.self_attention.k_layernorm.weight'] = hf_sd[k_norm_key]

            # Output projection
            megatron_sd[f'{prefix_mg}.self_attention.linear_proj.weight'] = (
                hf_sd[f'{prefix_hf}.self_attn.o_proj.weight']
            )

            # MLP: gate + up concatenated for SwiGLU
            gate_w = hf_sd[f'{prefix_hf}.mlp.gate_proj.weight']
            up_w = hf_sd[f'{prefix_hf}.mlp.up_proj.weight']
            megatron_sd[f'{prefix_mg}.mlp.linear_fc1.weight'] = torch.cat([gate_w, up_w], dim=0)
            megatron_sd[f'{prefix_mg}.mlp.linear_fc2.weight'] = hf_sd[f'{prefix_hf}.mlp.down_proj.weight']

            # Layer norms
            megatron_sd[f'{prefix_mg}.input_layernorm.weight'] = (
                hf_sd[f'{prefix_hf}.input_layernorm.weight']
            )
            megatron_sd[f'{prefix_mg}.pre_mlp_layernorm.weight'] = (
                hf_sd[f'{prefix_hf}.post_attention_layernorm.weight']
            )

            if (i + 1) % 8 == 0 or i == num_layers - 1:
                print(f'  Converted layer {i + 1}/{num_layers}')

        # Final norm and output layer
        megatron_sd['encoder.final_layernorm.weight'] = hf_sd['model.norm.weight']

        if 'lm_head.weight' in hf_sd:
            lm_head_w = hf_sd['lm_head.weight']
            if args.mask_token_id is not None and lm_head_w.shape[0] == vocab_size and new_vocab_size > vocab_size:
                mask_out = torch.empty(1, hidden_size, dtype=dtype)
                torch.nn.init.normal_(mask_out, mean=0.0, std=0.02)
                lm_head_w = torch.cat([lm_head_w, mask_out], dim=0)
            megatron_sd['output_layer.weight'] = lm_head_w
        else:
            print('  lm_head.weight not found; assuming tied embeddings.')

    # ----- Save checkpoint -----
    os.makedirs(args.output_path, exist_ok=True)
    release_dir = os.path.join(args.output_path, 'release')
    mp_rank_dir = os.path.join(release_dir, 'mp_rank_00')
    os.makedirs(mp_rank_dir, exist_ok=True)

    checkpoint = {
        'model': megatron_sd,
        'iteration': 'release',
        'checkpoint_version': 3.0,
    }

    ckpt_path = os.path.join(mp_rank_dir, 'model_optim_rng.pt')
    print(f'\nSaving Megatron checkpoint to {ckpt_path}')
    torch.save(checkpoint, ckpt_path)

    # Write tracker file (required by Megatron's load_checkpoint)
    tracker_path = os.path.join(args.output_path, 'latest_checkpointed_iteration.txt')
    with open(tracker_path, 'w') as f:
        f.write('release')
    print(f'Wrote tracker: {tracker_path}')

    # Save a summary for reference
    summary = {
        'source_model_path': args.hf_model_path,
        'source_model_type': cfg.get('model_type', 'unknown'),
        'num_layers': num_layers,
        'hidden_size': hidden_size,
        'num_attention_heads': num_heads,
        'num_key_value_heads': num_kv_heads,
        'head_dim': head_dim,
        'original_vocab_size': vocab_size,
        'megatron_vocab_size': new_vocab_size,
        'mask_token_id': args.mask_token_id,
        'dtype': args.dtype,
        'megatron_keys': sorted(megatron_sd.keys()),
    }
    summary_path = os.path.join(args.output_path, 'a2d_conversion_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'Wrote summary: {summary_path}')

    print(f'\nConversion complete.')
    print(f'  Megatron vocab size : {new_vocab_size}')
    print(f'  Megatron keys       : {len(megatron_sd)}')
    print(
        f'\nTo use this checkpoint, set:\n'
        f'  --load {args.output_path}\n'
        f'  --vocab-size {new_vocab_size}\n'
        f'  --diffusion-mask-token-id {args.mask_token_id if args.mask_token_id is not None else "<set this>"}\n'
    )


if __name__ == '__main__':
    args = parse_args()
    convert(args)
