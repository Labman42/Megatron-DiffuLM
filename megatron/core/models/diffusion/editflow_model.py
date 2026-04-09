# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
EditFlow Language Model for Megatron-LM.

Extends DiffusionLanguageModel with three additional output heads:
  - sub_logits:   Linear(hidden_size, vocab_size)  — token dist for substitutions
  - ins_logits:   Linear(hidden_size, vocab_size)  — token dist for insertions
  - rate_heads:   Linear(hidden_size, 3) + Softplus — (sub_rate, del_rate, ins_rate)

When labels=None the model returns a dict of all five outputs.
When labels is provided (not used in EditFlow training loop — loss is computed
externally in the forward step), this mirrors DiffusionLanguageModel behaviour.

References:
    - dllm/dllm/pipelines/editflow/models/qwen3/modeling_qwen3.py
    - dllm/dllm/pipelines/editflow/trainer.py
"""

from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from megatron.core import tensor_parallel
from megatron.core.config_logger import has_config_logger_enabled, log_config_to_disk
from megatron.core.models.diffusion.diffusion_model import DiffusionLanguageModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig


class EditFlowLanguageModel(DiffusionLanguageModel):
    """Bidirectional transformer for EditFlow training.

    Inherits all distributed-training infrastructure from DiffusionLanguageModel
    and adds three extra output heads on the last pipeline stage.

    Extra heads (only built when post_process=True):
        sub_logits  : ColumnParallelLinear(hidden_size → vocab_size, bias=False)
        ins_logits  : ColumnParallelLinear(hidden_size → vocab_size, bias=False)
        rate_heads  : nn.Sequential(Linear(hidden_size → 3), nn.Softplus())

    Forward returns:
        When labels is None:
            dict with keys:
                sub_logits    [b, s, v]
                ins_logits    [b, s, v]
                sub_rate_hat  [b, s]
                del_rate_hat  [b, s]
                ins_rate_hat  [b, s]
        When labels is provided:
            Per-token CE loss tensor (same as DiffusionLanguageModel).

    Args:
        config: TransformerConfig.
        transformer_layer_spec: Layer spec (use diffusion_layer_specs).
        vocab_size: Vocabulary size.
        max_sequence_length: Max sequence length.
        pre_process: Include embedding layer (first PP stage).
        post_process: Include output heads (last PP stage).
        parallel_output: Keep logits split across TP ranks.
        share_embeddings_and_output_weights: Tie input/output embeddings.
        position_embedding_type: 'rope' | 'learned_absolute' | 'none'.
        rotary_percent: Fraction of dims for RoPE.
        rotary_base: Base period for RoPE.
        seq_len_interpolation_factor: RoPE interpolation factor.
        pg_collection: Process group collection.
        vp_stage: Virtual pipeline stage index.
    """

    def __init__(
        self,
        config: TransformerConfig,
        transformer_layer_spec: ModuleSpec,
        vocab_size: int,
        max_sequence_length: int,
        pre_process: bool = True,
        post_process: bool = True,
        fp16_lm_cross_entropy: bool = False,
        parallel_output: bool = True,
        share_embeddings_and_output_weights: bool = False,
        position_embedding_type: Literal['learned_absolute', 'rope', 'none'] = 'rope',
        rotary_percent: float = 1.0,
        rotary_base: int = 10000,
        seq_len_interpolation_factor: Optional[float] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        vp_stage: Optional[int] = None,
    ) -> None:
        super().__init__(
            config=config,
            transformer_layer_spec=transformer_layer_spec,
            vocab_size=vocab_size,
            max_sequence_length=max_sequence_length,
            pre_process=pre_process,
            post_process=post_process,
            fp16_lm_cross_entropy=fp16_lm_cross_entropy,
            parallel_output=parallel_output,
            share_embeddings_and_output_weights=share_embeddings_and_output_weights,
            position_embedding_type=position_embedding_type,
            rotary_percent=rotary_percent,
            rotary_base=rotary_base,
            seq_len_interpolation_factor=seq_len_interpolation_factor,
            pg_collection=pg_collection,
            vp_stage=vp_stage,
        )

        # Extra heads: only on the last pipeline stage.
        if self.post_process:
            # sub_logits: mirrors output_layer but trained independently.
            self.sub_logits = tensor_parallel.ColumnParallelLinear(
                config.hidden_size,
                vocab_size,
                config=config,
                init_method=config.init_method,
                bias=False,
                skip_bias_add=False,
                gather_output=not self.parallel_output,
                tp_group=self.pg_collection.tp,
            )
            # ins_logits: same shape, also independent.
            self.ins_logits = tensor_parallel.ColumnParallelLinear(
                config.hidden_size,
                vocab_size,
                config=config,
                init_method=config.init_method,
                bias=False,
                skip_bias_add=False,
                gather_output=not self.parallel_output,
                tp_group=self.pg_collection.tp,
            )
            # rate_heads: 3 scalar rates per position, forced to be non-negative
            # via Softplus. Uses regular nn.Linear (no TP split — 3 outputs is tiny).
            self.rate_heads = nn.Sequential(
                nn.Linear(config.hidden_size, 3, bias=True),
                nn.Softplus(),
            )

    def forward(
        self,
        input_ids: Tensor,
        position_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        loss_mask: Optional[Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        """Forward pass of EditFlowLanguageModel.

        Args:
            input_ids:   Noised (z_t) token IDs. Shape [b, s].
            position_ids: Position IDs. Shape [b, s].
            attention_mask: Attention mask (None = full bidirectional).
            labels:       When provided, returns per-token CE loss (used by parent
                          class path). EditFlow training does NOT pass labels here;
                          loss is computed externally in pretrain_editflow.py.
            loss_mask:    Passed through to parent for CE loss path.
            packed_seq_params: Packed sequence parameters.

        Returns:
            If labels is None (EditFlow training path):
                dict with keys:
                    'sub_logits'   [b, s, v]
                    'ins_logits'   [b, s, v]
                    'sub_rate_hat' [b, s]
                    'del_rate_hat' [b, s]
                    'ins_rate_hat' [b, s]
            If labels is not None (CE loss path, mirrors DiffusionLanguageModel):
                Per-token CE loss tensor.
        """
        # === Embedding (first PP stage) ===
        if self.pre_process:
            decoder_input = self.embedding(
                input_ids=input_ids, position_ids=position_ids
            )
        else:
            decoder_input = None

        # === RoPE ===
        rotary_pos_emb = None
        if self.position_embedding_type == 'rope':
            rotary_seq_len = self.rotary_pos_emb.get_rotary_seq_len(
                None, self.encoder, decoder_input, self.config, packed_seq_params
            )
            rotary_pos_emb = self.rotary_pos_emb(rotary_seq_len)

        # === Transformer (bidirectional) ===
        hidden_states = self.encoder(
            hidden_states=decoder_input,
            attention_mask=attention_mask,
            rotary_pos_emb=rotary_pos_emb,
            packed_seq_params=packed_seq_params,
        )

        if not self.post_process:
            return hidden_states

        # === Output heads (last PP stage) ===

        # Shared weight for tied embeddings (output_layer).
        output_weight = None
        if self.share_embeddings_and_output_weights:
            output_weight = self.shared_embedding_or_output_weight()

        # Primary logits (output_layer — same as DiffusionLanguageModel).
        # hidden_states is [s, b, h] in Megatron layout; output_layer expects that.
        primary_logits, _ = self.output_layer(hidden_states, weight=output_weight)

        if labels is not None:
            # CE loss path: delegate to parent's compute_language_model_loss.
            return self.compute_language_model_loss(labels, primary_logits)

        # --- EditFlow inference/training path ---
        # hidden_states: [s, b, h] -> transpose to [b, s, h] for the extra heads.
        h = hidden_states.transpose(0, 1).contiguous()  # [b, s, h]

        sub_log, _ = self.sub_logits(hidden_states)       # [s, b, v]
        ins_log, _ = self.ins_logits(hidden_states)       # [s, b, v]

        # Transpose to [b, s, v].
        sub_log = sub_log.transpose(0, 1).contiguous()
        ins_log = ins_log.transpose(0, 1).contiguous()

        # Rate heads expect [b, s, h]; output [b, s, 3] -> split.
        rates = self.rate_heads(h)                        # [b, s, 3]
        sub_rate_hat, del_rate_hat, ins_rate_hat = rates.unbind(-1)  # [b, s] each

        return dict(
            sub_logits=sub_log,       # [b, s, v]
            ins_logits=ins_log,       # [b, s, v]
            sub_rate_hat=sub_rate_hat,  # [b, s]
            del_rate_hat=del_rate_hat,  # [b, s]
            ins_rate_hat=ins_rate_hat,  # [b, s]
        )
