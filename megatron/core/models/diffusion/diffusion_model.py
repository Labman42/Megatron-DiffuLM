# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
Diffusion Language Model for Megatron-LM.

Implements masked diffusion language modeling (MDLM) with industrial-grade
distributed training support (TP, PP, DP, CP).

The model architecture is a bidirectional transformer (like BERT) that predicts
clean tokens from stochastically masked inputs. The diffusion-specific logic
(timestep sampling, masking, loss weighting) is handled in the training script
(pretrain_diffusion.py), not in the model itself.

References:
    - Simple and Effective Masked Diffusion Language Models (https://arxiv.org/abs/2406.07524)
    - Large Language Diffusion Models (https://arxiv.org/abs/2502.09992)
"""

from collections import OrderedDict
from typing import Literal, Optional

import torch
from torch import Tensor

from megatron.core import parallel_state, tensor_parallel
from megatron.core.config_logger import has_config_logger_enabled, log_config_to_disk
from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.enums import ModelType
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig


class DiffusionLanguageModel(LanguageModule):
    """Bidirectional transformer for masked diffusion language modeling.

    This model receives already-masked input tokens (noised_input_ids) and produces
    logits predicting the original clean tokens. The diffusion process (timestep
    sampling, stochastic masking, loss weighting) is handled externally in the
    training script's forward_step/loss_func.

    Args:
        config (TransformerConfig): Transformer configuration.
        transformer_layer_spec (ModuleSpec): Layer specification (use diffusion_layer_specs).
        vocab_size (int): Vocabulary size.
        max_sequence_length (int): Maximum sequence length for positional embeddings.
        pre_process (bool): Include embedding layer (for pipeline parallelism).
        post_process (bool): Include output layer (for pipeline parallelism).
        parallel_output (bool): Keep outputs split across TP ranks.
        share_embeddings_and_output_weights (bool): Tie input/output embeddings.
        position_embedding_type (str): Position embedding type ('learned_absolute' or 'rope').
        rotary_percent (float): Fraction of dims for RoPE.
        rotary_base (int): Base period for RoPE.
        pg_collection (ProcessGroupCollection): Process groups for distributed training.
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
        super().__init__(config=config, pg_collection=pg_collection)

        if has_config_logger_enabled(config):
            log_config_to_disk(config, locals(), prefix=type(self).__name__)

        self.transformer_layer_spec = transformer_layer_spec
        self.vocab_size = vocab_size
        self.max_sequence_length = max_sequence_length
        self.pre_process = pre_process
        self.post_process = post_process
        self.fp16_lm_cross_entropy = fp16_lm_cross_entropy
        self.parallel_output = parallel_output
        self.share_embeddings_and_output_weights = share_embeddings_and_output_weights
        self.position_embedding_type = position_embedding_type
        self.vp_stage = vp_stage

        self.model_type = ModelType.encoder_or_decoder

        # Embedding layer (first PP stage).
        if self.pre_process:
            self.embedding = LanguageModelEmbedding(
                config=self.config,
                vocab_size=self.vocab_size,
                max_sequence_length=self.max_sequence_length,
                position_embedding_type=position_embedding_type,
                tp_group=self.pg_collection.tp,
            )

        # RoPE (if used).
        if self.position_embedding_type == 'rope':
            self.rotary_pos_emb = RotaryEmbedding(
                kv_channels=self.config.kv_channels,
                rotary_percent=rotary_percent,
                rotary_interleaved=self.config.rotary_interleaved,
                seq_len_interpolation_factor=seq_len_interpolation_factor,
                rotary_base=rotary_base,
                use_cpu_initialization=self.config.use_cpu_initialization,
                cp_group=self.pg_collection.cp,
            )

        # Transformer (bidirectional, all PP stages).
        self.encoder = TransformerBlock(
            config=self.config,
            spec=transformer_layer_spec,
            pre_process=self.pre_process,
            post_process=self.post_process,
            pg_collection=self.pg_collection,
            vp_stage=vp_stage,
        )

        # Output projection (last PP stage).
        if self.post_process:
            self.output_layer = tensor_parallel.ColumnParallelLinear(
                config.hidden_size,
                self.vocab_size,
                config=config,
                init_method=config.init_method,
                bias=False,
                skip_bias_add=False,
                gather_output=not self.parallel_output,
                skip_weight_param_allocation=(
                    self.pre_process and self.share_embeddings_and_output_weights
                ),
                tp_group=self.pg_collection.tp,
            )

        if self.pre_process or self.post_process:
            self.setup_embeddings_and_output_layer()

    def set_input_tensor(self, input_tensor: Tensor) -> None:
        """Sets input tensor to the model (for pipeline parallelism)."""
        if not isinstance(input_tensor, list):
            input_tensor = [input_tensor]
        assert len(input_tensor) == 1, 'input_tensor should only be length 1 for diffusion model'
        self.encoder.set_input_tensor(input_tensor[0])

    def forward(
        self,
        input_ids: Tensor,
        position_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        loss_mask: Optional[Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ) -> Tensor:
        """Forward pass of the Diffusion Language Model.

        Args:
            input_ids: Already-masked token IDs (noised_input_ids). Shape [b, s].
            position_ids: Position IDs. Shape [b, s].
            attention_mask: Attention mask (None for no masking / full bidirectional).
            labels: Original clean token IDs for loss computation. Shape [b, s].
            loss_mask: Diffusion loss mask (weighted_mask). Shape [b, s].
            packed_seq_params: Parameters for packed sequences.

        Returns:
            Per-token CE loss if labels provided, else logits [b, s, v].
        """
        # Embedding (first PP stage).
        if self.pre_process:
            decoder_input = self.embedding(input_ids=input_ids, position_ids=position_ids)
        else:
            decoder_input = None

        # RoPE.
        rotary_pos_emb = None
        if self.position_embedding_type == 'rope':
            rotary_seq_len = self.rotary_pos_emb.get_rotary_seq_len(
                None, self.encoder, decoder_input, self.config, packed_seq_params
            )
            rotary_pos_emb = self.rotary_pos_emb(rotary_seq_len)

        # Transformer (bidirectional).
        hidden_states = self.encoder(
            hidden_states=decoder_input,
            attention_mask=attention_mask,
            rotary_pos_emb=rotary_pos_emb,
            packed_seq_params=packed_seq_params,
        )

        if not self.post_process:
            return hidden_states

        # Output logits.
        output_weight = None
        if self.share_embeddings_and_output_weights:
            output_weight = self.shared_embedding_or_output_weight()

        logits, _ = self.output_layer(hidden_states, weight=output_weight)

        if labels is None:
            # [s, b, h] => [b, s, h]
            return logits.transpose(0, 1).contiguous()

        # Compute per-token cross-entropy loss.
        loss = self.compute_language_model_loss(labels, logits)

        return loss

    def shared_embedding_or_output_weight(self) -> Tensor:
        """Gets shared embedding weight for tied embeddings."""
        if self.pre_process:
            return self.embedding.word_embeddings.weight
        elif self.post_process:
            return self.output_layer.weight
        return None
