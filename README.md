<div align="center">

Megatron-LM and Megatron Core
=============================

<h4>GPU-optimized library for training transformer models at scale</h4>

[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen.svg?style=flat)](https://docs.nvidia.com/Megatron-Core/developer-guide/latest/index.html)
[![version](https://img.shields.io/badge/release-0.12.0-green)](./CHANGELOG.md)
[![license](https://img.shields.io/badge/license-Apache-blue)](./LICENSE)

<div align="left">

## About

This repository contains two components: **Megatron-LM** and **Megatron Core**.

**Megatron-LM** is a reference example that includes Megatron Core plus pre-configured training scripts. Best for research teams, learning distributed training, and quick experimentation.

**Megatron Core** is a composable library with GPU-optimized building blocks for custom training frameworks. It provides transformer building blocks, advanced parallelism strategies (TP, PP, DP, EP, CP), mixed precision support (FP16, BF16, FP8, FP4), and model architectures. Best for framework developers and ML engineers building custom training pipelines.

**[Megatron Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)** provides bidirectional Hugging Face ↔ Megatron checkpoint conversion with production-ready recipes.


## Quick Start

Install Megatron Core with pip:

1. Install Megatron Core with required dependencies:

    ```bash
    pip install --no-build-isolation megatron-core[mlm,dev]
    ```

2. Clone repository for examples:

    ```bash
    git clone https://github.com/NVIDIA/Megatron-LM.git
    cd Megatron-LM
    pip install --no-build-isolation .[mlm,dev]
    ```


# Diffusion Language Model Training

This fork extends Megatron-LM with industrial-grade distributed training for
**Diffusion Language Models (dLLMs)**, precision-aligned with the
[dllm](https://github.com/ML-GSAI/dllm) reference (< 1e-5 relative error) and
compatible with the full TP / PP / DP / CP parallelism stack.

| Paradigm | Entry point | Description | Reference |
|----------|-------------|-------------|-----------|
| **MDLM** | `pretrain_diffusion.py` | Masked diffusion (LLaDA, Dream, Qwen3-A2D) | [arXiv:2406.07524](https://arxiv.org/abs/2406.07524) |
| **BD3LM** | `pretrain_bd3lm.py` | Block diffusion (SDAR) with dense or `flex_attention` backend | [arXiv:2503.09573](https://arxiv.org/abs/2503.09573) |
| **EditFlow** | `pretrain_editflow.py` | Edit-based diffusion (insertion / deletion / substitution) | dllm |
| **A2D** | `tools/convert_a2d_to_megatron.py` | HF AR checkpoint → Megatron diffusion checkpoint | dllm |

See **[docs/diffusion_training.md](./docs/diffusion_training.md)** for the full
guide (architecture, configuration reference, SFT mode, multi-GPU launching).

## Quick Examples

**Convert a HF AR checkpoint to Megatron diffusion format** (Qwen3, Qwen2,
LLaMA, SDAR, LLaDA supported):

```bash
python tools/convert_a2d_to_megatron.py \
    --hf-model-path /path/to/Qwen3-1.7B-Base \
    --output-path /path/to/megatron_ckpt \
    --mask-token-id 151936 --add-mask-at-end
```

**MDLM pretrain / SFT** (`pretrain_diffusion.py`):

```bash
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc-per-node=8 pretrain_diffusion.py \
    --load /path/to/megatron_ckpt --no-load-optim --no-load-rng \
    --diffusion-mask-token-id 151936 \
    --diffusion-alpha-scheduler LinearAlphaScheduler \
    --tensor-model-parallel-size 2 --pipeline-model-parallel-size 2 \
    --bf16 --transformer-impl local \
    --data-path /path/to/megatron-data --tokenizer-type NullTokenizer \
    --vocab-size 151936 --padded-vocab-size 151937 \
    --num-layers 28 --hidden-size 2048 --num-attention-heads 16 \
    --num-query-groups 8 --group-query-attention --qk-layernorm \
    --ffn-hidden-size 6144 --swiglu --normalization RMSNorm --disable-bias-linear \
    --position-embedding-type rope --rotary-base 1000000 \
    --seq-length 2048 --max-position-embeddings 32768 \
    --micro-batch-size 2 --global-batch-size 16 \
    --train-iters 1000 --lr 1e-4 --min-lr 1e-6 \
    --lr-decay-style cosine --lr-warmup-iters 50 \
    --split 100,0,0 --log-interval 10 --save /path/to/out
# Add --sft for SFT mode (loss masked on prompt tokens).
```

**BD3LM block diffusion** (`pretrain_bd3lm.py`) — supports two attention
backends via `--diffusion-attn-backend {dense,flex}` (flex uses
`torch.nn.attention.flex_attention`, PyTorch 2.5+, block-sparse). With
`--sft`, BD3LM uses a compact 3-segment layout
`[prompt | resp_xt | resp_x0]` that reduces the sequence length by up to
~37% versus the standard `[x_t | x_0]` layout.

```bash
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc-per-node=8 pretrain_bd3lm.py \
    --load /path/to/megatron_ckpt --no-load-optim --no-load-rng \
    --diffusion-mask-token-id 151667 \
    --diffusion-attn-backend flex \
    --diffusion-block-size 32 \
    --sft \
    --tensor-model-parallel-size 2 --pipeline-model-parallel-size 1 \
    --bf16 --transformer-impl local \
    --data-path /path/to/megatron-data --tokenizer-type NullTokenizer \
    --seq-length 2048 --max-position-embeddings 32768 \
    --micro-batch-size 1 --global-batch-size 8 \
    --train-iters 1000 --lr 5e-5 --min-lr 1e-6 \
    --lr-decay-style cosine --lr-warmup-iters 50 \
    --split 100,0,0 --log-interval 10 --save /path/to/out
```

**EditFlow training** (`pretrain_editflow.py`) — three-way diffusion with
substitution, insertion, and deletion edits:

```bash
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc-per-node=8 pretrain_editflow.py \
    --editflow-kappa-scheduler linear \
    --editflow-mask-token-id 128255 \
    --editflow-x0-length 128 \
    --editflow-max-w 20.0 \
    --bf16 --transformer-impl local \
    --data-path /path/to/megatron-data --tokenizer-type NullTokenizer \
    --seq-length 2048 --max-position-embeddings 32768 \
    --micro-batch-size 1 --global-batch-size 8 \
    --train-iters 1000 --lr 1e-4 --min-lr 1e-6 \
    --lr-decay-style cosine --lr-warmup-iters 50 \
    --split 100,0,0 --log-interval 10 --save /path/to/out
```

## Tests

Diffusion-specific precision and end-to-end tests live under
`tests/unit_tests/models/`:

```bash
pytest tests/unit_tests/models/test_diffusion_alpha_scheduler.py    # 23 scheduler tests
pytest tests/unit_tests/models/test_diffusion_precision.py          # 23 loss tests
pytest tests/unit_tests/models/test_diffusion_e2e_precision.py      # 18 end-to-end tests
pytest tests/unit_tests/models/test_bd3lm_flex_attention.py         # 17 flex backend tests
pytest tests/unit_tests/models/test_editflow_kappa_scheduler.py     # 28 EditFlow scheduler tests
```

---

# Latest News

- **[2026/01]** **[Dynamic Context Parallelism](https://developer.nvidia.com/blog/speeding-up-variable-length-training-with-dynamic-context-parallelism-and-nvidia-megatron-core/)** - Up to 1.48x speedup for variable-length sequence training with adaptive CP sizing.
- **[2025/12]** **Megatron Core development has moved to GitHub!** All development and CI now happens in the open. We welcome community contributions.
- **[2025/10]** **[Megatron Dev Branch](https://github.com/NVIDIA/Megatron-LM/tree/dev)** - early access branch with experimental features.
- **[2025/10]** **[Megatron Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)** - Bidirectional converter for interoperability between Hugging Face and Megatron checkpoints, featuring production-ready recipes for popular models.
- **[2025/08]** **[MoE Q3-Q4 2025 Roadmap](https://github.com/NVIDIA/Megatron-LM/issues/1729)** - Comprehensive roadmap for MoE features including DeepSeek-V3, Qwen3, advanced parallelism strategies, FP8 optimizations, and Blackwell performance enhancements.
- **[2025/08]** **[GPT-OSS Model](https://github.com/NVIDIA/Megatron-LM/issues/1739)** - Advanced features including YaRN RoPE scaling, attention sinks, and custom activation functions are being integrated into Megatron Core.
- **[2025/06]** **[Megatron MoE Model Zoo](https://github.com/yanring/Megatron-MoE-ModelZoo)** - Best practices and optimized configurations for training DeepSeek-V3, Mixtral, and Qwen3 MoE models with performance benchmarking and checkpoint conversion tools.
- **[2025/05]** Megatron Core v0.11.0 brings new capabilities for multi-data center LLM training ([blog](https://developer.nvidia.com/blog/turbocharge-llm-training-across-long-haul-data-center-networks-with-nvidia-nemo-framework/)).

<details>
<summary>Previous News</summary>

- **[2024/07]** Megatron Core v0.7 improves scalability and training resiliency and adds support for multimodal training ([blog](https://developer.nvidia.com/blog/train-generative-ai-models-more-efficiently-with-new-nvidia-Megatron-Core-functionalities/)).
- **[2024/06]** Megatron Core added supports for Mamba-based models. Check out our paper [An Empirical Study of Mamba-based Language Models](https://arxiv.org/pdf/2406.07887) and [code example](https://github.com/NVIDIA/Megatron-LM/tree/ssm/examples/mamba).
- **[2024/01 Announcement]** NVIDIA has released the core capabilities in **Megatron-LM** into [**Megatron Core**](https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/core) in this repository. Megatron Core expands upon Megatron-LM's GPU-optimized techniques with more cutting-edge innovations on system-level optimizations, featuring composable and modular APIs.

</details>




# Project Structure

```
Megatron-LM/
├── megatron/
│   ├── core/                    # Megatron Core (kernels, parallelism, building blocks)
│   │   ├── models/              # Transformer models
│   │   ├── transformer/         # Transformer building blocks
│   │   ├── tensor_parallel/     # Tensor parallelism
│   │   ├── pipeline_parallel/   # Pipeline parallelism
│   │   ├── distributed/         # Distributed training (FSDP, DDP)
│   │   ├── optimizer/           # Optimizers
│   │   ├── datasets/            # Dataset loaders
│   │   ├── inference/           # Inference engines
│   │   └── export/              # Model export (e.g. TensorRT-LLM)
│   ├── training/                # Training scripts
│   ├── inference/               # Inference server
│   ├── legacy/                  # Legacy components
│   └── post_training/           # Post-training (RLHF, etc.)
├── examples/                    # Ready-to-use training examples
├── tools/                       # Utility tools
├── tests/                       # Comprehensive test suite
└── docs/                        # Documentation
```



# Performance Benchmarking

For our latest performance benchmarking results, please refer to [NVIDIA Megatron Bridge Performance Summary](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-summary.html).

Our codebase efficiently trains models from 2B to 462B parameters across thousands of GPUs, achieving up to **47% Model FLOP Utilization (MFU)** on H100 clusters.

![Model table](images/model_table.png)

**Benchmark Configuration:**

- **Vocabulary size**: 131,072 tokens
- **Sequence length**: 4096 tokens
- **Model scaling**: Varied hidden size, attention heads, and layers to achieve target parameter counts
- **Communication optimizations**: Fine-grained overlapping with DP (`--overlap-grad-reduce`, `--overlap-param-gather`), TP (`--tp-comm-overlap`), and PP (enabled by default)

**Key Results:**

- **6144 H100 GPUs**: Successfully benchmarked 462B parameter model training
- **Superlinear scaling**: MFU increases from 41% to 47-48% with model size
- **End-to-end measurement**: Throughputs include all operations (data loading, optimizer steps, communication, logging)
- **Production ready**: Full training pipeline with checkpointing and fault tolerance
- *Note: Performance results measured without training to convergence*

## Weak Scaling Results

Our weak scaled results show superlinear scaling (MFU increases from 41% for the smallest model considered to 47-48% for the largest models); this is because larger GEMMs have higher arithmetic intensity and are consequently more efficient to execute.

![Weak scaling](images/weak_scaling.png)

## Strong Scaling Results

We also strong scaled the standard GPT-3 model (our version has slightly more than 175 billion parameters due to larger vocabulary size) from 96 H100 GPUs to 4608 GPUs, using the same batch size of 1152 sequences throughout. Communication becomes more exposed at larger scale, leading to a reduction in MFU from 47% to 42%.

![Strong scaling](images/strong_scaling.png)






# Roadmaps

- **[MoE Roadmap](https://github.com/NVIDIA/Megatron-LM/issues/1729)** - DeepSeek-V3, Qwen3, advanced parallelism, FP8 optimizations, and Blackwell enhancements

# Resources

## Getting Help

- 📖 **[Documentation](https://docs.nvidia.com/Megatron-Core/)** - Official documentation
- 🐛 **[Issues](https://github.com/NVIDIA/Megatron-LM/issues)** - Bug reports and feature requests

## Contributing

We ❤️ contributions! Ways to contribute:

- 🐛 **Report bugs** - Help us improve reliability
- 💡 **Suggest features** - Shape the future of Megatron Core
- 📝 **Improve docs** - Make Megatron Core more accessible
- 🔧 **Submit PRs** - Contribute code improvements

**→ [Contributing Guide](./CONTRIBUTING.md)**

## Citation

If you use Megatron in your research or project, we appreciate that you use the following citations:

```bibtex
@article{megatron-lm,
  title={Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism},
  author={Shoeybi, Mohammad and Patwary, Mostofa and Puri, Raul and LeGresley, Patrick and Casper, Jared and Catanzaro, Bryan},
  journal={arXiv preprint arXiv:1909.08053},
  year={2019}
}
```
