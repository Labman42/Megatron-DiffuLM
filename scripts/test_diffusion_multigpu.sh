#!/bin/bash
# Test diffusion training across different parallelism configurations.
# Run on llmit6-gpu with:
#   bash scripts/test_diffusion_multigpu.sh

set -euo pipefail

MEGATRON_DIR="/mnt/shared-storage-user/liudawei/home/Megatron-LM"
cd "$MEGATRON_DIR"

# Common args for all tests
COMMON_ARGS="
    --num-layers 4
    --hidden-size 256
    --num-attention-heads 4
    --seq-length 128
    --max-position-embeddings 128
    --micro-batch-size 2
    --global-batch-size 8
    --train-iters 10
    --lr 1e-4
    --min-lr 1e-5
    --lr-decay-style cosine
    --lr-warmup-iters 2
    --weight-decay 0.01
    --adam-beta1 0.9
    --adam-beta2 0.999
    --clip-grad 1.0
    --bf16
    --no-gradient-accumulation-fusion
    --mock-data
    --vocab-size 32000
    --position-embedding-type rope
    --transformer-impl local
    --no-persist-layer-norm
    --no-masked-softmax-fusion
    --no-bias-gelu-fusion
    --attention-softmax-in-fp32
    --log-interval 1
    --eval-interval 100
    --eval-iters 0
    --diffusion-mask-token-id 0
    --diffusion-alpha-scheduler LinearAlphaScheduler
    --diffusion-loss-norm-type token
    --diffusion-time-epsilon 0.001
    --tokenizer-type GPT2BPETokenizer
    --tokenizer-model /mnt/shared-storage-user/liudawei/home/Megatron-LM/tests/unit_tests/data/tokenizer.model
"

echo "========================================"
echo "Test 1: Single GPU (TP=1, PP=1)"
echo "========================================"
torchrun --nproc-per-node=1 pretrain_diffusion.py \
    $COMMON_ARGS \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 1 \
    2>&1 | tail -20

echo ""
echo "========================================"
echo "Test 2: TP=2 (2 GPUs)"
echo "========================================"
torchrun --nproc-per-node=2 pretrain_diffusion.py \
    $COMMON_ARGS \
    --tensor-model-parallel-size 2 \
    --pipeline-model-parallel-size 1 \
    2>&1 | tail -20

echo ""
echo "========================================"
echo "Test 3: PP=2 (2 GPUs)"
echo "========================================"
torchrun --nproc-per-node=2 pretrain_diffusion.py \
    $COMMON_ARGS \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 2 \
    2>&1 | tail -20

echo ""
echo "========================================"
echo "Test 4: TP=2, PP=2 (4 GPUs)"
echo "========================================"
torchrun --nproc-per-node=4 pretrain_diffusion.py \
    $COMMON_ARGS \
    --tensor-model-parallel-size 2 \
    --pipeline-model-parallel-size 2 \
    2>&1 | tail -20

echo ""
echo "========================================"
echo "Test 5: TP=2, DP=2 (4 GPUs)"
echo "========================================"
torchrun --nproc-per-node=4 pretrain_diffusion.py \
    $COMMON_ARGS \
    --tensor-model-parallel-size 2 \
    --pipeline-model-parallel-size 1 \
    2>&1 | tail -20

echo ""
echo "========================================"
echo "All tests completed!"
echo "========================================"
