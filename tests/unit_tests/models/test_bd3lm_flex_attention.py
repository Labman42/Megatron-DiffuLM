# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
Precision comparison tests for BD3LM attention backends.

Verifies that flex_attention produces identical results to the dense SDPA
mask for the BD3LM block-sparse attention pattern.
"""

import math
import pytest
import torch
import torch.nn.functional as F

# Import the mask creation functions from pretrain_bd3lm
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from pretrain_bd3lm import _create_bd3lm_attention_mask

try:
    from pretrain_bd3lm import _bd3lm_flex_mask_fn, _create_bd3lm_flex_block_mask, _FLEX_AVAILABLE
except ImportError:
    _FLEX_AVAILABLE = False

TOLERANCE = 1e-5


class TestBD3LMMaskConsistency:
    """Verify that dense and flex masks encode the same attention pattern."""

    @pytest.mark.parametrize("seq_len,block_size", [
        (8, 4), (16, 4), (32, 8), (64, 16), (128, 32),
    ])
    def test_dense_mask_structure(self, seq_len, block_size):
        """Verify dense mask has correct block structure."""
        mask = _create_bd3lm_attention_mask(seq_len * 2, block_size, torch.device('cpu'))
        assert mask.shape == (1, 1, seq_len * 2, seq_len * 2)
        assert mask.dtype == torch.bool

        n = seq_len
        # x_t self-attention (top-left): block diagonal
        xt_xt = mask[0, 0, :n, :n]
        # x_t should not attend across blocks
        for i in range(n):
            block_i = i // block_size
            for j in range(n):
                block_j = j // block_size
                if block_i == block_j:
                    assert xt_xt[i, j].item(), f"xt[{i}] should attend to xt[{j}] (same block)"
                else:
                    assert not xt_xt[i, j].item(), f"xt[{i}] should NOT attend to xt[{j}] (diff block)"

    @pytest.mark.parametrize("seq_len,block_size", [
        (8, 4), (16, 8), (32, 16),
    ])
    def test_mask_symmetry_properties(self, seq_len, block_size):
        """Verify mask sub-components have correct properties."""
        mask_2d = _create_bd3lm_attention_mask(seq_len * 2, block_size, torch.device('cpu'))[0, 0]
        n = seq_len

        # M_BD: x_t↔x_t block diagonal (top-left)
        m_bd_xt = mask_2d[:n, :n]
        # Should be symmetric within blocks
        for b_start in range(0, n, block_size):
            b_end = min(b_start + block_size, n)
            block = m_bd_xt[b_start:b_end, b_start:b_end]
            assert torch.all(block), "Block diagonal should be all True within block"

        # M_BC: x_0↔x_0 block causal (bottom-right)
        m_bc = mask_2d[n:, n:]
        # Should be block-lower-triangular
        for i in range(n):
            block_i = i // block_size
            for j in range(n):
                block_j = j // block_size
                if block_j <= block_i:
                    assert m_bc[i, j].item(), f"x0[{i}] should attend to x0[{j}] (block causal)"
                else:
                    assert not m_bc[i, j].item(), f"x0[{i}] should NOT attend to x0[{j}]"

    @pytest.mark.skipif(not _FLEX_AVAILABLE, reason="flex_attention not available")
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for flex_attention")
    @pytest.mark.parametrize("seq_len,block_size", [
        (16, 4), (32, 8), (64, 16), (128, 32),
    ])
    def test_flex_mask_matches_dense(self, seq_len, block_size):
        """Verify flex_attention BlockMask encodes the same pattern as dense mask."""
        device = torch.device('cuda')
        dense_mask = _create_bd3lm_attention_mask(seq_len * 2, block_size, device)[0, 0]

        # Create flex BlockMask and materialize it for comparison
        block_mask = _create_bd3lm_flex_block_mask(seq_len * 2, block_size, device)

        # Materialize the BlockMask by running a dummy attention
        # and checking which positions are attended to
        total_len = seq_len * 2
        q = torch.ones(1, 1, total_len, 1, device=device)
        k = torch.ones(1, 1, total_len, 1, device=device)
        v = torch.eye(total_len, device=device).unsqueeze(0).unsqueeze(0)  # [1, 1, 2L, 2L]

        from torch.nn.attention.flex_attention import flex_attention
        # flex_attention output will show which positions each query attends to
        # Use identity values so output[q] = sum of attended positions
        out = flex_attention(q, k, v, block_mask=block_mask)  # [1, 1, 2L, 2L]
        flex_attended = (out[0, 0] > 0)  # which kv positions contributed

        # Compare: flex should attend to exactly the same positions as dense
        # Note: due to softmax normalization, even zero-masked positions get some weight
        # So we compare at a coarser level: check that the block structure matches
        for q_pos in range(0, total_len, block_size):
            for kv_pos in range(0, total_len, block_size):
                dense_block = dense_mask[q_pos, kv_pos].item()
                flex_block = flex_attended[q_pos, kv_pos].item()
                assert dense_block == flex_block, (
                    f"Mismatch at q={q_pos}, kv={kv_pos}: dense={dense_block}, flex={flex_block}"
                )


class TestBD3LMAttentionPrecision:
    """Compare attention output between dense SDPA and flex_attention."""

    @pytest.mark.skipif(not _FLEX_AVAILABLE, reason="flex_attention not available")
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("seq_len,block_size", [
        (16, 4), (32, 8), (64, 16),
    ])
    def test_attention_output_matches(self, seq_len, block_size):
        """Verify that dense SDPA and flex_attention produce the same output."""
        device = torch.device('cuda')
        b, nh, hd = 2, 4, 32
        total_len = seq_len * 2

        torch.manual_seed(42)
        q = torch.randn(b, nh, total_len, hd, device=device, dtype=torch.float32)
        k = torch.randn(b, nh, total_len, hd, device=device, dtype=torch.float32)
        v = torch.randn(b, nh, total_len, hd, device=device, dtype=torch.float32)

        scale = 1.0 / math.sqrt(hd)

        # Dense SDPA path
        dense_mask = _create_bd3lm_attention_mask(total_len, block_size, device)
        # Convert bool mask to float mask for SDPA (True=attend, False=mask)
        dense_float = torch.where(dense_mask, 0.0, float('-inf'))
        dense_float = dense_float.expand(b, nh, total_len, total_len)
        out_dense = F.scaled_dot_product_attention(q, k, v, attn_mask=dense_float, scale=scale)

        # flex_attention path
        from torch.nn.attention.flex_attention import flex_attention
        block_mask = _create_bd3lm_flex_block_mask(total_len, block_size, device)
        out_flex = flex_attention(q, k, v, block_mask=block_mask, scale=scale)

        # Compare
        torch.testing.assert_close(
            out_dense, out_flex, atol=1e-4, rtol=1e-4,
            msg=f"Dense vs flex mismatch for seq_len={seq_len}, block_size={block_size}"
        )

    @pytest.mark.skipif(not _FLEX_AVAILABLE, reason="flex_attention not available")
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_attention_output_bf16(self):
        """Verify dense vs flex precision in bf16."""
        device = torch.device('cuda')
        seq_len, block_size = 32, 8
        b, nh, hd = 2, 4, 32
        total_len = seq_len * 2

        torch.manual_seed(42)
        q = torch.randn(b, nh, total_len, hd, device=device, dtype=torch.bfloat16)
        k = torch.randn(b, nh, total_len, hd, device=device, dtype=torch.bfloat16)
        v = torch.randn(b, nh, total_len, hd, device=device, dtype=torch.bfloat16)

        scale = 1.0 / math.sqrt(hd)

        dense_mask = _create_bd3lm_attention_mask(total_len, block_size, device)
        dense_float = torch.where(dense_mask, 0.0, float('-inf')).to(torch.bfloat16)
        dense_float = dense_float.expand(b, nh, total_len, total_len)
        out_dense = F.scaled_dot_product_attention(q, k, v, attn_mask=dense_float, scale=scale)

        from torch.nn.attention.flex_attention import flex_attention
        block_mask = _create_bd3lm_flex_block_mask(total_len, block_size, device)
        out_flex = flex_attention(q, k, v, block_mask=block_mask, scale=scale)

        torch.testing.assert_close(out_dense, out_flex, atol=1e-2, rtol=1e-2)


class TestBD3LMSftCompactMask:
    """Test the SFT-optimized three-segment BD3LM attention mask."""

    def _import_sft_mask(self):
        from pretrain_bd3lm import _create_bd3lm_sft_attention_mask
        return _create_bd3lm_sft_attention_mask

    def test_sft_mask_shape(self):
        create = self._import_sft_mask()
        P, R, bs = 8, 16, 4
        mask = create(P, R, bs, torch.device('cpu'))
        assert mask.shape == (1, 1, P + 2 * R, P + 2 * R)

    def test_prompt_self_attention(self):
        """Prompt tokens should see all other prompt tokens (full bidirectional)."""
        create = self._import_sft_mask()
        P, R, bs = 8, 16, 4
        mask = create(P, R, bs, torch.device('cpu'))[0, 0]
        # Prompt block [0:P, 0:P] should be all True
        assert torch.all(mask[:P, :P]), "Prompt self-attention should be full bidirectional"

    def test_prompt_cannot_see_response(self):
        """Prompt tokens should NOT attend to response tokens."""
        create = self._import_sft_mask()
        P, R, bs = 8, 16, 4
        mask = create(P, R, bs, torch.device('cpu'))[0, 0]
        # Prompt → resp_xt and resp_x0 should be False
        assert not torch.any(mask[:P, P:]), "Prompt should not see response segments"

    def test_resp_xt_sees_prompt(self):
        """All resp_xt tokens should see all prompt tokens."""
        create = self._import_sft_mask()
        P, R, bs = 8, 16, 4
        mask = create(P, R, bs, torch.device('cpu'))[0, 0]
        assert torch.all(mask[P:P+R, :P]), "resp_xt should see all prompt tokens"

    def test_resp_x0_sees_prompt(self):
        """All resp_x0 tokens should see all prompt tokens."""
        create = self._import_sft_mask()
        P, R, bs = 8, 16, 4
        mask = create(P, R, bs, torch.device('cpu'))[0, 0]
        assert torch.all(mask[P+R:, :P]), "resp_x0 should see all prompt tokens"

    def test_resp_xt_block_diagonal(self):
        """resp_xt tokens should only see same-block resp_xt tokens."""
        create = self._import_sft_mask()
        P, R, bs = 4, 16, 4
        mask = create(P, R, bs, torch.device('cpu'))[0, 0]
        xt_self = mask[P:P+R, P:P+R]
        for i in range(R):
            bi = i // bs
            for j in range(R):
                bj = j // bs
                if bi == bj:
                    assert xt_self[i, j], f"xt[{i}] should attend to xt[{j}] (same block)"
                else:
                    assert not xt_self[i, j], f"xt[{i}] should NOT attend to xt[{j}] (diff block)"

    def test_resp_xt_offset_block_causal_to_x0(self):
        """resp_xt should see strictly earlier resp_x0 blocks."""
        create = self._import_sft_mask()
        P, R, bs = 4, 16, 4
        mask = create(P, R, bs, torch.device('cpu'))[0, 0]
        xt_to_x0 = mask[P:P+R, P+R:]
        for i in range(R):
            bi = i // bs
            for j in range(R):
                bj = j // bs
                if bi > bj:
                    assert xt_to_x0[i, j], f"xt[{i}] should attend to x0[{j}] (earlier block)"
                else:
                    assert not xt_to_x0[i, j], f"xt[{i}] should NOT attend to x0[{j}]"

    def test_resp_x0_block_causal(self):
        """resp_x0 should see current and earlier resp_x0 blocks."""
        create = self._import_sft_mask()
        P, R, bs = 4, 16, 4
        mask = create(P, R, bs, torch.device('cpu'))[0, 0]
        x0_self = mask[P+R:, P+R:]
        for i in range(R):
            bi = i // bs
            for j in range(R):
                bj = j // bs
                if bj <= bi:
                    assert x0_self[i, j], f"x0[{i}] should attend to x0[{j}] (block causal)"
                else:
                    assert not x0_self[i, j], f"x0[{i}] should NOT attend to x0[{j}]"

    def test_resp_x0_cannot_see_resp_xt(self):
        """resp_x0 should NOT attend to resp_xt."""
        create = self._import_sft_mask()
        P, R, bs = 8, 16, 4
        mask = create(P, R, bs, torch.device('cpu'))[0, 0]
        assert not torch.any(mask[P+R:, P:P+R]), "resp_x0 should not see resp_xt"

    def test_compact_saves_memory(self):
        """Verify compact mask is smaller than full 2L mask."""
        create = self._import_sft_mask()
        P, R, bs = 32, 32, 8
        L = P + R  # full sequence length
        compact_mask = create(P, R, bs, torch.device('cpu'))
        full_mask = _create_bd3lm_attention_mask(2 * L, bs, torch.device('cpu'))
        compact_size = compact_mask.nelement()
        full_size = full_mask.nelement()
        assert compact_size < full_size, (
            f"Compact mask ({compact_size}) should be smaller than full ({full_size})"
        )
        # For P=32, R=32: compact = (32+64)^2 = 9216, full = (128)^2 = 16384
        savings = 1.0 - compact_size / full_size
        print(f"Memory savings: {savings:.1%} (compact={compact_size}, full={full_size})")

    @pytest.mark.skipif(not _FLEX_AVAILABLE, reason="flex_attention not available")
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_sft_flex_matches_dense(self):
        """Verify SFT flex_attention matches dense mask."""
        from pretrain_bd3lm import _create_bd3lm_sft_flex_block_mask
        P, R, bs = 8, 16, 4
        device = torch.device('cuda')

        dense = self._import_sft_mask()(P, R, bs, device)[0, 0]
        flex_mask = _create_bd3lm_sft_flex_block_mask(P, R, bs, device)

        T = P + 2 * R
        b_test, nh, hd = 1, 1, 32
        torch.manual_seed(42)
        q = torch.randn(b_test, nh, T, hd, device=device)
        k = torch.randn(b_test, nh, T, hd, device=device)
        v = torch.randn(b_test, nh, T, hd, device=device)
        scale = 1.0 / math.sqrt(hd)

        dense_float = torch.where(dense, 0.0, float('-inf')).unsqueeze(0).unsqueeze(0)
        out_dense = F.scaled_dot_product_attention(q, k, v, attn_mask=dense_float, scale=scale)

        from torch.nn.attention.flex_attention import flex_attention
        out_flex = flex_attention(q, k, v, block_mask=flex_mask, scale=scale)

        torch.testing.assert_close(out_dense, out_flex, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
