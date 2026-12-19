"""FlashAttention-2 forward pass as a fused Triton kernel.

(b) FlashAttentionTriton: same interface as FlashAttentionPytorch, but forward launches
    flash_fwd_kernel (Algorithm 1) instead of looping in PyTorch.
(c) is_causal: optional flag (default False) that masks keys after each query with -1e6.

Kept in its own module because Triton is only installed on the GPU host; importing
cs336_systems.flash_attention_pytorch must keep working on CPU-only machines.
"""

import math

import einops
import torch
import triton
import triton.language as tl

from cs336_systems.flash_attention_pytorch import flash_backward

# Candidate (B_q, B_k, num_warps, num_stages) for autotuning. Tile sizes are powers of 2 and
# at least 16 (tl.dot's minimum). Keep the list short: every config is compiled and timed
# the first time a new key (shape, dtype, causal flag) is seen.
_AUTOTUNE_CONFIGS = [
    triton.Config({"B_q": B_q, "B_k": B_k}, num_warps=num_warps, num_stages=num_stages)
    for B_q, B_k, num_warps, num_stages in [
        (16, 16, 4, 2),  # first: the fallback that always fits
        (32, 32, 4, 2),
        (64, 32, 4, 2),
        (64, 32, 4, 3),
        (64, 64, 4, 2),
        (64, 64, 8, 3),
        (128, 32, 4, 2),
        (128, 64, 8, 2),
        (128, 64, 8, 3),
        (128, 128, 8, 2),
    ]
]


def _prune_configs(configs, named_args, **kwargs):
    """Drop configs whose tiles are larger than the sequence, so no tile overhangs N_q or N_k."""
    N_q, N_k = named_args["N_q"], named_args["N_k"]
    kept = [c for c in configs if c.kwargs["B_q"] <= N_q and c.kwargs["B_k"] <= N_k]
    return kept or configs[:1]


# Re-tune per (N_q, N_k, d, is_causal); Triton also keys on the tensor dtypes.
# Configs that need more shared memory than the GPU has fail to compile and are skipped.
# Tuning reruns the kernel many times, which is safe because it overwrites O and L.
@triton.autotune(
    configs=_AUTOTUNE_CONFIGS,
    key=["N_q", "N_k", "d", "is_causal"],
    prune_configs_by={"early_config_prune": _prune_configs},
)
@triton.jit
def flash_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    L_ptr,
    stride_qb,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vk,
    stride_vd,
    stride_ob,
    stride_oq,
    stride_od,
    stride_lb,
    stride_lq,
    N_q,
    N_k,
    scale,
    d: tl.constexpr,
    B_q: tl.constexpr,
    B_k: tl.constexpr,
    is_causal: tl.constexpr,
):
    # Program indices: one program per (query tile, batch index).
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    # Offset each pointer with the corresponding batch index
    # multiplied with the batch stride for each tensor.
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_q, d),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * B_q, 0),
        block_shape=(B_q, d),
        order=(1, 0),
    )

    # K and V block pointers start at key tile 0 and advance inside the loop.
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_k, d),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(B_k, d),
        order=(1, 0),
    )

    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_k, d),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(B_k, d),
        order=(1, 0),
    )

    # O: same layout as Q.

    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_q, d),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * B_q, 0),
        block_shape=(B_q, d),
        order=(1, 0),
    )

    # L: 1-D, one value per query row.
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_q,),
        strides=(stride_lq,),
        offsets=(query_tile_index * B_q,),
        block_shape=(B_q,),
        order=(0,),
    )

    # Algorithm 1 line 5: load the query tile Q_i (stays on chip for the whole loop).
    Q_i = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")

    # Algorithm 1 line 6: on-chip float32 buffers O_i, l_i, m_i (m_i starts at -inf).
    O_i = tl.zeros((B_q, d), dtype=tl.float32)
    l_i = tl.zeros((B_q,), dtype=tl.float32)
    m_i = tl.full((B_q,), float("-inf"), dtype=tl.float32)

    # Algorithm 1 line 7: the single loop over key tiles.
    for j in range(tl.cdiv(N_k, B_k)):
        # Algorithm 1 line 8: load K^(j), V^(j).
        K_j = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        V_j = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

        # Algorithm 1 line 9: S_ij = Q_i K^(j)^T / sqrt(d).
        S_ij = tl.dot(Q_i, tl.trans(K_j)) * scale

        # (c) Causal mask, before the running max (line 10) so masked scores never become the max.
        if is_causal:
            # Global query rows and key columns of this tile.
            q_idx = query_tile_index * B_q + tl.arange(0, B_q)
            k_idx = j * B_k + tl.arange(0, B_k)
            # A query attends only to keys at or before its own position.
            mask = q_idx[:, None] >= k_idx[None, :]  # (B_q, B_k)

            # Add -1e6 to masked-out scores (matches the reference).
            S_ij = tl.where(mask, S_ij, S_ij - 1e6)

        # Algorithm 1 line 10: running row max m_i.
        m_i_old = m_i  # keep the previous max: lines 12-13 rescale by exp(m_i_old - m_i)
        m_i = tl.maximum(m_i, tl.max(S_ij, axis=1))

        # Algorithm 1 line 11: unnormalized probabilities P~_ij.
        P_ij = tl.exp(S_ij - m_i[:, None])

        # Algorithm 1 line 12: rescale and update the running denominator l_i.
        l_i = tl.exp(m_i_old - m_i) * l_i + tl.sum(P_ij, axis=1)
        # Algorithm 1 line 13: rescale O_i, then accumulate P~_ij V^(j) (P~_ij cast to V's dtype).
        O_i = tl.exp(m_i_old - m_i)[:, None] * O_i
        O_i = tl.dot(P_ij.to(V_j.dtype), V_j, acc=O_i)

        # Advance to the next key tile.
        K_block_ptr = K_block_ptr.advance((B_k, 0))
        V_block_ptr = V_block_ptr.advance((B_k, 0))

    # Algorithm 1 line 15: normalize O_i by l_i.
    O_i = O_i / l_i[:, None]

    # Algorithm 1 line 16: L_i = m_i + log(l_i).
    L_i = m_i + tl.log(l_i)
    # Algorithm 1 lines 17-18: write O_i (in O's dtype) and L_i.
    tl.store(O_block_ptr, O_i.to(O_block_ptr.type.element_ty), boundary_check=(0, 1))
    tl.store(L_block_ptr, L_i, boundary_check=(0,))


class FlashAttentionTriton(torch.autograd.Function):
    """FlashAttention-2 forward pass (Algorithm 1) via the fused Triton kernel."""

    @staticmethod
    def forward(ctx, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, is_causal: bool = False) -> torch.Tensor:
        """
        Args:
            Q: (*B, N_q, d), any number of leading batch dims
            K: (*B, N_k, d)
            V: (*B, N_k, d)
            is_causal: if True, query i attends only to keys j <= i (part c). Defaults to False.

        Returns:
            O: (*B, N_q, d). Saves L (*B, N_q), Q, K, V, O for backward.
        """
        assert Q.is_cuda
        assert K.is_cuda
        assert V.is_cuda
        assert Q.is_contiguous()
        assert K.is_contiguous()
        assert V.is_contiguous()

        *batch_shape, N_q, d = Q.shape
        N_k = K.shape[-2]
        device = Q.device

        # The kernel takes a single batch dim: flatten *B here, restore it on O and L at the end.
        Q = einops.rearrange(Q, "... N_q d -> (...) N_q d")  # (B N_q d)
        K = einops.rearrange(K, "... N_k d -> (...) N_k d")  # (B N_k d)
        V = einops.rearrange(V, "... N_k d -> (...) N_k d")  # (B N_k d)
        B = Q.shape[0]

        O = torch.zeros(B, N_q, d, dtype=Q.dtype, device=device)  # noqa: E741  (L stays float32)
        L = torch.zeros(B, N_q, device=device)

        # One program per (query tile, batch index). Autotune picks B_q and B_k, so the grid
        # is a function of the chosen config instead of a fixed tuple.
        def launch_grid(META):
            return (triton.cdiv(N_q, META["B_q"]), B)

        flash_fwd_kernel[launch_grid](
            Q,
            K,
            V,
            O,
            L,
            Q.stride(0),
            Q.stride(1),
            Q.stride(2),
            K.stride(0),
            K.stride(1),
            K.stride(2),
            V.stride(0),
            V.stride(1),
            V.stride(2),
            O.stride(0),
            O.stride(1),
            O.stride(2),
            L.stride(0),
            L.stride(1),
            N_q,
            N_k,
            1 / math.sqrt(d),
            d=d,
            is_causal=is_causal,
            # B_q and B_k come from the autotuned config; passing them here would be an error.
        )

        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        ctx.batch_shape = batch_shape

        O = O.reshape(*batch_shape, N_q, d)  # noqa: E741

        return O

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        # flash_backward: shared, torch.compile'd PyTorch backward (not Triton).
        # Saved tensors are flattened to one batch dim: Q, O (B, N_q, d), K, V (B, N_k, d), L (B, N_q).
        L, Q, K, V, O = ctx.saved_tensors  # noqa: E741
        dO = einops.rearrange(grad_out, "... N_q d -> (...) N_q d")

        dQ, dK, dV = flash_backward(Q, K, V, O, dO, L, ctx.is_causal)

        # One gradient per forward input, in the original (*B, N, d) shapes; None for is_causal.
        dQ = dQ.reshape(*ctx.batch_shape, *dQ.shape[-2:])
        dK = dK.reshape(*ctx.batch_shape, *dK.shape[-2:])
        dV = dV.reshape(*ctx.batch_shape, *dV.shape[-2:])
        return dQ, dK, dV, None
