"""FlashAttention-2 forward pass as a fused Triton kernel.

(b) FlashAttentionTriton: same interface as FlashAttentionPytorch, but forward launches
    flash_fwd_kernel (Algorithm 1) instead of looping in PyTorch.
(c) is_causal: optional flag (default False) that masks keys after each query with -1e6.

Kept in its own module because Triton is only installed on the GPU host; importing
cs336_systems.flash_attention must keep working on CPU-only machines.
"""

import math

import einops
import torch
import triton
import triton.language as tl

# Tile sizes B_q and B_k (at least 16; tune later).
Q_TILE_SIZE = 16
K_TILE_SIZE = 16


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
    D: tl.constexpr,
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
        shape=(N_q, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * B_q, 0),
        block_shape=(B_q, D),
        order=(1, 0),
    )

    # TODO: K_block_ptr and V_block_ptr: shape (N_k, D), block (B_k, D),
    #       starting at key tile 0 (they move inside the loop).
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_k, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(B_k, D),
        order=(1, 0),
    )

    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_k, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(B_k, D),
        order=(1, 0),
    )

    # TODO: O_block_ptr: same layout as Q_block_ptr, using O's strides.

    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_q, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * B_q, 0),
        block_shape=(B_q, D),
        order=(1, 0),
    )

    # TODO: L_block_ptr: 1-D, shape (N_q,), block (B_q,), order=(0,).
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_q,),
        strides=(stride_lq,),
        offsets=(query_tile_index * B_q,),
        block_shape=(B_q,),
        order=(0,),
    )

    # TODO: Algorithm 1 line 5: load the query tile Q_i (stays on chip for the whole loop).
    Q_i = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")

    # TODO: Algorithm 1 line 6: on-chip buffers O_i (B_q, D), l_i and m_i (B_q,),
    #       all tl.float32; m_i starts at -inf.
    O_i = tl.zeros((B_q, D), dtype=tl.float32)
    l_i = tl.zeros((B_q,), dtype=tl.float32)
    m_i = tl.full((B_q,), float("-inf"), dtype=tl.float32)

    # TODO: Algorithm 1 line 7: the single loop over key tiles, j in range(tl.cdiv(N_k, B_k)).
    for j in range(tl.cdiv(N_k, B_k)):
        #   TODO: line 8: load K^(j), V^(j).
        K_j = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        V_j = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

        #   TODO: line 9: S_ij = Q_i @ K^(j)^T * scale   (tl.dot, tl.trans).
        S_ij = tl.dot(Q_i, tl.trans(K_j)) * scale

        # (c) Causal mask, before the running max (line 10) so masked scores never become the max.
        if is_causal:
            # TODO: query index vector (B_q,): this program's global query rows (tl.arange + tile offset).
            q_idx = query_tile_index * B_q + tl.arange(0, B_q)
            # TODO: key index vector (B_k,): key tile j's global key columns.
            k_idx = j * B_k + tl.arange(0, B_k)
            # TODO: square mask (B_q, B_k) by comparing them with broadcasting ([:, None], [None, :]);
            #       a query may attend only to keys at or before its own position.
            mask = q_idx[:, None] >= k_idx[None, :]  # (B_q, B_k)

            # TODO: add -1e6 to the masked-out entries of S_ij (tl.where).
            S_ij = tl.where(mask, S_ij, S_ij - 1e6)

        #   TODO: line 10: new running max m_i.
        m_i_old = m_i  # keep the previous max: lines 12-13 rescale by exp(m_i_old - m_i)
        m_i = tl.maximum(m_i, tl.max(S_ij, axis=1))

        #   TODO: line 11: P~_ij = exp(S_ij - m_i[:, None]).
        P_ij = tl.exp(S_ij - m_i[:, None])

        #   TODO: line 12: rescale and update l_i.
        l_i = tl.exp(m_i_old - m_i) * l_i + tl.sum(P_ij, axis=1)
        #   TODO: line 13: rescale O_i, then accumulate P~_ij @ V^(j) with tl.dot(..., acc=O_i);
        #         cast P~_ij to V^(j)'s dtype first.
        O_i = tl.exp(m_i_old - m_i)[:, None] * O_i
        O_i = tl.dot(P_ij.to(V_j.dtype), V_j, acc=O_i)

        #   TODO: advance K_block_ptr and V_block_ptr by one key tile at the END of the loop.
        K_block_ptr = K_block_ptr.advance((B_k, 0))
        V_block_ptr = V_block_ptr.advance((B_k, 0))

    # TODO: Algorithm 1 line 15: normalize O_i by l_i.
    O_i = O_i / l_i[:, None]

    # TODO: Algorithm 1 line 16: L_i = m_i + log(l_i).
    L_i = m_i + tl.log(l_i)
    # TODO: Algorithm 1 lines 17-18: store O_i (cast to O_block_ptr.type.element_ty) and L_i.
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
        # TODO: check inputs are CUDA and contiguous; read *B, N_q, N_k, d.
        # TODO: the kernel takes a single batch dim (stride_qb, grid axis 1), so flatten *B into one
        #       dim of size prod(B) here (einops pack/rearrange), and restore *B on O and L afterwards.
        assert Q.is_cuda
        assert K.is_cuda
        assert V.is_cuda
        assert Q.is_contiguous()
        assert K.is_contiguous()
        assert V.is_contiguous()

        *batch_shape, N_q, d = Q.shape
        N_k = K.shape[-2]
        device = Q.device

        Q = einops.rearrange(Q, "... N_q d -> (...) N_q d")  # (B N_q d)
        K = einops.rearrange(K, "... N_k d -> (...) N_k d")  # (B N_k d)
        V = einops.rearrange(V, "... N_k d -> (...) N_k d")  # (B N_k d)
        B = Q.shape[0]

        # TODO: allocate outputs O (like the flattened Q) and L (prod(B), N_q) on Q's device.
        O = torch.zeros(B, N_q, d, device=device)  # noqa: E741
        L = torch.zeros(B, N_q, device=device)

        # TODO: launch grid (T_q, prod(B)) with T_q = cdiv(N_q, B_q).
        B_q = B_k = 16

        launch_grid = (triton.cdiv(N_q, B_q), B)

        # TODO: launch flash_fwd_kernel[grid](...): the tensors, every stride (tensor.stride(i)),
        #       N_q, N_k, scale = 1/sqrt(d), D=d, B_q, B_k.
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
            d,
            B_q,
            B_k,
            is_causal,
        )

        # TODO: save L, Q, K, V, O for backward (L must be the only saved tensor of shape (*B, N_q)),
        #       set ctx.is_causal, and return O.

        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        ctx.batch_shape = batch_shape

        O = O.reshape(*batch_shape, N_q, d)  # noqa: E741

        return O

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        raise NotImplementedError
