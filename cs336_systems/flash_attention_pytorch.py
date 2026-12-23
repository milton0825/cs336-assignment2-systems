"""FlashAttention-2 as torch.autograd.Function subclasses.

(a) FlashAttentionPytorch: tiled forward pass (Algorithm 1) in pure PyTorch, no Triton, with optional causal masking.
flash_backward: backward pass with recomputation (Equations 13-19), plain PyTorch under
    torch.compile. FlashAttentionTriton has its own tiled Triton version (Algorithm 2).
"""

import math

import einops
import torch

# Tile sizes B_q and B_k. The handout requires at least 16 x 16; tests use powers of 2 >= 16.
Q_TILE_SIZE = 16
K_TILE_SIZE = 16


def _flash_backward(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    O: torch.Tensor,  # noqa: E741
    dO: torch.Tensor,
    L: torch.Tensor,
    is_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Backward pass with recomputation: rebuild P from Q, K and L instead of storing it.

    Args:
        Q: (B, N_q, d)
        K, V: (B, N_k, d)
        O, dO: (B, N_q, d)
        L: (B, N_q), the logsumexp saved by the forward pass
        is_causal: apply the same causal mask as the forward pass

    Returns:
        dQ (B, N_q, d), dK (B, N_k, d), dV (B, N_k, d)
    """
    d = Q.shape[-1]

    # D = rowsum(O ∘ dO), shape (B, N_q). Equal to rowsum(P ∘ dP).
    # Low-precision inputs (bf16): reductions and P, dS stay float32; matmul operands are cast
    # back to the input dtype, as in the Triton forward. No-ops for float32 inputs.
    D = (O.float() * dO.float()).sum(dim=-1)  # (B, N_q)

    # Equation 13: S = Q K^T / sqrt(d).
    S = einops.einsum(Q, K, "B N_q d, B N_k d -> B N_q N_k") / math.sqrt(d)  # (B N_q N_k)

    # Causal mask, exactly as in the forward pass: add -1e6 where key > query.
    if is_causal:
        q_idx = torch.arange(S.shape[-2], device=S.device)
        k_idx = torch.arange(S.shape[-1], device=S.device)
        mask = q_idx[:, None] >= k_idx[None, :]  # (N_q, N_k)
        S = torch.where(mask, S, S - 1e6)

    # Equation 14: P = exp(S - L), with L broadcast over the key axis.
    P = torch.exp(S.float() - L[..., None])  # (B N_q N_k), float32

    # Equation 15: dV = P^T dO.
    dV = einops.einsum(P.to(dO.dtype), dO, "B N_q N_k, B N_q d -> B N_k d")

    # Equation 16: dP = dO V^T.
    dP = einops.einsum(dO, V, "B N_q d, B N_k d -> B N_q N_k")

    # Equation 17: dS = P ∘ (dP - D), with D broadcast over the key axis.
    dS = (P * (dP.float() - D[..., None])).to(Q.dtype)

    # Equation 18: dQ = dS K / sqrt(d).
    dQ = einops.einsum(dS, K, "B N_q N_k, B N_k d -> B N_q d") / math.sqrt(d)

    # Equation 19: dK = dS^T Q / sqrt(d).
    dK = einops.einsum(dS, Q, "B N_q N_k, B N_q d -> B N_k d") / math.sqrt(d)

    return dQ, dK, dV


# Compiled lazily on the first call, so importing this module stays cheap.
flash_backward = torch.compile(_flash_backward)


class FlashAttentionPytorch(torch.autograd.Function):
    """FlashAttention-2 forward pass (Algorithm 1), tiled in plain PyTorch."""

    @staticmethod
    def forward(ctx, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, is_causal: bool = False) -> torch.Tensor:
        """
        Args:
            Q: (*B, N_q, d), any number of leading batch dims
            K: (*B, N_k, d)
            V: (*B, N_k, d)
            is_causal: if True, query i attends only to keys j <= i.

        Returns:
            O: (*B, N_q, d). Saves L, Q, K, V, O for backward, flattened to one batch dim.
        """
        *batch_shape, N_q, d = Q.shape
        N_k = K.shape[-2]

        # Flatten *B into one batch dim; restore it on the returned O, and in backward.
        Q = einops.rearrange(Q, "... N_q d -> (...) N_q d")  # (B, N_q, d)
        K = einops.rearrange(K, "... N_k d -> (...) N_k d")  # (B, N_k, d)
        V = einops.rearrange(V, "... N_k d -> (...) N_k d")  # (B, N_k, d)
        B = Q.shape[0]

        O = torch.zeros(B, N_q, d, dtype=Q.dtype, device=Q.device)  # noqa: E741  (L stays float32)
        L = torch.zeros(B, N_q, device=Q.device)

        B_q = B_k = 16
        T_q = N_q // B_q
        T_k = N_k // B_k

        # Algorithm 1 line 4: loop over query tiles i = 1..T_q.
        for i in range(0, T_q):
            # Algorithm 1 line 5: take the query tile Q_i (B_q x d).
            Q_i = Q[..., i * B_q : (i + 1) * B_q, :]

            # Algorithm 1 line 6: initialize O_i = 0, l_i = 0, m_i = -inf (keep them in float32).
            O_i = torch.zeros(B, B_q, d, dtype=torch.float32, device=Q.device)
            l_i = torch.zeros(B, B_q, dtype=torch.float32, device=Q.device)
            m_i = torch.full((B, B_q), float("-inf"), dtype=torch.float32, device=Q.device)

            # Algorithm 1 line 7: loop over key tiles j = 1..T_k.
            for j in range(0, T_k):
                # Algorithm 1 line 8: take the key/value tiles K^(j), V^(j) (B_k x d).
                K_j = K[..., j * B_k : (j + 1) * B_k, :]
                V_j = V[..., j * B_k : (j + 1) * B_k, :]

                # Algorithm 1 line 9: score tile S_i^(j) (B_q x B_k).
                S_ij = einops.einsum(Q_i, K_j, "... B_q d, ... B_k d -> ... B_q B_k ") / math.sqrt(d)

                # Causal mask: query may attend only to keys at or before its position; add -1e6 elsewhere.
                if is_causal:
                    q_idx = i * B_q + torch.arange(B_q, device=Q.device)
                    k_idx = j * B_k + torch.arange(B_k, device=Q.device)
                    mask = q_idx[:, None] >= k_idx[None, :]  # (B_q, B_k)
                    S_ij = torch.where(mask, S_ij, S_ij - 1e6)

                # Algorithm 1 line 10: update the running row max m_i.
                m_i_old = m_i
                m_i = torch.maximum(S_ij.amax(dim=-1), m_i)

                # Algorithm 1 line 11: unnormalized probabilities P~_i^(j).
                P_ij = torch.exp(S_ij - m_i[..., None])

                # Algorithm 1 line 12: rescale and update the running denominator l_i.
                l_i = torch.exp(m_i_old - m_i) * l_i + P_ij.sum(dim=-1)
                # Algorithm 1 line 13: rescale and update the output accumulator O_i.
                O_i = torch.exp(m_i_old - m_i)[..., None] * O_i + einops.einsum(P_ij.to(V_j.dtype), V_j, "... B_q B_k, ... B_k d -> ... B_q d")

            # Algorithm 1 line 15: normalize O_i by l_i.
            O_i = O_i / l_i[..., None]

            # Algorithm 1 line 16: L_i = m_i + log(l_i).
            L_i = m_i + torch.log(l_i)

            # Algorithm 1 lines 17-18: write O_i and L_i into O and L.
            O[..., i * B_q : (i + 1) * B_q, :] = O_i
            L[..., i * B_q : (i + 1) * B_q] = L_i

        # L is the only saved tensor of shape (B, N_q); the tests find it by shape.
        ctx.save_for_backward(L, Q, K, V, O)

        ctx.is_causal = is_causal
        ctx.batch_shape = batch_shape
        return O.reshape(*batch_shape, N_q, d)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        # Saved tensors are flattened to one batch dim: Q, O (B, N_q, d), K, V (B, N_k, d), L (B, N_q).
        L, Q, K, V, O = ctx.saved_tensors  # noqa: E741
        dO = einops.rearrange(grad_out, "... N_q d -> (...) N_q d")

        dQ, dK, dV = flash_backward(Q, K, V, O, dO, L, ctx.is_causal)

        # One gradient per forward input, in the original (*B, N, d) shapes; None for is_causal.
        dQ = dQ.reshape(*ctx.batch_shape, *dQ.shape[-2:])
        dK = dK.reshape(*ctx.batch_shape, *dK.shape[-2:])
        dV = dV.reshape(*ctx.batch_shape, *dV.shape[-2:])
        return dQ, dK, dV, None
