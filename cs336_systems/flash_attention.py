"""FlashAttention-2 as torch.autograd.Function subclasses.

(a) FlashAttentionPytorch: tiled forward pass (Algorithm 1) in pure PyTorch, no Triton.
"""

import math

import einops
import torch

# Tile sizes B_q and B_k. The handout requires at least 16 x 16; tests use powers of 2 >= 16.
Q_TILE_SIZE = 16
K_TILE_SIZE = 16


class FlashAttentionPytorch(torch.autograd.Function):
    """FlashAttention-2 forward pass (Algorithm 1), tiled in plain PyTorch."""

    @staticmethod
    def forward(ctx, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, is_causal: bool = False) -> torch.Tensor:
        """
        Args:
            Q: (*B, N_q, d), any number of leading batch dims
            K: (*B, N_k, d)
            V: (*B, N_k, d)
            is_causal: ignored in part (a).

        Returns:
            O: (*B, N_q, d). Saves L (*B, N_q), Q, K, V, O for backward.
        """
        *B, N_q, d = Q.shape
        N_k = K.shape[-2]

        O = torch.zeros(*B, N_q, d, device=Q.device)  # noqa: E741
        L = torch.zeros(*B, N_q, device=Q.device)

        B_q = B_k = 16
        T_q = N_q // B_q
        T_k = N_k // B_k

        # Algorithm 1 line 4: loop over query tiles i = 1..T_q.
        for i in range(0, T_q):
            # Algorithm 1 line 5: take the query tile Q_i (B_q x d).
            Q_i = Q[..., i * B_q : (i + 1) * B_q, :]

            # Algorithm 1 line 6: initialize O_i = 0, l_i = 0, m_i = -inf (keep them in float32).
            O_i = torch.zeros(*B, B_q, d, dtype=torch.float32, device=Q.device)
            l_i = torch.zeros(*B, B_q, dtype=torch.float32, device=Q.device)
            m_i = torch.full((*B, B_q), float("-inf"), dtype=torch.float32, device=Q.device)

            # Algorithm 1 line 7: loop over key tiles j = 1..T_k.
            for j in range(0, T_k):
                # Algorithm 1 line 8: take the key/value tiles K^(j), V^(j) (B_k x d).
                K_j = K[..., j * B_k : (j + 1) * B_k, :]
                V_j = V[..., j * B_k : (j + 1) * B_k, :]

                # Algorithm 1 line 9: score tile S_i^(j) (B_q x B_k).
                S_ij = einops.einsum(Q_i, K_j, "... B_q d, ... B_k d -> ... B_q B_k ") / math.sqrt(d)

                # Algorithm 1 line 10: update the running row max m_i.
                m_i_old = m_i
                m_i = torch.maximum(S_ij.amax(dim=-1), m_i)

                # Algorithm 1 line 11: unnormalized probabilities P~_i^(j).
                P_ij = torch.exp(S_ij - m_i[..., None])

                # Algorithm 1 line 12: rescale and update the running denominator l_i.
                l_i = torch.exp(m_i_old - m_i) * l_i + P_ij.sum(dim=-1)
                # Algorithm 1 line 13: rescale and update the output accumulator O_i.
                O_i = torch.exp(m_i_old - m_i)[..., None] * O_i + einops.einsum(P_ij, V_j, "... B_q B_k, ... B_k d -> ... B_q d")

            # Algorithm 1 line 15: normalize O_i by l_i.
            O_i = O_i / l_i[..., None]

            # Algorithm 1 line 16: L_i = m_i + log(l_i).
            L_i = m_i + torch.log(l_i)

            # Algorithm 1 lines 17-18: write O_i and L_i into O and L.
            O[..., i * B_q : (i + 1) * B_q, :] = O_i
            L[..., i * B_q : (i + 1) * B_q] = L_i

        # L is the only saved tensor of shape (*B, N_q); the tests find it by shape.
        ctx.save_for_backward(L, Q, K, V, O)

        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        raise NotImplementedError
