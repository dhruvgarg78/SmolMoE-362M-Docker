from ..config import ModelConfig
import torch

def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)

class RotaryEmbedding:
    def __init__(self, dim, max_seq_len=ModelConfig().max_seq_length):
        theta = 10000.0
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_seq_len)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        self.cos = freqs.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, seq, dim)
        self.sin = freqs.sin().unsqueeze(0).unsqueeze(0)

    def apply(self, q, k):
        # q, k: (B, H, T, D)
        seq_len = q.shape[2]  # T

        cos = self.cos[:, :, :seq_len, :].to(q.device)  # (1, 1, T, D/2)
        sin = self.sin[:, :, :seq_len, :].to(q.device)

        cos = torch.repeat_interleave(cos, repeats=2, dim=-1)  # (1, 1, T, D)
        sin = torch.repeat_interleave(sin, repeats=2, dim=-1)

        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        return q, k

