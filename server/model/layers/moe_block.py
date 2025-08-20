from .expert_mlp import ExpertMLP
from .gating import Top2Gating
import torch
import torch.nn as nn

class MoEBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.top_k_experts
        self.intermediate_size = config.intermediate_size

        # Experts
        self.experts = nn.ModuleList([
            ExpertMLP(self.hidden_size, self.intermediate_size)
            for _ in range(self.num_experts)
        ])

        # Shared expert (optional)
        self.shared_expert = ExpertMLP(self.hidden_size, self.intermediate_size)

        # Gating
        self.gating = Top2Gating(self.hidden_size, self.num_experts, top_k=self.top_k)

    def forward(self, x):
        # x: (batch, seq, hidden)
        B, T, C = x.shape
        x_flat = x.view(-1, C)  # (B*T, C)

        topk_indices, weights, aux_loss = self.gating(x_flat)  # (B*T, top_k), (B*T, top_k), scalar
        #print("Top-k expert indices:", topk_indices[0:5].tolist())  # For 5 tokens
        output = torch.zeros_like(x_flat)

        for i in range(self.top_k):
            expert_ids = topk_indices[:, i]  # (B*T,)
            mask = (expert_ids[:, None] == torch.arange(self.num_experts).to(x.device)[None, :])  # (B*T, num_experts)

            for e in range(self.num_experts):
                idx = mask[:, e].nonzero(as_tuple=True)[0]
                if idx.numel() == 0:
                    continue
                x_e = x_flat[idx]
                y_e = self.experts[e](x_e)
                output[idx] += weights[idx, i].unsqueeze(-1) * y_e

        # Apply shared expert (optional)
        output += self.shared_expert(x_flat) * 0.05  # weak contribution

        return output.view(B, T, C), aux_loss
