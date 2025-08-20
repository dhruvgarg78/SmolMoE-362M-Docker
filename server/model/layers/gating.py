import torch
import torch.nn as nn
import torch.nn.functional as F

class Top2Gating(nn.Module):
    def __init__(self, hidden_size, num_experts, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)

    def forward(self, x):
        # x: (batch * seq, hidden)
        gate_scores = self.gate(x)  # (tokens, num_experts)
        scores = F.softmax(gate_scores, dim=-1)

        topk_scores, topk_indices = torch.topk(scores, self.top_k, dim=-1)  # (tokens, top_k)
        mask = F.one_hot(topk_indices, num_classes=self.num_experts).sum(dim=1).bool()  # (tokens, num_experts)

        dispatch_mask = mask.float()  # (tokens, num_experts)
        dispatch_weights = topk_scores / (topk_scores.sum(dim=-1, keepdim=True) + 1e-9)  # normalized

        aux_loss = ((scores.mean(dim=0) ** 2).sum()) * self.num_experts  # load balancing loss

        return topk_indices, dispatch_weights, aux_loss
