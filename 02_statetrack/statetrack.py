import math

import torch
from torch import nn


class StateTrackHead(nn.Module):
    """Token-wise Future/Active/Done posterior and confidence-weighted retention."""

    def __init__(self, hidden_size, state_dim, beta_f, eps, layer_norm=nn.LayerNorm):
        super().__init__()
        self.state_dim = state_dim
        self.beta_f = float(beta_f)
        self.eps = float(eps)
        self.token_proj = nn.Linear(hidden_size, state_dim)
        self.context_proj = nn.Linear(hidden_size * 2, state_dim)
        self.relevance_proj = nn.Linear(1, state_dim)
        self.emission = nn.Sequential(
            nn.Linear(state_dim, state_dim),
            nn.GELU(),
            layer_norm(state_dim, eps=1e-12),
            nn.Linear(state_dim, 3),
        )
        self.transition_gates = nn.Sequential(
            nn.Linear(state_dim, state_dim),
            nn.GELU(),
            layer_norm(state_dim, eps=1e-12),
            nn.Linear(state_dim, 2),
        )

    def forward(
        self,
        panorama_summary,
        navigation_state,
        instruction_tokens,
        relevance_probs,
        semantic_token_mask,
        previous_belief,
        gamma,
    ):
        if not 0.0 <= float(gamma) <= 1.0:
            raise ValueError('StateTrack gamma must be in [0, 1]')
        if previous_belief.shape[-1] != 3:
            raise ValueError('StateTrack belief must have three state channels')

        # State filtering remains FP32 even under mixed-precision navigation.
        context = torch.cat(
            [panorama_summary.detach().float(), navigation_state.detach().float()],
            dim=-1,
        )
        token_features = self.token_proj(instruction_tokens.detach().float())
        context_features = self.context_proj(context).unsqueeze(1)
        relevance_features = self.relevance_proj(
            relevance_probs.detach().float().unsqueeze(-1)
        )
        features = torch.tanh(token_features + context_features + relevance_features)
        emission_logits = self.emission(features)
        gates = torch.sigmoid(self.transition_gates(features))
        gate_fa, gate_ad = gates.unbind(dim=-1)

        previous = previous_belief.detach().float()
        previous = previous / previous.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        transition = previous.new_zeros(
            previous.shape[0], previous.shape[1], 3, 3
        )
        transition[..., 0, 0] = 1.0 - gate_fa
        transition[..., 0, 1] = gate_fa
        transition[..., 1, 1] = 1.0 - gate_ad
        transition[..., 1, 2] = gate_ad
        transition[..., 2, 2] = 1.0
        prior = torch.matmul(previous.unsqueeze(-2), transition).squeeze(-2)
        posterior_logits = torch.log(prior.clamp_min(self.eps)) + emission_logits
        posterior = torch.softmax(posterior_logits, dim=-1)

        semantic_mask = semantic_token_mask.to(
            device=posterior.device, dtype=torch.bool
        )
        posterior = torch.where(
            semantic_mask.unsqueeze(-1), posterior, previous
        )
        posterior_logits = torch.where(
            semantic_mask.unsqueeze(-1),
            posterior_logits,
            torch.zeros_like(posterior_logits),
        )

        entropy = -(
            posterior * torch.log(posterior.clamp_min(self.eps))
        ).sum(dim=-1) / math.log(3.0)
        confidence = (1.0 - entropy).clamp(0.0, 1.0)
        p_future = posterior[..., 0]
        p_active = posterior[..., 1]
        lifecycle_weight = 1.0 - float(gamma) * confidence * (
            1.0 - (p_active + self.beta_f * p_future)
        )
        lifecycle_weight = lifecycle_weight.clamp(0.0, 1.0)
        confidence = torch.where(semantic_mask, confidence, torch.zeros_like(confidence))
        lifecycle_weight = torch.where(
            semantic_mask, lifecycle_weight, torch.ones_like(lifecycle_weight)
        )

        for value, name in [
            (posterior, 'posterior'),
            (confidence, 'confidence'),
            (lifecycle_weight, 'lifecycle_weight'),
        ]:
            if not torch.isfinite(value).all():
                raise FloatingPointError('non-finite StateTrack %s' % name)
        if (lifecycle_weight < 0.0).any() or (lifecycle_weight > 1.0).any():
            raise FloatingPointError('StateTrack lifecycle_weight left [0, 1]')

        return {
            'posterior_logits': posterior_logits,
            'posterior': posterior,
            'confidence': confidence,
            'lifecycle_weight': lifecycle_weight,
            'gate_fa': gate_fa,
            'gate_ad': gate_ad,
        }
