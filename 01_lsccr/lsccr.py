import math

import torch
from torch import nn


class LSCCRRelevanceHead(nn.Module):
    """Predict next-decision landmark relevance with detached GridMM inputs."""

    def __init__(self, hidden_size, rel_dim):
        super().__init__()
        self.rel_dim = rel_dim
        self.query_proj = nn.Linear(hidden_size * 2, rel_dim)
        self.token_proj = nn.Linear(hidden_size, rel_dim)

    def forward(
        self,
        panorama_summary,
        navigation_state,
        instruction_tokens,
        semantic_token_mask,
    ):
        state = torch.cat(
            [panorama_summary.detach(), navigation_state.detach()], dim=-1
        )
        query = self.query_proj(state)
        keys = self.token_proj(instruction_tokens.detach())
        logits = torch.einsum('bd,bld->bl', query, keys)
        logits = logits / math.sqrt(float(self.rel_dim))
        probs = torch.sigmoid(logits)
        probs = probs.masked_fill(semantic_token_mask.logical_not(), 0.0)
        return logits, probs


def lsccr_dynamic_cell_read(
    compatibility,
    projected_values,
    base_scores,
    base_memory,
    semantic_token_mask,
    relevance_probs,
    tau_a,
    lambda_e,
    rho,
    occupancy=True,
    semantic_mask_nonempty=None,
    lifecycle_weights=None,
):
    """Apply the bounded LSCCR residual while preserving ``base_memory``."""

    diagnostics = {
        'd': base_scores.detach().new_zeros(base_scores.shape),
        'd_e6': base_scores.detach().new_zeros(base_scores.shape),
        'a_base': base_scores.detach(),
        'a_dyn': base_scores.detach(),
    }
    occupied = bool(occupancy.item()) if torch.is_tensor(occupancy) else bool(occupancy)
    if semantic_mask_nonempty is None:
        semantic_mask_nonempty = bool(semantic_token_mask.any().item())
    if (
        not occupied
        or lambda_e == 0.0
        or rho == 0.0
        or not semantic_mask_nonempty
    ):
        return base_memory, diagnostics

    token_mask = semantic_token_mask.to(
        device=compatibility.device, dtype=torch.bool
    )
    conditioned = compatibility.detach() / tau_a
    finite_floor = torch.finfo(conditioned.dtype).min
    conditioned = conditioned.masked_fill(
        token_mask.unsqueeze(0).logical_not(), finite_floor
    )
    token_weights = torch.softmax(conditioned, dim=-1)
    token_weights = token_weights * token_mask.to(token_weights.dtype).unsqueeze(0)
    token_weights = token_weights / token_weights.sum(
        dim=-1, keepdim=True
    ).clamp_min(torch.finfo(token_weights.dtype).eps)

    e6_d = (
        token_weights
        * relevance_probs.detach().to(token_weights.dtype).unsqueeze(0)
    ).sum(dim=-1)
    e6_d = e6_d.clamp(0.0, 1.0)
    effective_relevance = relevance_probs.detach().to(token_weights.dtype)
    if lifecycle_weights is not None:
        lifecycle_weights = lifecycle_weights.detach().to(
            device=token_weights.device, dtype=token_weights.dtype
        )
        if not torch.isfinite(lifecycle_weights).all():
            raise FloatingPointError('non-finite StateTrack lifecycle weights')
        if (lifecycle_weights < 0.0).any() or (lifecycle_weights > 1.0).any():
            raise ValueError('StateTrack lifecycle weights must be in [0, 1]')
        effective_relevance = effective_relevance * lifecycle_weights
    d = (token_weights * effective_relevance.unsqueeze(0)).sum(dim=-1)
    d = d.clamp(0.0, 1.0)
    dynamic_scores = base_scores.detach() + lambda_e * d
    dynamic_weights = torch.softmax(dynamic_scores, dim=0)
    dynamic_memory = (
        projected_values * dynamic_weights.unsqueeze(-1)
    ).sum(dim=0)
    final_memory = base_memory + rho * (dynamic_memory - base_memory)

    diagnostics = {
        'd': d,
        'd_e6': e6_d,
        'a_base': base_scores.detach(),
        'a_dyn': dynamic_scores,
    }
    return final_memory, diagnostics


def semantic_token_mask(observations, sequence_length, device):
    """Exclude the leading token, final non-padding token, and padding."""
    masks = []
    for observation in observations:
        tokens = [int(token) for token in observation["instr_encoding"][:sequence_length]]
        nonpadding = [position for position, token in enumerate(tokens) if token != 0]
        mask = [False] * sequence_length
        if len(nonpadding) >= 2 and nonpadding[0] == 0:
            for position in nonpadding[1:-1]:
                mask[position] = True
        masks.append(mask)
    return torch.tensor(masks, dtype=torch.bool, device=device)
