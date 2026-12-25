import math

import torch
from torch import nn
from torch.nn import functional as F

from .vf_cspi import VFCSPIMamba


HIDDEN_SIZE = 768
TRAINING_ITERATIONS = 200_000
VF_CSPI_DEPTH = 2
GOAL_CONTEXT_TOKENS = 5
GCP_ALPHA, GCP_BETA, GCP_MU = 0.3, 0.5, 0.3
HCSR_GAMMA, HCSR_DISPERSION = 0.9, 0.1
HCSR_HIER_MAX, HCSR_TERM_MAX = 0.05, 0.02


class GoalContextPrior(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.heads = 4
        self.head_width = width // self.heads
        self.relevance = nn.Sequential(
            nn.Linear(width, width // 2), nn.ReLU(), nn.Linear(width // 2, 1), nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)

    def forward(self, visual, language, language_mask):
        batch, steps, width = visual.shape
        language_lengths = language_mask.sum(dim=1, keepdim=True)
        positions = torch.arange(language.size(1), device=language.device)
        goal_mask = language_mask & (positions >= language_lengths - GOAL_CONTEXT_TOKENS)
        goal = (language * goal_mask.unsqueeze(-1)).sum(dim=1) / goal_mask.sum(dim=1, keepdim=True)

        reference = language.detach()
        similarity = F.cosine_similarity(reference, goal.unsqueeze(1), dim=-1)
        prior = (self.relevance(reference).squeeze(-1) + GCP_MU * similarity).clamp(0, 1)
        query = self.query(self.norm(visual)).unflatten(-1, (self.heads, self.head_width)).transpose(1, 2)
        key = self.key(reference).unflatten(-1, (self.heads, self.head_width)).transpose(1, 2)
        value = self.value(reference).unflatten(-1, (self.heads, self.head_width)).transpose(1, 2)
        affinity = (query @ key.transpose(-1, -2)) / math.sqrt(self.head_width)
        logits = affinity + GCP_BETA * prior[:, None, None, :]
        weights = logits.masked_fill(~language_mask[:, None, None, :], -torch.inf).softmax(dim=-1)
        retrieval = (weights @ value).transpose(1, 2).reshape(batch, steps, width)
        return visual + GCP_ALPHA * self.output(retrieval)


class SharedTaskSemanticReferencing(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.history_norm = nn.LayerNorm(width)
        self.language_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 8, batch_first=True)
        self.gate = nn.Linear(2 * width, width)
        self.output_norm = nn.LayerNorm(width)

    def forward(self, history, reference, language_mask):
        keys = self.language_norm(reference)
        retrieval, _ = self.attention(
            self.history_norm(history), keys, keys, key_padding_mask=~language_mask, need_weights=False,
        )
        gate = self.gate(torch.cat((history, retrieval), dim=-1)).sigmoid()
        return self.output_norm(history + gate * retrieval)


def hierarchical_loss(main, reference, valid, lengths):
    main_mean = (main * valid).sum(dim=1) / lengths
    ref_mean = (reference * valid).sum(dim=1) / lengths
    loss = 1 - F.cosine_similarity(main_mean, ref_mean, dim=-1).mean()
    batch = main.size(0)
    if batch > 1:
        unit = F.normalize(main_mean, dim=-1)
        similarity = unit @ unit.T
        dispersion = (similarity.sum() - similarity.diagonal().sum()) / (batch * (batch - 1))
        loss = loss + HCSR_DISPERSION * dispersion
    return loss


def hcsr_schedule(iteration):
    progress = iteration / TRAINING_ITERATIONS
    if progress < 0.02:
        return progress / 0.02
    if progress < 0.27:
        return 1.0
    remaining = max(0.0, (1.0 - progress) / 0.73)
    return 0.05 + 0.95 * remaining ** 2


class NavigationState(nn.Module):
    def __init__(self):
        super().__init__()
        self.goal_context = GoalContextPrior(HIDDEN_SIZE)
        self.visual_stsr = SharedTaskSemanticReferencing(HIDDEN_SIZE)
        self.heading_stsr = SharedTaskSemanticReferencing(HIDDEN_SIZE)
        self.blocks = nn.ModuleList(VFCSPIMamba(HIDDEN_SIZE) for _ in range(VF_CSPI_DEPTH))

    def forward(self, language, language_mask, visual, heading, iteration=0):
        batch, max_language, width = language.shape
        steps = visual.size(1)
        language_lengths = language_mask.sum(dim=1, keepdim=True)
        lengths = language_lengths + steps
        positions = torch.arange(max_language + steps, device=language.device)
        valid = (positions < lengths).unsqueeze(-1)
        history_indices = max_language + (positions - language_lengths).clamp(min=0, max=steps - 1)
        packed_indices = torch.where(positions < language_lengths, positions, history_indices)
        packed_indices = packed_indices.unsqueeze(-1).expand(-1, -1, width)

        visual = self.goal_context(visual, language, language_mask)
        detached_language = language.detach()
        visual_calibrated = self.visual_stsr(visual, detached_language, language_mask)
        heading_calibrated = self.heading_stsr(heading, detached_language, language_mask)

        def prepend_language(prefix, history):
            return torch.cat((prefix, history), dim=1).gather(1, packed_indices).masked_fill(~valid, 0)

        visual_main = prepend_language(language, visual_calibrated)
        heading_main = prepend_language(language, heading_calibrated)
        if self.training:
            hierarchical = visual_main.new_zeros(())
            with torch.no_grad():
                visual_ref = prepend_language(detached_language, visual)
                heading_ref = prepend_language(detached_language, heading)

        for depth, block in enumerate(self.blocks):
            visual_main, heading_main = block(visual_main, heading_main)
            if self.training:
                with torch.no_grad():
                    visual_ref, heading_ref = block(visual_ref, heading_ref)
                visual_loss = hierarchical_loss(visual_main, visual_ref, valid, lengths)
                heading_loss = hierarchical_loss(heading_main, heading_ref, valid, lengths)
                hierarchical = hierarchical + HCSR_GAMMA ** (VF_CSPI_DEPTH - depth - 1) * (
                    visual_loss + heading_loss
                )

        rows = torch.arange(batch, device=language.device)
        terminal = lengths.squeeze(1) - 1
        visual_state = visual_main[rows, terminal]
        heading_state = heading_main[rows, terminal]
        hcsr = None
        if self.training:
            terminal_loss = F.mse_loss(visual_state, heading_state.detach())
            hcsr = hcsr_schedule(iteration) * (
                HCSR_HIER_MAX * hierarchical / VF_CSPI_DEPTH + HCSR_TERM_MAX * terminal_loss
            )
        return visual_state, heading_state, hcsr
