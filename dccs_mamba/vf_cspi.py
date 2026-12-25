import math

import torch
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
from torch import nn
from torch.nn import functional as F


class SelectiveScan(nn.Module):
    def __init__(self, channels, step_rank):
        super().__init__()
        self.step_rank = step_rank
        self.state_size = 4
        self.input_proj = nn.Linear(channels, step_rank + 2 * self.state_size, bias=False)
        self.step_proj = nn.Linear(step_rank, channels)
        nn.init.uniform_(self.step_proj.weight, -step_rank ** -0.5, step_rank ** -0.5)
        step = torch.rand(channels).mul_(math.log(100)).add_(math.log(0.001)).exp_()
        with torch.no_grad():
            self.step_proj.bias.copy_(step + torch.log(-torch.expm1(-step)))
        rates = torch.arange(1, self.state_size + 1, dtype=torch.float32).log()
        self.log_rates = nn.Parameter(rates.repeat(channels, 1))
        self.skip = nn.Parameter(torch.ones(channels))

    def project(self, inputs):
        step, write, read = self.input_proj(inputs).split(
            (self.step_rank, self.state_size, self.state_size), dim=-1,
        )
        return F.linear(step, self.step_proj.weight), write, read

    def forward(self, inputs, step, write, read):
        scan = selective_scan_fn if inputs.is_cuda else selective_scan_ref
        result = scan(
            inputs.transpose(1, 2),
            step.transpose(1, 2),
            -self.log_rates.float().exp(),
            write.transpose(1, 2),
            read.transpose(1, 2),
            self.skip.float(),
            delta_bias=self.step_proj.bias.float(),
            delta_softplus=True,
        )
        return result.transpose(1, 2)


def causal_convolution(inputs, convolution):
    channels_first = inputs.transpose(1, 2)
    return F.silu(convolution(F.pad(channels_first, (2, 0)))).transpose(1, 2)


class VFCSPIMamba(nn.Module):
    def __init__(self, width):
        super().__init__()
        inner = 2 * width
        step_rank = math.ceil(width / 16)

        self.visual_input = nn.Linear(width, inner, bias=False)
        self.heading_input = nn.Linear(width, inner, bias=False)
        self.input_conv = nn.Conv1d(inner, inner, 3, groups=inner)
        self.visual_scan = SelectiveScan(inner, step_rank)
        self.heading_scan = SelectiveScan(inner, step_rank)

        self.visual_pair = nn.Sequential(nn.LayerNorm(inner), nn.Linear(inner, inner, bias=False))
        self.heading_pair = nn.Sequential(nn.LayerNorm(inner), nn.Linear(inner, inner, bias=False))
        self.visual_conv = nn.Conv1d(inner, inner, 3, groups=inner)
        self.heading_conv = nn.Conv1d(inner, inner, 3, groups=inner)
        self.paired_scan = SelectiveScan(inner, step_rank)
        self.visual_norm = nn.LayerNorm(inner)
        self.heading_norm = nn.LayerNorm(inner)
        self.output_proj = nn.Linear(inner, width, bias=False)

    def forward(self, visual, heading):
        visual_input = causal_convolution(self.visual_input(visual), self.input_conv)
        heading_input = causal_convolution(self.heading_input(heading), self.input_conv)
        visual_step, visual_write, visual_read = self.visual_scan.project(visual_input)
        heading_step, heading_write, heading_read = self.heading_scan.project(heading_input)
        visual_readout = self.visual_scan(visual_input, visual_step, visual_write, heading_read)
        heading_readout = self.heading_scan(heading_input, heading_step, heading_write, visual_read)

        visual_projection = self.visual_pair(visual_readout)
        heading_projection = self.heading_pair(heading_readout)
        visual_tokens = causal_convolution(visual_projection, self.visual_conv)
        heading_tokens = causal_convolution(heading_projection, self.heading_conv)
        pairs = torch.stack((visual_tokens, heading_tokens), dim=2).flatten(1, 2)
        scanned = self.paired_scan(pairs, *self.paired_scan.project(pairs))

        visual_update = self.visual_norm(scanned[:, 0::2]) * heading_projection
        heading_update = self.heading_norm(scanned[:, 1::2]) * visual_projection
        return visual + self.output_proj(visual_update), heading + self.output_proj(heading_update)
