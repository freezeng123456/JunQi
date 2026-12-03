"""Marginal hidden-piece classifier. Only canonical observer facts enter forward."""
import torch
from torch import nn

from junqi_core.observation import CHANNEL_LAYOUT as CH, OBS_CHANNELS
from junqi_core.identity import NUM_TRACKED_TYPES
from junqi_rl.networks.ataraxos_block import AtaraxosBlock


def unknown_cells(cells):
    occupied = (cells[..., CH["dark_teammate"]] + cells[..., CH["piece_left_side_enemy"]]
                + cells[..., CH["piece_right_side_enemy"]]).squeeze(-1)
    known = sum(cells[..., CH[name]].sum(-1) for name in
                ("prob_teammate", "belief_left_side", "belief_right_side"))
    return (occupied > 0) & (known == 0)


class PublicMarginal(nn.Module):
    def __init__(self, n_cells, width=64):
        super().__init__()
        self.embed = nn.Linear(OBS_CHANNELS, width)
        self.position = nn.Parameter(torch.empty(n_cells, width))
        nn.init.normal_(self.position, std=0.02)
        self.context = AtaraxosBlock(width, 4, 2, 0.0)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, NUM_TRACKED_TYPES))

    def forward(self, cells):
        return self.output(self.context(self.embed(cells) + self.position))
