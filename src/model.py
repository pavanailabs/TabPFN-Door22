"""nanoTabPFN: a transformer over the cells of a table.

Architecture from github.com/automl/nanoTabPFN (Apache-2.0, Pfefferle et al. 2025). Width, heads
and label code (+1 and -1 for the two known kinds, 0 for "please predict") are those of the larger
model in the Prior Labs lesson, with three layers instead of four. The only addition is a third
output, "neither".
"""

import torch
import torch.nn.functional as F
from torch import nn


class Layer(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.across_columns = nn.MultiheadAttention(width, heads, batch_first=True)
        self.across_rows = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(width) for _ in range(3))

    def forward(self, cells, labelled):
        tables, rows, columns, width = cells.shape
        # within a row: every cell looks at the other cells of its row
        h = cells.reshape(tables * rows, columns, width)
        h = self.norm1(h + self.across_columns(h, h, h, need_weights=False)[0])
        # within a column: every cell looks at the labelled rows, never at the other new rows
        h = h.reshape(tables, rows, columns, width).transpose(1, 2).reshape(tables * columns, rows, width)
        known = h[:, :labelled]
        h = self.norm2(h + self.across_rows(h, known, known, need_weights=False)[0])
        h = h.reshape(tables, columns, rows, width).transpose(1, 2)
        return self.norm3(h + self.mlp(h))


class NanoTabPFN(nn.Module):
    def __init__(self, width=96, layers=3, heads=4, answers=3, standardize=True):
        super().__init__()
        self.standardize = standardize
        self.embed_x = nn.Linear(1, width)
        self.embed_y = nn.Linear(1, width)
        self.layers = nn.ModuleList(Layer(width, heads) for _ in range(layers))
        self.decoder = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, answers))

    def forward(self, x, y):
        """x: (tables, rows, columns), labelled rows first. y: (tables, labelled), 0 or 1.
        Returns logits (tables, new rows, answers)."""
        labelled = y.shape[1]
        if self.standardize:
            mean = x[:, :labelled].mean(1, keepdim=True)
            std = x[:, :labelled].std(1, keepdim=True)
            x = ((x - mean) / (std + 1e-8)).clip(-100, 100)
        code = F.pad(2.0 * y - 1.0, (0, x.shape[1] - labelled))
        cells = torch.cat([self.embed_x(x.unsqueeze(-1)), self.embed_y(code.unsqueeze(-1)).unsqueeze(2)], 2)
        for layer in self.layers:
            cells = layer(cells, labelled)
        return self.decoder(cells[:, labelled:, -1])
