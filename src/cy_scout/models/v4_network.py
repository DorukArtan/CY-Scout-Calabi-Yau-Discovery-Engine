from __future__ import annotations

import torch
from torch import nn


def masked_mean_max(
    values: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask_float = mask.unsqueeze(-1).to(values.dtype)
    mean = (values * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp_min(1.0)
    masked = values.masked_fill(~mask.unsqueeze(-1), torch.finfo(values.dtype).min)
    maximum = masked.max(dim=1).values
    return mean, maximum


class EdgeAwareMessageRound(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.row_update = nn.Sequential(
            nn.Linear(2 * width, width), nn.GELU(), nn.Dropout(dropout)
        )
        self.col_update = nn.Sequential(
            nn.Linear(2 * width, width), nn.GELU(), nn.Dropout(dropout)
        )
        self.row_norm = nn.LayerNorm(width)
        self.col_norm = nn.LayerNorm(width)

    def forward(
        self,
        row_state: torch.Tensor,
        col_state: torch.Tensor,
        edge_state: torch.Tensor,
        normalized_matrix: torch.Tensor,
        row_mask: torch.Tensor,
        col_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        edge_weight = normalized_matrix.unsqueeze(-1)
        row_message = (
            edge_weight * (col_state.unsqueeze(1) + edge_state)
        ).sum(dim=2)
        col_message = (
            edge_weight * (row_state.unsqueeze(2) + edge_state)
        ).sum(dim=1)
        next_rows = self.row_norm(
            row_state + self.row_update(torch.cat([row_state, row_message], dim=-1))
        )
        next_cols = self.col_norm(
            col_state + self.col_update(torch.cat([col_state, col_message], dim=-1))
        )
        return (
            next_rows * row_mask.unsqueeze(-1),
            next_cols * col_mask.unsqueeze(-1),
        )


class BipartiteCICYNetV4(nn.Module):
    def __init__(
        self,
        *,
        hidden_width: int,
        message_rounds: int,
        dropout: float,
        max_degree: int,
        h11_class_count: int,
        h21_class_count: int,
    ) -> None:
        super().__init__()
        self.row_input = nn.Sequential(
            nn.Linear(5, hidden_width), nn.LayerNorm(hidden_width), nn.GELU()
        )
        self.col_input = nn.Sequential(
            nn.Linear(5, hidden_width), nn.LayerNorm(hidden_width), nn.GELU()
        )
        self.edge_embedding = nn.Embedding(max_degree + 1, hidden_width)
        self.rounds = nn.ModuleList(
            EdgeAwareMessageRound(hidden_width, dropout)
            for _ in range(message_rounds)
        )
        self.embedding_head = nn.Sequential(
            nn.Linear(4 * hidden_width, hidden_width),
            nn.LayerNorm(hidden_width),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.h11_head = nn.Linear(hidden_width, h11_class_count)
        self.h21_class_head = nn.Linear(hidden_width, h21_class_count)
        self.h21_ordinal_head = nn.Linear(hidden_width, h21_class_count - 1)
        self.h21_regression_head = nn.Linear(hidden_width, 1)
        self.max_degree = max_degree

    def forward(
        self,
        matrices: torch.Tensor,
        row_mask: torch.Tensor,
        col_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        row_sum = matrices.sum(dim=2)
        col_sum = matrices.sum(dim=1)
        row_nonzero = (matrices > 0).sum(dim=2).to(matrices.dtype)
        col_nonzero = (matrices > 0).sum(dim=1).to(matrices.dtype)
        row_l2 = matrices.square().sum(dim=2).sqrt()
        col_l2 = matrices.square().sum(dim=1).sqrt()
        row_max = matrices.max(dim=2).values
        col_max = matrices.max(dim=1).values
        row_average = row_sum / row_nonzero.clamp_min(1.0)
        col_average = col_sum / col_nonzero.clamp_min(1.0)
        row_features = torch.log1p(
            torch.stack([row_sum, row_nonzero, row_l2, row_max, row_average], dim=-1)
        )
        col_features = torch.log1p(
            torch.stack([col_sum, col_nonzero, col_l2, col_max, col_average], dim=-1)
        )
        row_state = self.row_input(row_features) * row_mask.unsqueeze(-1)
        col_state = self.col_input(col_features) * col_mask.unsqueeze(-1)

        degree_indices = matrices.round().long().clamp(min=0, max=self.max_degree)
        edge_state = self.edge_embedding(degree_indices)
        edge_state = edge_state * (matrices > 0).unsqueeze(-1)
        denominator = torch.sqrt(
            row_sum.unsqueeze(2).clamp_min(1e-8)
            * col_sum.unsqueeze(1).clamp_min(1e-8)
        )
        normalized = matrices / denominator
        normalized = normalized * row_mask.unsqueeze(2) * col_mask.unsqueeze(1)

        for message_round in self.rounds:
            row_state, col_state = message_round(
                row_state,
                col_state,
                edge_state,
                normalized,
                row_mask,
                col_mask,
            )

        row_mean, row_max_pool = masked_mean_max(row_state, row_mask)
        col_mean, col_max_pool = masked_mean_max(col_state, col_mask)
        embedding = self.embedding_head(
            torch.cat([row_mean, row_max_pool, col_mean, col_max_pool], dim=-1)
        )
        return (
            self.h11_head(embedding),
            self.h21_class_head(embedding),
            self.h21_ordinal_head(embedding),
            torch.sigmoid(self.h21_regression_head(embedding)).squeeze(-1),
            embedding,
        )
