"""Слои message passing для ДЗ 1.

Оба слоя собраны через scatter: сообщение считается на ребре,
затем складывается в вершину-получатель (вторая строка edge_index).
"""

import torch
from torch import nn
from torch_geometric.utils import add_remaining_self_loops, scatter


class MyGCNConv(nn.Module):
    """GCN (Kipf & Welling): петли, симметричная нормировка, одна матрица W.

    h'_v = W * sum_{u in N(v) ∪ {v}} h_u / sqrt(d_u * d_v)

    Степени считаются после добавления недостающих петель.
    По умолчанию bias выключен: так слой совпадает с GCNConv(bias=False).
    """

    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.lin = nn.Linear(in_channels, out_channels, bias=bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        # петли до степеней: вершина должна получить и своё сообщение
        edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=num_nodes)
        row, col = edge_index[0], edge_index[1]  # col - получатель

        ones = torch.ones(col.numel(), device=x.device, dtype=x.dtype)
        deg = scatter(ones, col, dim=0, dim_size=num_nodes, reduce="sum")
        deg = deg.clamp(min=1)
        deg_inv_sqrt = deg.pow(-0.5)

        h = self.lin(x)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        msg = h[row] * norm.unsqueeze(-1)
        return scatter(msg, col, dim=0, dim_size=num_nodes, reduce="sum")


class MySAGEConv(nn.Module):
    """GraphSAGE, mean-агрегатор: соседи без петель, свой вектор - отдельной матрицей.

    h'_v = W_self x_v + W_neigh * mean_{u in N(v)} x_u

    У вершины без соседей среднее соседей нулевое. При bias=True смещение
    есть только у W_neigh, как у SAGEConv в PyG.
    """

    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.lin_neigh = nn.Linear(in_channels, out_channels, bias=bias)
        self.lin_self = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        # петель нет; у вершины без соседей среднее нулевое
        if edge_index.numel() == 0:
            mean = torch.zeros_like(x)
        else:
            row, col = edge_index[0], edge_index[1]
            ones = torch.ones(col.numel(), device=x.device, dtype=x.dtype)
            deg = scatter(ones, col, dim=0, dim_size=num_nodes, reduce="sum")
            summed = scatter(x[row], col, dim=0, dim_size=num_nodes, reduce="sum")
            mean = summed / deg.clamp(min=1).unsqueeze(-1)
        return self.lin_neigh(mean) + self.lin_self(x)
