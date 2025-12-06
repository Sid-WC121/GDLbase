"""
EnhancedTCNGNN: Spatiotemporal model combining TCN and GNN for wind speed postprocessing.

This model uses dilated causal convolutions combined with graph neural networks
to capture both temporal and spatial dependencies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from tsl.nn.layers import GatedGraphNetwork, BatchNorm
import sys
from inspect import getmembers, isclass
from abc import ABC, abstractmethod
from typing import Literal


class SoftplusWithEps(nn.Module):
    def __init__(self, eps=1e-5):
        super().__init__()
        self.softplus = nn.Softplus()
        self.eps = eps

    def forward(self, x):
        return self.softplus(x) + self.eps


class DistributionLayer(nn.Module, ABC):
    def __init__(self, input_size):
        super().__init__()

        self.distribution = getattr(torch.distributions, self.name)

        self.encoder = nn.Linear(input_size, self.num_parameters)

    @property
    @abstractmethod
    def num_parameters(self):
        pass

    @property
    @abstractmethod
    def name(self):
        pass

    @abstractmethod
    def process_params(self, x):
        pass


    def forward(self, x, return_type: Literal['samples', 'distribution']='distribution', reparametrized=True, num_samples=1):
        params = self.encoder(x)
        distribution = self.process_params(params)
        if return_type == 'distribution':
            return distribution
        return distribution.rsample((num_samples,)) if reparametrized else distribution.sample((num_samples,))


class LogNormalLayer(DistributionLayer):
    _name = 'LogNormal'
    def __init__(self, input_size):
        super(LogNormalLayer, self).__init__(input_size=input_size)
        self.get_positive_std = SoftplusWithEps()

    @property
    def name(self):
        return self._name

    @property
    def num_parameters(self):
        return 2

    def process_params(self, x):
        new_moments = x.clone()
        new_moments[...,1] = self.get_positive_std(x[...,1])

        log_normal_dist = self.distribution(new_moments[...,0:1], new_moments[...,1:2])
        return log_normal_dist


class NormalLayer(DistributionLayer):
    _name = 'Normal'
    def __init__(self, input_size):
        super(NormalLayer, self).__init__(input_size=input_size)
        self.get_positive_std = SoftplusWithEps()

    @property
    def name(self):
        return self._name

    @property
    def num_parameters(self):
        return 2

    def process_params(self, x):
        new_moments = x.clone()
        new_moments[...,1] = self.get_positive_std(x[...,1])

        normal_dist = self.distribution(new_moments[...,0:1], new_moments[...,1:2])
        return normal_dist


prob_layers = [obj[1] for obj in getmembers(sys.modules[__name__], isclass) if issubclass(obj[1], DistributionLayer) and obj[0] != 'DistributionLayer']
dist_to_layer = {
    l._name: l for l in prob_layers
}


class CausalConv1d(nn.Conv1d):
    """Causal convolution with padding=(kernel_size−1)*dilation on the left."""
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, **kwargs):
        super().__init__(in_channels, out_channels,
                         kernel_size=kernel_size,
                         padding=0,
                         dilation=dilation,
                         **kwargs)
        self._padding = (kernel_size - 1) * dilation

    def forward(self, x):
        # pad only on the left
        x = F.pad(x, (self._padding, 0))
        return super().forward(x)


class EnhancedTCNGNN(nn.Module):
    """
    Enhanced TCN and GNN spatiotemporal backbone.

    This model begins by learning a distinct embedding for each weather station and for each
    forecast horizon, which are added to the initial input projections. By giving the network
    explicit station and time step embeddings it can learn location specific biases (e.g. alpine
    versus lowland) and dynamically adjust its treatment of near term versus long term lead
    times across the full 96 hour window.

    In each dilated TCN layer we follow the causal convolution with BatchNorm and a ReLU,
    then fuse its output via a residual connection. Between every TCN block and the GNN
    message passing we reshape via einops so the graph sees a clean [B, T, N, C] tensor.
    After stacking these TCN and GNN blocks we apply a temporal LayerNorm and full
    multi head self attention along the time axis. This combination stabilizes training,
    allows arbitrarily deep receptive fields, and via attention lets the model reweight
    past and future time steps beyond fixed dilation patterns.

    To prevent over reliance on deep representations we compute a learned sigmoid gate
    that interpolates between the self attended features and a linear skip projection of
    the raw inputs. Finally we reshape back to [B, T, N, C] and apply a second
    multi head attention across the station dimension, discovering non local spatial
    dependencies that a fixed distance based graph might miss.
    """
    def __init__(
        self,
        input_size: int,
        hidden_channels: int,
        output_dist: str,
        n_stations: int,
        num_layers: int = 4,
        kernel_size: int = 3,
        dropout_p: float = 0.2,
        causal_conv: bool = True,
        attn_heads: int = 4,
        station_heads: int = 2,
        max_lead: int = 96,
    ):
        super().__init__()
        
        # embeddings
        self.station_emb = nn.Embedding(n_stations, hidden_channels)
        self.horizon_emb = nn.Embedding(max_lead + 1, hidden_channels)

        # initial encoder
        self.input_proj = nn.Linear(input_size, hidden_channels)

        # einops helpers
        self.to_tcn    = Rearrange('b t n c -> (b n) c t', n=n_stations)
        self.from_tcn  = Rearrange('(b n) c t -> (b n) t c', n=n_stations)
        self.unflatten = Rearrange('(b n) t c -> b t n c', n=n_stations)

        self.tcn_layers  = nn.ModuleList()
        self.norm_layers = nn.ModuleList()
        self.gnn_layers  = nn.ModuleList()
        for l in range(num_layers):
            in_ch  = hidden_channels
            out_ch = hidden_channels
            conv = (CausalConv1d(in_ch, out_ch, kernel_size, dilation=2**l)
                    if causal_conv
                    else nn.Conv1d(in_ch, out_ch, kernel_size,
                                   padding=(kernel_size-1)//2,
                                   dilation=2**l))
            self.tcn_layers.append(conv)
            self.norm_layers.append(nn.BatchNorm1d(out_ch))
            self.gnn_layers.append(GatedGraphNetwork(input_size=out_ch,
                                                     output_size=out_ch))

        self.temporal_ln   = nn.LayerNorm(hidden_channels)
        self.temporal_attn = nn.MultiheadAttention(hidden_channels,
                                                   num_heads=attn_heads,
                                                   batch_first=True)

        self.gate      = nn.Linear(hidden_channels, hidden_channels)
        self.skip_proj = nn.Linear(input_size, hidden_channels)

        self.station_ln   = nn.LayerNorm(hidden_channels)
        self.station_attn = nn.MultiheadAttention(hidden_channels,
                                                  num_heads=station_heads,
                                                  batch_first=True)

        # output head
        self.output_distr = dist_to_layer[output_dist](input_size=hidden_channels)

    def forward(self, x, edge_index):
        B, T, N, C = x.shape

        h = self.to_tcn(x)

        ids      = repeat(torch.arange(N, device=x.device),
                          'n -> b n', b=B)
        ids      = rearrange(ids, 'b n -> (b n)')
        stat_emb = self.station_emb(ids)
        stat_emb = stat_emb.unsqueeze(-1).expand(-1, -1, T)


        h_proj = self.input_proj(rearrange(h, 'bn f t -> bn t f'))
        h = rearrange(h_proj, 'bn t h -> bn h t')
        h = h + stat_emb

        skips = []
        for tcn, bn, gnn in zip(self.tcn_layers,
                                self.norm_layers,
                                self.gnn_layers):
            # TCN
            res = h
            h   = tcn(h)
            h   = bn(h)
            h   = F.relu(h)
            h   = h + res
            skips.append(h)

            h_seq = self.unflatten(self.from_tcn(h))
            # GNN
            h_seq = gnn(h_seq, edge_index)
            h = self.to_tcn(h_seq)

        h = sum(skips)
        h = self.unflatten(self.from_tcn(h))

        h = rearrange(h, 'b t n h -> (b n) t h')
        h = self.temporal_ln(h)
        attn_out, _ = self.temporal_attn(h, h, h)
        h = h + attn_out

        raw  = rearrange(x, 'b t n f -> (b n) t f')
        skip = self.skip_proj(raw)
        gate = torch.sigmoid(self.gate(h))
        h    = gate * h + (1 - gate) * skip

        steps = repeat(torch.arange(T, device=x.device),
                       't -> (b n) t', b=B, n=N)
        h = h + self.horizon_emb(steps)

        h2 = rearrange(h, '(b n) t h -> (b t) n h', b=B, n=N)
        h2 = self.station_ln(h2)
        stat_out, _ = self.station_attn(h2, h2, h2)
        stat_out = rearrange(stat_out, '(b t) n h -> b t n h', b=B, t=T)

        h = rearrange(h, '(b n) t h -> b t n h', b=B, n=N)
        h = h + stat_out

        return self.output_distr(h)
