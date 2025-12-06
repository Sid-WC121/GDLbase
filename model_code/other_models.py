"""
Additional model architectures for wind speed postprocessing.

These models are from earlier prototypes and experiments. They include:
- LayeredGraphRNN: Graph RNN with forward/backward processing
- BiDirectionalSTGNN: Bidirectional spatiotemporal GNN
- MLP: Simple multilayer perceptron baseline
- WaveNet: Graph WaveNet model
- TCN_GNN: Original TCN+GNN prototype
"""

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange
from einops import rearrange
from tsl.nn.layers import GatedGraphNetwork, NodeEmbedding, BatchNorm
from tsl.nn.models import GraphWaveNetModel
from typing import Literal
import sys
from inspect import getmembers, isclass
from abc import ABC, abstractmethod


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


class LayeredGraphRNN(nn.Module):
    def __init__(self, input_size, hidden_size, n_layers=1, dropout_p=0.1, mode: Literal['forwards', 'backwards'] = 'forwards', **kwargs) -> None:
        super().__init__(**kwargs)
        layers_ = []

        self.input_encoder = nn.Linear(input_size, hidden_size)

        for _ in range(n_layers):
            layers_.append(GatedGraphNetwork(input_size=hidden_size*2,
                                             output_size=hidden_size))


        self.mp_layers = torch.nn.ModuleList(layers_)
        self.state_size = hidden_size * n_layers
        self.n_layers = n_layers
        self.mode = mode

    def iterate_layers(self, state, x, edge_index):
        B, N, C = state.shape
        layers_state_list = list(torch.chunk(state, chunks=self.n_layers, dim=-1))

        for layer_idx, mp_layer in enumerate(self.mp_layers):
            # encode via state + x
            layer_state = layers_state_list[layer_idx]
            features = torch.concat([layer_state, x], dim=-1)

            # run gnn layer
            state_out = mp_layer(features, edge_index)

            layers_state_list[layer_idx] = state_out

        return torch.concat(layers_state_list, dim=-1)

    def forward(self, x, edge_index):
        # x: b, t, n, f
        B, T, N, F = x.shape

        # Iterate over time
        states = []
        state = torch.zeros(size=(B, N, self.state_size), dtype=x.dtype, device=x.device)

        range_ = range(T) if self.mode == 'forwards' else range(T-1, -1, -1)

        for t in range_:
            x_ = x[:, t, :, :]
            x_ = self.input_encoder(x_)
            # iterate over the depth
            state_out = self.iterate_layers(state=state, x=x_, edge_index=edge_index)

            state = state_out + state # skip connection in time

            if self.mode == 'forwards':
                states.append(state)
            else:
                states.insert(0, state)


        return torch.stack(states, dim=1)


class BiDirectionalSTGNN(nn.Module):
    def __init__(self, input_size, hidden_size, n_stations, output_dist: str, n_layers=1, dropout_p=0.1, **kwargs) -> None:
        super().__init__(**kwargs)

        self.encoder = nn.Linear(input_size, hidden_size)
        self.station_embeddings = NodeEmbedding(n_stations, hidden_size)
        self.forward_model = LayeredGraphRNN(input_size=hidden_size, hidden_size=hidden_size, n_layers=n_layers, mode='forwards', dropout_p=dropout_p)
        self.backward_model = LayeredGraphRNN(input_size=hidden_size, hidden_size=hidden_size, n_layers=n_layers, mode='backwards', dropout_p=dropout_p)

        self.output_distr = dist_to_layer[output_dist](input_size=hidden_size)

        self.skip_conn = nn.Linear(input_size, 2*hidden_size*n_layers)

        self.readout = nn.Sequential(
            nn.Linear(2*hidden_size*n_layers, hidden_size),
            BatchNorm(in_channels=hidden_size, track_running_stats=False),
            nn.SiLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_size, hidden_size)
        )


    def forward(self, x, edge_index):
        x0 = x
        x = self.encoder(x)
        x = x + self.station_embeddings()
        states_forwards = self.forward_model(x, edge_index)
        states_backwards = self.backward_model(x, edge_index)

        states = torch.concatenate([states_forwards, states_backwards], dim=-1)
        states = states + self.skip_conn(x0) # skip conn

        output = self.readout(states)

        return self.output_distr(output)


class MLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_dist: str, dropout_p, activation: str = "relu", **kwargs):
        super().__init__()

        activation_map = {
            "relu": nn.ReLU,
            "sigmoid": nn.Sigmoid,
            "tanh": nn.Tanh,
            "leaky_relu": nn.LeakyReLU
        }
        layers = []
        self.input_size = input_size
        for hs in hidden_sizes:
            layers.append(nn.Linear(input_size, hs))
            layers.append(activation_map[activation]())
            layers.append(nn.Dropout(p=dropout_p))

            input_size = hs
        self.layers = nn.Sequential(*layers)

        self.output_distr = dist_to_layer[output_dist](input_size=hidden_sizes[-1])

        self.skip_conn = nn.Linear(self.input_size, hidden_sizes[-1])

    def forward(self, x, **kwargs):
        # ignore edge index
        x_skip = self.skip_conn(x)

        x = self.layers(x)
        x = x + x_skip

        return self.output_distr(x)


class WaveNet(nn.Module):

    def __init__(self, input_size, time_steps, hidden_size, n_stations, output_dist, ff_size=256, n_layers=6, temporal_kernel_size=3, spatial_kernel_size=2, **kwargs):
        super().__init__()

        self.wavenet = GraphWaveNetModel(input_size=input_size,
                          output_size=hidden_size,
                          horizon=time_steps,
                          hidden_size=hidden_size,
                          ff_size=ff_size,
                          n_layers=n_layers,
                          temporal_kernel_size=temporal_kernel_size, spatial_kernel_size=spatial_kernel_size,
                          dilation=2, dilation_mod=3, n_nodes=n_stations)
        self.output_distr = dist_to_layer[output_dist](input_size=hidden_size)

    def forward(self, x, edge_index):
        output = self.wavenet(x, edge_index)

        return self.output_distr(output)


class CausalConv1d(nn.Conv1d):
    """Causal Convolution ensuring no information leakabe from future to past timesteps"""
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, **kwargs):
        super().__init__(in_channels, out_channels, kernel_size, padding=0, dilation=dilation, **kwargs)
        self._padding = (kernel_size - 1) * dilation

    def forward(self, x):
        x = nn.functional.pad(x, (self._padding, 0))
        return super().forward(x)


class TCNLayer(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout_p=0.1, causal_conv=True):

        super().__init__()

        if causal_conv:
            self.cconv = CausalConv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, dilation=dilation)
        else:
            padding = int(dilation * (kernel_size -1) / 2) # Padding to keep the input shape the same as the output shape
            self.cconv = nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, dilation=dilation, padding=padding)
        self.bn = nn.BatchNorm1d(num_features=out_channels)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout1d(p=dropout_p)
        self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        residual = x
        x = self.cconv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.dropout(x)
        residual = self.downsample(residual) # may be an identity

        return residual + x, x


class TCN_GNN(nn.Module):
    """Original TCN+GNN prototype model. These models are in the prototype phase and might not perform well yet."""
    
    def __init__(self, num_layers, input_size, output_dist, hidden_channels, n_stations, kernel_size=3, dropout_p=0.2, causal_conv=True, **kwargs):
        super().__init__()
        
        # Import dist_to_layer from the global scope
        import sys
        if 'dist_to_layer' in dir(sys.modules['__main__']):
            dist_to_layer = sys.modules['__main__'].dist_to_layer
        else:
            try:
                from model_code.baseline.probabilistic_layers import dist_to_layer
            except ImportError:
                raise ValueError(
                    "dist_to_layer not found. Make sure it's defined in the notebook "
                    "or import it from model_code.baseline.probabilistic_layers"
                )

        tcn_layers = []
        gnn_layers = []
        norm_layers = []

        if isinstance(hidden_channels, int):
            hidden_channels = [hidden_channels]*num_layers
        assert len(hidden_channels) == num_layers

        self.rearrange_for_gnn = Rearrange('(b n) c t -> b t n c', n=n_stations)
        self.rearrange_for_tcn = Rearrange('b t n c -> (b n) c t')

        self.station_embeddings = NodeEmbedding(n_stations, hidden_channels[0])
        self.encoder = nn.Linear(input_size, hidden_channels[0])

        for l in range(num_layers):
            dilation = 2**l
            input_size = hidden_channels[0] if l == 0 else hidden_channels[l-1]
            tcn_layers.append(TCNLayer(in_channels=input_size,
                                       out_channels=hidden_channels[l],
                                       kernel_size=kernel_size,
                                       dilation=dilation, dropout_p=dropout_p, causal_conv=causal_conv))

            gnn_layers.append(GatedGraphNetwork(input_size=hidden_channels[l], output_size=hidden_channels[l]))
            norm_layers.append(BatchNorm(in_channels=hidden_channels[l]))

        self.tcn_layers = nn.ModuleList(tcn_layers)
        self.gnn_layers = nn.ModuleList(gnn_layers)
        self.norm_layers = nn.ModuleList(norm_layers)

        self.output_distr = dist_to_layer[output_dist](input_size=hidden_channels[-1])

    def forward(self, x, edge_index):

        x = self.encoder(x)
        x = x + self.station_embeddings()

        x = self.rearrange_for_tcn(x)

        skips = []
        for tcn_l, gnn_l, norm_l in zip(self.tcn_layers, self.gnn_layers, self.norm_layers):
            x, skip = tcn_l(x)          # Temporal convolution
            x = self.rearrange_for_gnn(x)
            x = gnn_l(x, edge_index)    # Spatial convolution \forall time steps t
            x = norm_l(x)
            x = self.rearrange_for_tcn(x)

            skips.append(skip)

        skips_stack = torch.stack(skips, dim=-2)
        result = skips_stack.sum(dim=-2) + x

        output = self.rearrange_for_gnn(result)

        return self.output_distr(output)
