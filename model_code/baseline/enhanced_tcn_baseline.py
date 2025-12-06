import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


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


class ResidualBlock(nn.Module):
    """
    Residual block for TCN with causal convolution, normalization, and dropout.
    
    Each block applies:
    1. Causal Conv1d with dilation
    2. BatchNorm1d
    3. ReLU activation
    4. Dropout
    5. Another Conv1d (dilation=1 for refinement)
    6. BatchNorm1d + ReLU + Dropout
    7. Residual connection (with optional 1x1 conv for dimension matching)
    """
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout_p=0.1):
        super().__init__()
        
        # First causal conv with dilation
        self.conv1 = CausalConv1d(
            in_channels, out_channels, 
            kernel_size=kernel_size, 
            dilation=dilation
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.dropout1 = nn.Dropout(dropout_p)
        
        # Second causal conv (dilation=1)
        self.conv2 = CausalConv1d(
            out_channels, out_channels,
            kernel_size=kernel_size,
            dilation=1
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout2 = nn.Dropout(dropout_p)
        
        # Residual connection: 1x1 conv if dimensions don't match
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else None
        )
        
    def forward(self, x):
        """x: [B, C_in, T]"""
        residual = x
        
        # First conv block
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout1(out)
        
        # Second conv block
        out = self.conv2(out)
        out = self.bn2(out)
        out = F.relu(out)
        out = self.dropout2(out)
        
        # Residual connection
        if self.downsample is not None:
            residual = self.downsample(residual)
        
        return F.relu(out + residual)


class EnhancedTCNBaseline(nn.Module):
    """
    Enhanced Temporal Convolutional Network (TCN) baseline without graph components.
    
    This architecture is inspired by WaveNet and modern TCN designs, using:
    
    1. **Station & Horizon Embeddings**: Like EnhancedGRUBaseline, we embed each station
       and forecast lead time to let the model learn location-specific and time-dependent
       patterns without relying on graph structure.
    
    2. **Dilated Causal Convolutions**: A stack of residual blocks with exponentially
       increasing dilation rates (1, 2, 4, 8, ...) creates a receptive field that grows
       exponentially with depth. For num_layers=6 and kernel_size=3, we get:
       receptive_field = 1 + 2*(kernel_size-1)*sum(2^i for i in range(num_layers))
                       = 1 + 2*2*(1+2+4+8+16+32) = 1 + 4*63 = 253 time steps
       
       This allows the model to see far into the past without parameter explosion.
    
    3. **Residual Connections**: Each block has skip connections that facilitate gradient
       flow and allow the network to learn identity mappings when needed.
    
    4. **Multi-Head Attention**: After the TCN stack, we apply temporal self-attention
       to capture long-range dependencies that pure convolution might miss.
    
    5. **Station-wise Attention**: We reshape and apply attention across the station
       dimension, allowing the model to learn spatial correlations implicitly (without
       graph structure) by attending to relevant stations.
    
    6. **Gated Skip Connection**: A learned gate fuses the deep TCN+attention features
       with a direct projection of raw inputs, preserving ensemble statistics.
    
    This design is competitive with RNNs for time series but more parallelizable during
    training. It serves as a strong non-graph baseline (Model0) that doesn't rely on
    distance-based spatial assumptions.
    """
    def __init__(
        self,
        input_size: int,
        hidden_channels: int,
        output_dist: str,
        n_stations: int,
        num_layers: int = 6,
        kernel_size: int = 3,
        dropout_p: float = 0.1,
        attn_heads: int = 4,
        station_heads: int = 2,
        max_lead: int = 96,
    ):
        super().__init__()
        
        # Import dist_to_layer from the global scope (assumes it's defined in notebook)
        # This is a workaround to access the notebook's dist_to_layer
        import sys
        if 'dist_to_layer' in dir(sys.modules['__main__']):
            dist_to_layer = sys.modules['__main__'].dist_to_layer
        else:
            # Fallback: try to import from the current module
            try:
                from .probabilistic_layers import dist_to_layer
            except ImportError:
                raise ValueError(
                    "dist_to_layer not found. Please ensure it's defined in the notebook "
                    "or import the probabilistic layers."
                )
        
        # Embeddings for station identity and forecast horizon
        self.station_emb = nn.Embedding(n_stations, hidden_channels)
        self.horizon_emb = nn.Embedding(max_lead + 1, hidden_channels)
        
        # Project input features to hidden dimension
        self.input_proj = nn.Linear(input_size, hidden_channels)
        
        # TCN residual blocks with exponentially increasing dilation
        self.tcn_blocks = nn.ModuleList([
            ResidualBlock(
                in_channels=hidden_channels,
                out_channels=hidden_channels,
                kernel_size=kernel_size,
                dilation=2**i,
                dropout_p=dropout_p
            )
            for i in range(num_layers)
        ])
        
        # Temporal attention after TCN
        self.temporal_ln = nn.LayerNorm(hidden_channels)
        self.temporal_attn = nn.MultiheadAttention(
            embed_dim=hidden_channels,
            num_heads=attn_heads,
            batch_first=True
        )
        
        # Gated skip connection
        self.gate = nn.Linear(hidden_channels, hidden_channels)
        self.skip_proj = nn.Linear(input_size, hidden_channels)
        
        # Station-wise attention (implicit spatial learning)
        self.station_ln = nn.LayerNorm(hidden_channels)
        self.station_attn = nn.MultiheadAttention(
            embed_dim=hidden_channels,
            num_heads=station_heads,
            batch_first=True
        )
        
        # Output distribution head
        self.output_distr = dist_to_layer[output_dist](input_size=hidden_channels)
        
        # Reshape helpers
        self.to_seq = Rearrange('b t n f -> (b n) t f')
        self.from_seq = Rearrange('(b n) t h -> b t n h', n=n_stations)
        
    def forward(self, x, edge_index=None):
        """
        x: [B, T, N, F] - batch, time, stations, features
        edge_index: ignored (no graph for baseline)
        
        Returns: Distribution over [B, T, N]
        """
        B, T, N, F = x.shape
        
        # Flatten stations into batch dimension: [B*N, T, F]
        h_in = self.to_seq(x)
        
        # Create station embeddings for each sample
        station_ids = repeat(
            torch.arange(N, device=x.device), 
            'n -> b n', 
            b=B
        )
        station_ids = rearrange(station_ids, 'b n -> (b n)')
        station_emb = self.station_emb(station_ids)  # [B*N, H]
        station_emb = station_emb.unsqueeze(1).expand(-1, T, -1)  # [B*N, T, H]
        
        # Project inputs and add station embeddings
        h = self.input_proj(h_in) + station_emb  # [B*N, T, H]
        
        # For TCN, need [B*N, H, T] format
        h_tcn = rearrange(h, 'bn t h -> bn h t')
        
        # Apply TCN residual blocks
        for block in self.tcn_blocks:
            h_tcn = block(h_tcn)
        
        # Back to [B*N, T, H] for attention
        h = rearrange(h_tcn, 'bn h t -> bn t h')
        
        # Add horizon embeddings
        horizon_ids = repeat(
            torch.arange(T, device=x.device),
            't -> (b n) t',
            b=B, n=N
        )
        h = h + self.horizon_emb(horizon_ids)
        
        # Temporal self-attention
        h = self.temporal_ln(h)
        attn_out, _ = self.temporal_attn(h, h, h)
        h = h + attn_out
        
        # Gated skip connection from raw inputs
        gate = torch.sigmoid(self.gate(h))
        skip = self.skip_proj(h_in)
        h = gate * h + (1 - gate) * skip
        
        # Reshape to [B, T, N, H]
        h = self.from_seq(h)
        
        # Station-wise attention: [B*T, N, H]
        h_spatial = rearrange(h, 'b t n h -> (b t) n h')
        h_spatial = self.station_ln(h_spatial)
        spatial_out, _ = self.station_attn(h_spatial, h_spatial, h_spatial)
        spatial_out = rearrange(spatial_out, '(b t) n h -> b t n h', b=B, t=T)
        
        # Add spatial attention output
        h = h + spatial_out
        
        # Output distribution parameters
        return self.output_distr(h)
