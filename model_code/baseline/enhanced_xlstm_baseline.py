import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class sLSTMCell(nn.Module):
    """
    Scalar LSTM (sLSTM) cell with exponential gating.
    
    Key improvements over standard LSTM:
    - Exponential gating for more expressive dynamics
    - Normalizer state for numerical stability
    - Enhanced memory mixing
    """
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        
        # Input, forget, output gates + candidate (combined projection)
        self.W_i = nn.Linear(input_size + hidden_size, hidden_size)
        self.W_f = nn.Linear(input_size + hidden_size, hidden_size)
        self.W_o = nn.Linear(input_size + hidden_size, hidden_size)
        self.W_z = nn.Linear(input_size + hidden_size, hidden_size)
        
        # Initialize with smaller weights for stability
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param, gain=0.5)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
        
    def forward(self, x, state):
        """
        x: [batch, features]
        state: (h, c, n) where h=[batch, hidden], c=[batch, hidden], n=[batch, hidden]
        """
        h_prev, c_prev, n_prev = state
        
        # Concatenate input and previous hidden
        combined = torch.cat([x, h_prev], dim=-1)
        
        # Gates with clipped exponential activation for stability
        i_logit = self.W_i(combined)
        i_logit = torch.clamp(i_logit, min=-10, max=10)  # Prevent explosion
        i = torch.exp(i_logit)  # input gate (exponential)
        
        f = torch.sigmoid(self.W_f(combined))  # forget gate (stabilized)
        o = torch.sigmoid(self.W_o(combined))  # output gate
        z = torch.tanh(self.W_z(combined))     # candidate values
        
        # Update normalizer state with clipping
        n = f * n_prev + i
        n = torch.clamp(n, min=1e-6, max=1e6)  # Prevent numerical issues
        
        # Update cell state with normalization
        c = (f * c_prev + i * z) / (n + 1e-6)
        c = torch.clamp(c, min=-10, max=10)  # Prevent explosion
        
        # Compute hidden state
        h = o * torch.tanh(c)
        
        return h, (h, c, n)


class xLSTMLayer(nn.Module):
    """
    Extended LSTM layer with multiple sLSTM cells.
    Supports bidirectional processing.
    """
    def __init__(self, input_size, hidden_size, bidirectional=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional
        
        self.forward_cell = sLSTMCell(input_size, hidden_size)
        if bidirectional:
            self.backward_cell = sLSTMCell(input_size, hidden_size)
        
    def forward(self, x):
        """
        x: [batch, seq_len, features]
        Returns: [batch, seq_len, hidden_size * (2 if bidirectional else 1)]
        """
        batch_size, seq_len, _ = x.shape
        device = x.device
        
        # Initialize states (h, c, n)
        h_fwd = torch.zeros(batch_size, self.hidden_size, device=device)
        c_fwd = torch.zeros(batch_size, self.hidden_size, device=device)
        n_fwd = torch.zeros(batch_size, self.hidden_size, device=device)
        state_fwd = (h_fwd, c_fwd, n_fwd)
        
        # Forward pass
        outputs_fwd = []
        for t in range(seq_len):
            h_fwd, state_fwd = self.forward_cell(x[:, t], state_fwd)
            outputs_fwd.append(h_fwd)
        outputs_fwd = torch.stack(outputs_fwd, dim=1)
        
        if not self.bidirectional:
            return outputs_fwd
        
        # Backward pass
        h_bwd = torch.zeros(batch_size, self.hidden_size, device=device)
        c_bwd = torch.zeros(batch_size, self.hidden_size, device=device)
        n_bwd = torch.zeros(batch_size, self.hidden_size, device=device)
        state_bwd = (h_bwd, c_bwd, n_bwd)
        
        outputs_bwd = []
        for t in range(seq_len - 1, -1, -1):
            h_bwd, state_bwd = self.backward_cell(x[:, t], state_bwd)
            outputs_bwd.insert(0, h_bwd)
        outputs_bwd = torch.stack(outputs_bwd, dim=1)
        
        # Concatenate forward and backward
        return torch.cat([outputs_fwd, outputs_bwd], dim=-1)


class EnhancedxLSTMBaseline(nn.Module):
    """
    Enhanced xLSTM baseline for wind speed postprocessing.
    
    This model uses extended LSTM with exponential gating and modern improvements:
    
    1. **Station & Horizon Embeddings**: Location and time-specific learned representations
    2. **Bidirectional xLSTM**: Enhanced memory with exponential gating for both directions
    3. **Layer Normalization**: Stabilized training across deep networks
    4. **Multi-Head Attention**: Global temporal context beyond local LSTM memory
    5. **Gated Skip Connections**: Preserves raw ensemble information
    6. **Station-wise Attention**: Implicit spatial learning without graph structure
    
    The xLSTM improves upon standard LSTM with:
    - Exponential input gates for more expressive dynamics
    - Normalizer state for numerical stability with long sequences
    - Enhanced gradient flow through exponential activations
    """
    def __init__(
        self,
        input_size: int,
        hidden_channels: int,
        output_dist: str,
        n_stations: int,
        num_layers: int = 2,
        dropout_p: float = 0.1,
        attn_heads: int = 4,
        station_heads: int = 2,
        max_lead: int = 96,
    ):
        super().__init__()
        
        # Import dist_to_layer from the global scope (assumes it's defined in notebook)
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
        
        # Station and horizon embeddings
        self.station_emb = nn.Embedding(n_stations, hidden_channels)
        self.horizon_emb = nn.Embedding(max_lead + 1, hidden_channels * 2)
        
        # Project raw features to hidden dimension
        self.input_proj = nn.Linear(input_size, hidden_channels)
        
        # Stack of xLSTM layers
        self.xlstm_layers = nn.ModuleList([
            xLSTMLayer(
                input_size=hidden_channels if i == 0 else hidden_channels * 2,
                hidden_size=hidden_channels,
                bidirectional=True
            )
            for i in range(num_layers)
        ])
        
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_channels * 2)
            for _ in range(num_layers)
        ])
        
        self.dropouts = nn.ModuleList([
            nn.Dropout(dropout_p)
            for _ in range(num_layers)
        ])
        
        # Temporal self-attention
        self.temporal_ln = nn.LayerNorm(hidden_channels * 2)
        self.temporal_attn = nn.MultiheadAttention(
            embed_dim=hidden_channels * 2,
            num_heads=attn_heads,
            batch_first=True
        )
        
        # Gated skip connection
        self.gate = nn.Linear(hidden_channels * 2, hidden_channels * 2)
        self.skip_proj = nn.Linear(input_size, hidden_channels * 2)
        
        # Station-wise attention
        self.station_ln = nn.LayerNorm(hidden_channels * 2)
        self.station_attn = nn.MultiheadAttention(
            embed_dim=hidden_channels * 2,
            num_heads=station_heads,
            batch_first=True
        )
        
        # Final layer norm before output
        self.final_ln = nn.LayerNorm(hidden_channels * 2)
        
        # Output distribution head
        self.output_distr = dist_to_layer[output_dist](input_size=hidden_channels * 2)
        
        # Reshape helpers
        self.to_seq = Rearrange('b t n f -> (b n) t f')
        self.from_seq = Rearrange('(b n) t h -> b t n h', n=n_stations)
        
        # Initialize weights for better stability
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights with proper scaling for stability"""
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                if 'norm' not in name.lower():
                    nn.init.xavier_uniform_(param, gain=0.5)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
        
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
        
        # Apply stacked xLSTM layers
        for xlstm, ln, dropout in zip(self.xlstm_layers, self.layer_norms, self.dropouts):
            h_out = xlstm(h)
            h_out = ln(h_out)
            h_out = dropout(h_out)
            # Residual connection if dimensions match
            if h.shape[-1] == h_out.shape[-1]:
                h = h + h_out
            else:
                h = h_out
        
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
        
        # Final normalization before output distribution
        h = self.final_ln(h)
        
        # Output distribution parameters
        return self.output_distr(h)
