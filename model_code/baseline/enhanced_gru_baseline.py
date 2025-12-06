import torch
import torch.nn as nn
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class EnhancedGRUBaseline(nn.Module):
    r"""
    # EnhancedGRUBaseline

    EnhancedGRUBaseline takes as input a tensor
    $$
      X \in \mathbb{R}^{B\times T\times N\times F}
    $$
    (batch size $B$, forecast length $T$, $N$ stations, $F$ features) and outputs a
    LogNormal distribution over wind speeds at each station and lead time. Its key components:

    We embed station identity via a learned matrix
    $E\in\mathbb{R}^{N\times H}$, so that each station $s$ has embedding $e_s\in\mathbb{R}^H$.
    Adding $e_s$ to the projected inputs breaks permutation invariance and lets the
    network learn station‐specific biases (e.g.\ elevation effects).

    Similarly we learn horizon embeddings
    $$
      h_\ell\in\mathbb{R}^H,\quad \ell=0,\dots,T-1,
    $$
    which are added after the gated‐skip block to encode the systematic decay of
    forecast skill with lead time.

    A linear layer
    $$
      W_{\mathrm{proj}}\!: \mathbb{R}^F\to\mathbb{R}^H
    $$
    projects raw predictors into a hidden space of dimension $H$.

    We chose a bidirectional GRU because gated recurrent units efficiently capture
    local temporal dynamics and handle vanishing gradients via update/reset gates.
    Splitting the hidden size into $H/2$ forward and $H/2$ backward dimensions yields
    a full state $h_t\in\mathbb{R}^H$ that integrates information from both past
    and future within the window.

    Immediately after the GRU we apply LayerNorm:
    $$
      \mathrm{LN}(z_t)=\gamma\frac{z_t-\mu_z}{\sigma_z}+\beta,
    $$
    which stabilizes training by normalizing across the feature dimension, reducing
    internal covariate shift and allowing larger learning rates.

    To capture long‐range dependencies, we add a temporal multi‐head attention block:
    $$
      \mathrm{Attn}(Q,K,V)
      = \mathrm{softmax}\!\bigl(\tfrac{QK^\top}{\sqrt{H/A}}\bigr)\,V,
    $$
    with $A$ heads operating over the time axis.  This augments the GRU's local
    memory with global context, letting the model re‐weigh past events adaptively.

    A gated residual skip then fuses this attention output $a_t$ with the original
    projected input $p_t$ via
    $$
      g_t=\sigma(W_g a_t + b_g),\quad
      h_t = g_t\odot a_t + (1-g_t)\odot p_t,
    $$
    which both preserves raw ensemble statistics and improves gradient flow.

    We reshape back to $(B,T,N,H)$ and perform station‐axis self‐attention:
    $$
      \mathrm{Attn}\!\bigl(H_t\bigr),\quad H_t\in\mathbb{R}^{(B\,T)\times N\times H},
    $$
    so the model learns spatial correlations among stations in complex terrain.

    Finally, a small linear "distribution head" outputs parameters
    $(\mu,\sigma)$ for a LogNormal:
    $$
      \mu=W_\mu^\top h + b_\mu,\quad
      \sigma=\mathrm{softplus}(W_\sigma^\top h + b_\sigma)+\varepsilon,
    $$
    ensuring $\sigma>0$.  Training minimizes the closed‐form CRPS for LogNormal
    forecasts, which balances calibration and sharpness.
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
        
        # station embeddings
        self.station_emb = nn.Embedding(n_stations, hidden_channels)

        # time embeddings
        self.horizon_emb = nn.Embedding(max_lead+1, hidden_channels)

        # project raw features to hidden dim
        self.input_proj = nn.Linear(input_size, hidden_channels)

        self.gru = nn.GRU(
            hidden_channels,
            hidden_channels // 2,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_p if num_layers > 1 else 0.0,
            bidirectional=True,
        )

        # layer‐norm on hidden
        self.ln = nn.LayerNorm(hidden_channels)

        # temporal self‐attention
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_channels,
            num_heads=attn_heads,
            batch_first=True
        )

        # gated residual skip
        self.gate = nn.Linear(hidden_channels, hidden_channels)

        # skip from raw inputs
        self.skip_proj = nn.Linear(input_size, hidden_channels)

        # station‐axis self‐attention
        self.station_attn = nn.MultiheadAttention(
            embed_dim=hidden_channels,
            num_heads=station_heads,
            batch_first=True
        )

        self.output_distr = dist_to_layer[output_dist](input_size=hidden_channels)

        self.to_seq = Rearrange('b t n f -> (b n) t f')
        self.from_seq = Rearrange('(b n) t h -> b t n h', n=n_stations)

    def forward(self, x, edge_index=None):
        """
        x: [B, T, N, F]
        edge_index: ignored (no graph for baseline)
        
        Returns: torch.distributions.Distribution over [B, T, N]
        """
        B, T, N, F = x.shape

        h_in = self.to_seq(x)

        ids = repeat(torch.arange(N, device=x.device), 'n -> b n', b=B)
        ids = rearrange(ids, 'b n -> (b n)')

        emb = self.station_emb(ids)
        emb = emb.unsqueeze(1).expand(-1, T, -1)

        # project inputs + add station embedding
        h_proj = self.input_proj(h_in) + emb

        h_out, _ = self.gru(h_proj)
        h_out = self.ln(h_out)

        # temporal self-attention
        attn_out, _ = self.attn(h_out, h_out, h_out)
        h_temp = h_out + attn_out

        # gated residual skip
        gate = torch.sigmoid(self.gate(h_temp))
        skip = self.skip_proj(h_in)
        h_res = gate * h_temp + (1 - gate) * skip
        le = repeat(torch.arange(T, device=h_res.device), 't -> (b n) t', b=B, n=N)
        h_res = h_res + self.horizon_emb(le)

        h_final = self.from_seq(h_res)

        h2 = rearrange(h_final, 'b t n h -> (b t) n h')
        attn_stat, _ = self.station_attn(h2, h2, h2)
        attn_stat = rearrange(attn_stat, '(b t) n h -> b t n h', b=B, t=T)

        h_final = h_final + attn_stat

        h_final = self.from_seq(h_res)

        return self.output_distr(h_final)
