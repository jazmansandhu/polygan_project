"""
models/gin.py — Graph Isomorphism Network (GIN)
6-layer GIN with sum aggregation, batch normalisation, leaky ReLU.
Implements Eq. (3): h_v^(k) = MLP^(k)( (1+ε)·h_v^(k-1) + Σ_{u∈N(v)} h_u^(k-1) )
Section IV-B of the paper.
"""

import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GIN_LAYERS, HIDDEN_DIM, LATENT_DIM


# ── Numpy-based MLP ──────────────────────────────────────────────────────────

class Linear:
    """Single linear layer W·x + b with optional bias."""
    def __init__(self, in_dim: int, out_dim: int, seed=None):
        rng = np.random.default_rng(seed)
        # Xavier initialisation
        scale = np.sqrt(2.0 / (in_dim + out_dim))
        self.W = rng.normal(0, scale, (out_dim, in_dim)).astype(np.float32)
        self.b = np.zeros(out_dim, dtype=np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x @ self.W.T + self.b

    def __call__(self, x):
        return self.forward(x)

    def parameters(self):
        return [self.W, self.b]


class MLP:
    """2-layer MLP: Linear → LeakyReLU → BatchNorm → Linear"""
    def __init__(self, in_dim, hidden_dim, out_dim, seed=None):
        rng = np.random.default_rng(seed)
        self.fc1 = Linear(in_dim, hidden_dim, seed=rng.integers(1e6))
        self.fc2 = Linear(hidden_dim, out_dim, seed=rng.integers(1e6))
        # Batch norm parameters
        self.gamma = np.ones(hidden_dim, dtype=np.float32)
        self.beta  = np.zeros(hidden_dim, dtype=np.float32)

    def batch_norm(self, x: np.ndarray) -> np.ndarray:
        if x.shape[0] <= 1:
            return x
        mean = x.mean(axis=0)
        var  = x.var(axis=0) + 1e-5
        return self.gamma * (x - mean) / np.sqrt(var) + self.beta

    def leaky_relu(self, x: np.ndarray, alpha=0.01) -> np.ndarray:
        return np.where(x > 0, x, alpha * x)

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = self.fc1(x)
        h = self.batch_norm(h)
        h = self.leaky_relu(h)
        return self.fc2(h)

    def __call__(self, x):
        return self.forward(x)

    def parameters(self):
        return (self.fc1.parameters() + self.fc2.parameters() +
                [self.gamma, self.beta])


# ── GIN Layer ────────────────────────────────────────────────────────────────

class GINLayer:
    """
    Single GIN layer implementing Eq. (3):
    h_v^(k) = MLP^(k)( (1+ε)·h_v^(k-1) + Σ_{u∈N(v)} h_u^(k-1) )
    """
    def __init__(self, in_dim: int, out_dim: int, seed=None):
        self.mlp = MLP(in_dim, out_dim * 2, out_dim, seed=seed)
        # ε is a learnable scalar (initialised to 0)
        self.epsilon = np.zeros(1, dtype=np.float32)

    def forward(self, h: np.ndarray, adj: np.ndarray) -> np.ndarray:
        """
        h:   [N, in_dim]  node embeddings
        adj: [N, N]       adjacency matrix (binary)
        Returns: [N, out_dim]
        """
        # Sum aggregation over neighbours
        agg = adj @ h                              # Σ_{u∈N(v)} h_u
        out = (1 + self.epsilon) * h + agg        # Eq. (3) numerator
        return self.mlp(out)

    def __call__(self, h, adj):
        return self.forward(h, adj)


# ── Full 6-layer GIN ─────────────────────────────────────────────────────────

class GIN:
    """
    6-layer Graph Isomorphism Network.
    Used by both Generator (encoder part) and Discriminator.
    Output: graph-level embedding via global mean pooling.
    """
    def __init__(self, in_dim: int, hidden_dim: int = HIDDEN_DIM,
                 out_dim: int = LATENT_DIM, n_layers: int = GIN_LAYERS,
                 seed: int = 42):
        rng = np.random.default_rng(seed)
        self.layers = []
        dims = [in_dim] + [hidden_dim] * (n_layers - 1) + [out_dim]
        for i in range(n_layers):
            layer = GINLayer(dims[i], dims[i+1], seed=int(rng.integers(1e6)))
            self.layers.append(layer)

    def forward(self, node_feat: np.ndarray, adj: np.ndarray) -> np.ndarray:
        """
        node_feat: [N, in_dim]
        adj:       [N, N]
        Returns:   [out_dim]  graph-level embedding (global mean pool)
        """
        h = node_feat
        for layer in self.layers:
            h = layer(h, adj)
            h = np.maximum(h, 0.01 * h)   # leaky relu between layers

        # Global mean pooling → graph embedding
        graph_emb = h.mean(axis=0)         # [out_dim]
        return graph_emb

    def forward_batch(self, graphs: list) -> np.ndarray:
        """Process a list of graph dicts → [B, out_dim]."""
        embeddings = []
        for g in graphs:
            emb = self.forward(g["node_features"], g["adj"])
            embeddings.append(emb)
        return np.stack(embeddings, axis=0)   # [B, out_dim]
