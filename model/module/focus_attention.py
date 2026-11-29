import torch
import torch.nn as nn

class FocusAttentionBlock(nn.Module):
    def __init__(self, feature_dim=512, num_heads=8, dropout=0.2, mlp_ratio=4.0):
        super().__init__()
        if feature_dim % num_heads != 0:
            raise ValueError("feature_dim must be divisible by num_heads.")
        self.norm1 = nn.LayerNorm(feature_dim)
        self.attn = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(feature_dim)
        hidden_dim = int(feature_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, feature_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        normalized = self.norm1(x)
        x = x + self.attn(normalized, normalized, normalized, need_weights=False)[0]
        x = x + self.ffn(self.norm2(x))
        return x

class FocusAttention(nn.Module):
    """
    Input: [BT, 7*49, 512]
    Output: [BT, 49, 512]
    """
    def __init__(self, feature_dim=512, num_heads=8, depth=2, dropout=0.2, num_focus=7, num_tokens=49):
        super().__init__()
        if feature_dim % num_heads != 0:
            raise ValueError("feature_dim must be divisible by num_heads.")
        if depth < 1:
            raise ValueError("depth must be >= 1.")
        self.feature_dim = feature_dim
        self.num_focus = num_focus
        self.num_tokens = num_tokens
        self.encoder = nn.ModuleList([
            FocusAttentionBlock(feature_dim=feature_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(feature_dim)
        self.focus_score = nn.Linear(feature_dim, 1)

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f"Expected [BT,7*49,D], got {tuple(x.shape)}")
        B, N, D = x.shape
        expected_tokens = self.num_focus * self.num_tokens
        if N != expected_tokens:
            raise ValueError(f"Expected tokens={expected_tokens}, got {N}")
        if D != self.feature_dim:
            raise ValueError(f"Expected D={self.feature_dim}, got {D}")
        for layer in self.encoder:
            x = layer(x)
        x = self.final_norm(x)
        x = x.view(B, self.num_focus, self.num_tokens, self.feature_dim)
        focus_score = self.focus_score(x).squeeze(-1)
        focus_weight = torch.softmax(focus_score, dim=1)
        output = (x * focus_weight.unsqueeze(-1)).sum(dim=1)
        return output

if __name__ == "__main__":
    model = FocusAttention()
    x = torch.randn(10, 343, 512)
    with torch.no_grad():
        y = model(x)
    print("input :", x.shape)
    print("output:", y.shape)