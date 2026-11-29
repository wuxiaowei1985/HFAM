import torch
import torch.nn as nn

class TFFusionBlock(nn.Module):
    def __init__(self, feature_dim=512, num_heads=8, dropout=0.2):
        super().__init__()
        if feature_dim % num_heads != 0:
            raise ValueError("feature_dim must be divisible by num_heads.")
        self.norm_q = nn.LayerNorm(feature_dim)
        self.norm_kv = nn.LayerNorm(feature_dim)
        self.cross_attention = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(feature_dim)
        self.ffn = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 4, feature_dim),
            nn.Dropout(dropout)
        )

    def forward(self, query, key_value):
        query_norm = self.norm_q(query)
        key_value_norm = self.norm_kv(key_value)
        fused, _ = self.cross_attention(query_norm, key_value_norm, key_value_norm, need_weights=False)
        query = query + fused
        query = query + self.ffn(self.norm_ffn(query))
        return query

class TF_fusion(nn.Module):
    """
    Input:
        temporal_feature: [B, 7*49, 512]
        spatial_feature:  [B, 5*49, 512]
    Cross-Attention:
        Query:      [B, 5*49, 512]
        Key/Value:  [B, 7*49, 512]
    Output:
        frame_features: [B, 5, 512]
        sample_feature: [B, 512]
        token_weight:   [B, 5, 49]
        frame_weight:   [B, 5]
    """
    def __init__(self, feature_dim=512, num_heads=8, depth=2, sequence_length=5, num_focus=7, num_tokens=49, dropout=0.2):
        super().__init__()
        if feature_dim % num_heads != 0:
            raise ValueError("feature_dim must be divisible by num_heads.")
        if depth < 1:
            raise ValueError("depth must be >= 1.")
        self.feature_dim = feature_dim
        self.sequence_length = sequence_length
        self.num_focus = num_focus
        self.num_tokens = num_tokens
        self.depth = depth
        self.layers = nn.ModuleList([
            TFFusionBlock(feature_dim=feature_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(feature_dim)
        self.token_score = nn.Linear(feature_dim, 1)
        self.frame_score = nn.Linear(feature_dim, 1)

    def forward(self, temporal_feature, spatial_feature, temporal_mask=None):
        if temporal_feature.ndim != 3:
            raise ValueError(f"Expected temporal_feature [B,7*49,D], got {tuple(temporal_feature.shape)}")
        if spatial_feature.ndim != 3:
            raise ValueError(f"Expected spatial_feature [B,5*49,D], got {tuple(spatial_feature.shape)}")
        B, temporal_tokens, temporal_dim = temporal_feature.shape
        B_spatial, spatial_tokens, spatial_dim = spatial_feature.shape
        if B != B_spatial:
            raise ValueError(f"Batch dimensions are inconsistent: "f"temporal B={B}, spatial B={B_spatial}")
        if temporal_dim != self.feature_dim:
            raise ValueError(f"Expected temporal feature dimension={self.feature_dim}, got {temporal_dim}")
        if spatial_dim != self.feature_dim:
            raise ValueError(f"Expected spatial feature dimension={self.feature_dim}, got {spatial_dim}")
        expected_temporal_tokens = self.num_focus * self.num_tokens
        expected_spatial_tokens = self.sequence_length * self.num_tokens
        if temporal_tokens != expected_temporal_tokens:
            raise ValueError(f"Expected temporal tokens={expected_temporal_tokens}, got {temporal_tokens}")
        if spatial_tokens != expected_spatial_tokens:
            raise ValueError(f"Expected spatial tokens={expected_spatial_tokens}, got {spatial_tokens}")
        if temporal_mask is not None:
            if temporal_mask.shape != (B, self.sequence_length):
                raise ValueError(f"Expected temporal_mask [{B},{self.sequence_length}], "f"got {tuple(temporal_mask.shape)}")
        # Query: [B,5*49,512]
        query = spatial_feature
        # Key / Value: [B,7*49,512]
        key_value = temporal_feature
        # Direct cross-attention:
        # Query      [B,245,512]
        # Key/Value  [B,343,512]
        # Output     [B,245,512]
        fused = query
        for layer in self.layers:
            fused = layer(fused, key_value)
        fused = self.final_norm(fused)
        # [B,245,512] -> [B,5,49,512]
        fused = fused.view(B, self.sequence_length, self.num_tokens, self.feature_dim)
        # Token-level aggregation within each frame.
        # [B,5,49,512] -> [B,5,49]
        token_score = self.token_score(fused).squeeze(-1)
        # [B,5,49]
        token_weight = torch.softmax(token_score, dim=-1)
        # [B,5,512]
        frame_features = (fused * token_weight.unsqueeze(-1)).sum(dim=2)
        # Frame-level aggregation.
        # [B,5,512] -> [B,5]
        frame_score = self.frame_score(frame_features).squeeze(-1)
        if temporal_mask is not None:
            frame_score = frame_score.masked_fill(~temporal_mask.bool(), float("-inf"))
        # [B,5]
        frame_weight = torch.softmax(frame_score, dim=1)
        # [B,512]
        sample_feature = (frame_features * frame_weight.unsqueeze(-1)).sum(dim=1)
        return frame_features, sample_feature, token_weight, frame_weight

if __name__ == "__main__":
    model = TF_fusion(feature_dim=512, num_heads=8, depth=2, sequence_length=5, num_focus=7, num_tokens=49, dropout=0.1)
    temporal_feature = torch.randn(2, 343, 512)
    spatial_feature = torch.randn(2, 245, 512)
    temporal_mask = torch.ones(2, 5, dtype=torch.bool)
    with torch.no_grad():
        frame_features, sample_feature, token_weight, frame_weight = model(temporal_feature, spatial_feature, temporal_mask=temporal_mask)
    print("temporal_feature:", temporal_feature.shape)
    print("spatial_feature :", spatial_feature.shape)
    print("frame_features  :", frame_features.shape)
    print("sample_feature  :", sample_feature.shape)
    print("token_weight    :", token_weight.shape)
    print("frame_weight    :", frame_weight.shape)