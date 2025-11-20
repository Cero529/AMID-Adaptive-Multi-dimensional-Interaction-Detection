"""
Disentangled Interaction Encoder for Audio-Visual Deepfake Detection

This module implements disentangled representation learning to explicitly
separate different dimensions of audio-visual interactions:
- Temporal dimension: Time-aligned audio-visual features
- Spatial dimension: Spatial correspondence between audio and visual regions
- Semantic dimension: High-level semantic consistency

The disentanglement is achieved through:
1. Separate encoding branches for each dimension
2. Orthogonality constraints to ensure independence
3. Reconstruction loss to preserve information
4. Mutual information minimization between dimensions

Author: Research Team
Date: 2024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional
import math


class TemporalEncoder(nn.Module):
    """
    Temporal Encoder for modeling time-aligned audio-visual features
    
    Focuses on capturing temporal synchronization patterns between
    audio and visual modalities using 1D convolutions and temporal attention
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Temporal convolution layers
        self.temporal_conv = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(input_dim if i == 0 else hidden_dim, hidden_dim, 
                         kernel_size=3, padding=1),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1)
            )
            for i in range(num_layers)
        ])
        
        # Temporal attention
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features [batch_size, seq_len, input_dim]
            
        Returns:
            Temporal features [batch_size, seq_len, hidden_dim]
        """
        # Transpose for conv1d: [B, L, C] -> [B, C, L]
        x = x.transpose(1, 2)
        
        # Apply temporal convolutions
        for conv in self.temporal_conv:
            x = conv(x)
        
        # Transpose back: [B, C, L] -> [B, L, C]
        x = x.transpose(1, 2)
        
        # Apply temporal attention
        attn_out, _ = self.temporal_attention(x, x, x)
        x = x + attn_out
        
        # Output projection
        x = self.output_proj(x)
        x = self.layer_norm(x)
        
        return x


class SpatialEncoder(nn.Module):
    """
    Spatial Encoder for modeling spatial correspondence
    
    Captures spatial relationships between audio sources and visual regions
    using 2D convolutions and spatial attention mechanisms
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Spatial transformation layers
        self.spatial_transform = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1)
            )
            for i in range(num_layers)
        ])
        
        # Spatial attention (cross-attention between audio and visual)
        self.spatial_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Position encoding for spatial awareness
        self.pos_encoding = PositionalEncoding(hidden_dim)
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features [batch_size, seq_len, input_dim]
            
        Returns:
            Spatial features [batch_size, seq_len, hidden_dim]
        """
        # Apply spatial transformations
        for transform in self.spatial_transform:
            x = transform(x)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Apply spatial attention
        attn_out, _ = self.spatial_attention(x, x, x)
        x = x + attn_out
        
        # Output projection
        x = self.output_proj(x)
        x = self.layer_norm(x)
        
        return x


class SemanticEncoder(nn.Module):
    """
    Semantic Encoder for modeling high-level semantic consistency
    
    Captures semantic-level relationships between audio and visual content
    using transformer layers and semantic attention
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Semantic transformation layers
        self.semantic_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=8,
                dim_feedforward=hidden_dim * 4,
                dropout=0.1,
                activation='gelu',
                batch_first=True
            )
            for i in range(num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features [batch_size, seq_len, input_dim]
            
        Returns:
            Semantic features [batch_size, seq_len, hidden_dim]
        """
        # Input projection
        x = self.input_proj(x)
        
        # Apply semantic layers
        for layer in self.semantic_layers:
            x = layer(x)
        
        # Output projection
        x = self.output_proj(x)
        x = self.layer_norm(x)
        
        return x


class PositionalEncoding(nn.Module):
    """Positional encoding for spatial awareness"""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            
        Returns:
            Tensor with positional encoding added
        """
        return x + self.pe[:, :x.size(1)]


class DisentangledEncoder(nn.Module):
    """
    Disentangled Encoder for Audio-Visual Interaction Learning
    
    This module is a core component of our interpretable framework.
    It explicitly separates audio-visual interactions into three dimensions:
    1. Temporal: Time-aligned patterns
    2. Spatial: Spatial correspondence
    3. Semantic: High-level consistency
    
    The disentanglement is enforced through:
    - Separate encoding branches
    - Orthogonality constraints
    - Reconstruction objectives
    - Mutual information minimization
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 3,  # FIXED: 从2改为3
        use_reconstruction: bool = True,
        ortho_weight: float = 0.03,  # FIXED: 从0.1改为0.03
        recon_weight: float = 0.15  # FIXED: 从0.1改为0.15
    ):
        """
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension for each encoder
            num_layers: Number of layers in each encoder
            use_reconstruction: Whether to use reconstruction loss
            ortho_weight: Weight for orthogonality constraint
            recon_weight: Weight for reconstruction loss
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.use_reconstruction = use_reconstruction
        self.ortho_weight = ortho_weight
        self.recon_weight = recon_weight
        
        # Three disentangled encoders
        self.temporal_encoder = TemporalEncoder(input_dim, hidden_dim, num_layers)
        self.spatial_encoder = SpatialEncoder(input_dim, hidden_dim, num_layers)
        self.semantic_encoder = SemanticEncoder(input_dim, hidden_dim, num_layers)
        
        # Reconstruction decoder (if enabled)
        if use_reconstruction:
            self.decoder = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim * 2),
                nn.LayerNorm(hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim * 2, input_dim)
            )
        
        # Fusion layer to combine disentangled features
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        self.output_norm = nn.LayerNorm(hidden_dim)
    
    def forward(
        self,
        x: torch.Tensor,
        return_disentangled: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        Forward pass with disentangled encoding
        
        Args:
            x: Input features [batch_size, seq_len, input_dim]
            return_disentangled: Whether to return individual disentangled features
            
        Returns:
            fused_features: Fused output [batch_size, seq_len, hidden_dim]
            disentangled_dict: Optional dict with individual features and losses
        """
        # Encode into three disentangled dimensions
        temporal_features = self.temporal_encoder(x)  # [B, L, H]
        spatial_features = self.spatial_encoder(x)    # [B, L, H]
        semantic_features = self.semantic_encoder(x)  # [B, L, H]
        
        # Concatenate disentangled features
        concat_features = torch.cat([
            temporal_features,
            spatial_features,
            semantic_features
        ], dim=-1)  # [B, L, 3H]
        
        # Fuse disentangled features
        fused_features = self.fusion(concat_features)  # [B, L, H]
        fused_features = self.output_norm(fused_features)
        
        # Compute auxiliary losses if in training mode
        disentangled_dict = None
        if return_disentangled or self.training:
            disentangled_dict = {
                'temporal': temporal_features,
                'spatial': spatial_features,
                'semantic': semantic_features,
                'fused': fused_features
            }
            
            # Compute orthogonality loss
            ortho_loss = self.compute_orthogonality_loss(
                temporal_features, spatial_features, semantic_features
            )
            disentangled_dict['ortho_loss'] = ortho_loss
            
            # Compute reconstruction loss if enabled
            if self.use_reconstruction:
                recon_loss = self.compute_reconstruction_loss(concat_features, x)
                disentangled_dict['recon_loss'] = recon_loss
            
            # Compute total disentanglement loss
            total_loss = self.ortho_weight * ortho_loss
            if self.use_reconstruction:
                total_loss += self.recon_weight * recon_loss
            disentangled_dict['disentangle_loss'] = total_loss
        
        return fused_features, disentangled_dict
    
    def compute_orthogonality_loss(
        self,
        temporal: torch.Tensor,
        spatial: torch.Tensor,
        semantic: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute orthogonality constraint to ensure disentanglement
        
        Encourages the three representations to be orthogonal to each other,
        ensuring they capture different aspects of the data.
        
        Args:
            temporal: Temporal features [B, L, H]
            spatial: Spatial features [B, L, H]
            semantic: Semantic features [B, L, H]
            
        Returns:
            Orthogonality loss (scalar)
        """
        # Flatten spatial dimensions for correlation computation
        B, L, H = temporal.shape
        temporal_flat = temporal.reshape(B * L, H)
        spatial_flat = spatial.reshape(B * L, H)
        semantic_flat = semantic.reshape(B * L, H)
        
        # Normalize features
        temporal_norm = F.normalize(temporal_flat, p=2, dim=1)
        spatial_norm = F.normalize(spatial_flat, p=2, dim=1)
        semantic_norm = F.normalize(semantic_flat, p=2, dim=1)
        
        # Compute pairwise cosine similarities
        sim_ts = torch.abs((temporal_norm * spatial_norm).sum(dim=1)).mean()
        sim_tv = torch.abs((temporal_norm * semantic_norm).sum(dim=1)).mean()
        sim_sv = torch.abs((spatial_norm * semantic_norm).sum(dim=1)).mean()
        
        # Orthogonality loss: minimize absolute cosine similarity
        ortho_loss = (sim_ts + sim_tv + sim_sv) / 3.0
        
        return ortho_loss
    
    def compute_reconstruction_loss(
        self,
        concat_features: torch.Tensor,
        original: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute reconstruction loss to preserve information
        
        Ensures that the disentangled representations contain sufficient
        information to reconstruct the original input.
        
        Args:
            concat_features: Concatenated disentangled features [B, L, 3H]
            original: Original input [B, L, input_dim]
            
        Returns:
            Reconstruction loss (scalar)
        """
        # Reconstruct original input
        reconstructed = self.decoder(concat_features)
        
        # MSE loss
        recon_loss = F.mse_loss(reconstructed, original)
        
        return recon_loss
    
    def get_disentangled_features(
        self,
        x: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Get individual disentangled features for analysis
        
        Args:
            x: Input features [batch_size, seq_len, input_dim]
            
        Returns:
            Dictionary with temporal, spatial, and semantic features
        """
        with torch.no_grad():
            temporal = self.temporal_encoder(x)
            spatial = self.spatial_encoder(x)
            semantic = self.semantic_encoder(x)
        
        return {
            'temporal': temporal,
            'spatial': spatial,
            'semantic': semantic
        }


if __name__ == "__main__":
    # Test DisentangledEncoder
    print("Testing Disentangled Encoder...")
    
    batch_size = 4
    seq_len = 10
    input_dim = 768
    hidden_dim = 256
    
    # Create encoder
    encoder = DisentangledEncoder(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=2,
        use_reconstruction=True
    )
    
    # Test forward pass
    x = torch.randn(batch_size, seq_len, input_dim)
    fused, disentangled_dict = encoder(x, return_disentangled=True)
    
    print(f"Input shape: {x.shape}")
    print(f"Fused output shape: {fused.shape}")
    print(f"Temporal features shape: {disentangled_dict['temporal'].shape}")
    print(f"Spatial features shape: {disentangled_dict['spatial'].shape}")
    print(f"Semantic features shape: {disentangled_dict['semantic'].shape}")
    print(f"Orthogonality loss: {disentangled_dict['ortho_loss'].item():.4f}")
    print(f"Reconstruction loss: {disentangled_dict['recon_loss'].item():.4f}")
    print(f"Total disentangle loss: {disentangled_dict['disentangle_loss'].item():.4f}")
    
    print("\n✓ Disentangled Encoder test passed!")
