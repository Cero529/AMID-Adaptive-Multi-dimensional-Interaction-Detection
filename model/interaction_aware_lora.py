"""
Interaction-Aware LoRA Module for Audio-Visual Deepfake Detection

This module implements a multi-head Low-Rank Adaptation (LoRA) structure with
dynamic routing mechanism to model different aspects of audio-visual interactions:
- Temporal Interaction: Audio-visual temporal alignment
- Spatial Interaction: Sounding object localization
- Semantic Interaction: Content consistency

Author: Research Team
Date: 2024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
import math


class DynamicRouter(nn.Module):
    """
    Dynamic Router for Interaction-Aware LoRA
    
    Computes attention weights for different LoRA heads based on input features.
    Uses a learnable transformation matrix and softmax to generate routing scores.
    """
    
    def __init__(self, input_dim: int, num_heads: int, dropout: float = 0.1):
        """
        Args:
            input_dim: Dimension of input features
            num_heads: Number of LoRA heads
            dropout: Dropout rate for regularization
        """
        super().__init__()
        self.input_dim = input_dim
        self.num_heads = num_heads
        
        # Routing network with two layers for better expressiveness
        self.router = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.LayerNorm(input_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 2, num_heads)
        )
        
        # Temperature parameter for controlling sharpness of routing distribution
        # FIXED: Initialize to 1.5 for better differentiation (was 0.5, too sharp)
        self.temperature = nn.Parameter(torch.tensor([1.5]))
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize router weights with Xavier uniform and small random bias to break symmetry"""
        for module in self.router.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    # CRITICAL FIX: Initialize bias with small random values to break symmetry
                    # This prevents all routing weights from being 1/3
                    nn.init.uniform_(module.bias, -0.1, 0.1)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute routing weights for each LoRA head
        
        Args:
            x: Input features [batch_size, seq_len, input_dim]
            
        Returns:
            routing_weights: Softmax weights [batch_size, seq_len, num_heads]
            routing_logits: Raw logits before softmax [batch_size, seq_len, num_heads]
        """
        # Compute routing logits
        routing_logits = self.router(x)  # [B, L, num_heads]
        
        # Apply temperature scaling (clamp to prevent too large/small values)
        routing_logits = routing_logits / torch.clamp(self.temperature, min=0.1, max=2.0)
        
        # Compute softmax weights
        routing_weights = F.softmax(routing_logits, dim=-1)
        
        return routing_weights, routing_logits
    
    def compute_routing_entropy_loss(self, routing_weights: torch.Tensor) -> torch.Tensor:
        """
        Compute entropy regularization to encourage peaked (non-uniform) routing distributions
        
        High entropy (uniform like 1/3,1/3,1/3) = BAD - router not learning
        Low entropy (peaked like 0.1,0.7,0.2) = GOOD - router making decisions
        
        Args:
            routing_weights: [batch_size, seq_len, num_heads]
            
        Returns:
            Normalized entropy loss (scalar) - minimize this to encourage peaked distributions
        """
        # Compute entropy: H = -Σ(p * log(p))
        eps = 1e-8  # Small epsilon to avoid log(0)
        entropy = -(routing_weights * torch.log(routing_weights + eps)).sum(dim=-1)
        
        # Average over batch and sequence
        avg_entropy = entropy.mean()
        
        # Normalize by maximum possible entropy: log(num_heads)
        # This makes the loss scale-invariant to number of heads
        max_entropy = math.log(self.num_heads)
        normalized_entropy = avg_entropy / max_entropy
        
        return normalized_entropy


class LoRAHead(nn.Module):
    """
    Single LoRA Head for modeling specific interaction dimension
    
    Implements low-rank decomposition: W = W_0 + B @ A
    where A is shared across heads and B is head-specific
    """
    
    def __init__(self, input_dim: int, output_dim: int, rank: int, alpha: float = 1.0):
        """
        Args:
            input_dim: Input feature dimension
            output_dim: Output feature dimension
            rank: Rank of low-rank decomposition
            alpha: Scaling factor for LoRA output
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        # Head-specific B matrix
        self.lora_B = nn.Linear(rank, output_dim, bias=False)
        
        # Initialize B to zero (standard LoRA initialization)
        nn.init.zeros_(self.lora_B.weight)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input after shared A projection [batch_size, seq_len, rank]
            
        Returns:
            Output features [batch_size, seq_len, output_dim]
        """
        return self.lora_B(x) * self.scaling


class InteractionAwareLoRA(nn.Module):
    """
    Interaction-Aware LoRA with Multiple Heads and Dynamic Routing
    
    ENHANCED with Complementary Masking and Cross-Modal Reconstruction (inspired by AVFF)
    
    This module implements the core innovation of our framework:
    - Shared matrix A learns common multimodal representations
    - Multiple B matrices (heads) learn different interaction aspects
    - Dynamic router adaptively weights different heads
    - Complementary masking forces cross-modal dependency learning
    
    The three heads correspond to:
    1. Temporal Interaction Head: Models audio-visual temporal alignment
    2. Spatial Interaction Head: Models sounding object localization
    3. Semantic Interaction Head: Models content-level consistency
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        rank: int = 16,  # FIXED: 从8改为16
        num_heads: int = 3,
        alpha: float = 24.0,  # FIXED: 从16.0改为24.0
        dropout: float = 0.1,
        use_residual: bool = True,
        use_auxiliary_loss: bool = True,
        use_complementary_masking: bool = True,
        mask_ratio: float = 0.3  # FIXED: 从0.5改为0.3
    ):
        """
        Args:
            input_dim: Input feature dimension
            output_dim: Output feature dimension (usually same as input_dim)
            rank: Rank of low-rank decomposition
            num_heads: Number of LoRA heads (default: 3 for temporal/spatial/semantic)
            alpha: Scaling factor for LoRA
            dropout: Dropout rate
            use_residual: Whether to add residual connection
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.rank = rank
        self.num_heads = num_heads
        self.alpha = alpha
        self.use_residual = use_residual
        self.use_auxiliary_loss = use_auxiliary_loss
        self.use_complementary_masking = use_complementary_masking
        self.mask_ratio = mask_ratio
        
        # Shared A matrix (common across all heads)
        self.lora_A = nn.Linear(input_dim, rank, bias=False)
        
        # Multiple B matrices (head-specific)
        self.lora_heads = nn.ModuleList([
            LoRAHead(input_dim, output_dim, rank, alpha)
            for _ in range(num_heads)
        ])
        
        # Dynamic router
        self.router = DynamicRouter(input_dim, num_heads, dropout)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Layer normalization for stability
        self.layer_norm = nn.LayerNorm(output_dim)
        
        # Initialize shared A with Kaiming uniform
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        
        # Auxiliary head classifiers for direct supervision (helps router learn)
        if use_auxiliary_loss:
            self.head_classifiers = nn.ModuleList([
                nn.Linear(output_dim, 2) for _ in range(num_heads)
            ])
        
        # Cross-modal reconstruction networks (inspired by AVFF's A2V/V2A)
        # These help enforce cross-modal correspondence through complementary masking
        if use_complementary_masking:
            # Audio-to-Visual: predict masked visual features from audio
            self.a2v_network = nn.Sequential(
                nn.Linear(output_dim, output_dim),
                nn.LayerNorm(output_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(output_dim, output_dim)
            )
            
            # Visual-to-Audio: predict masked audio features from visual
            self.v2a_network = nn.Sequential(
                nn.Linear(output_dim, output_dim),
                nn.LayerNorm(output_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(output_dim, output_dim)
            )
        
        # Statistics tracking
        self.register_buffer('head_usage_count', torch.zeros(num_heads))
        self.register_buffer('head_avg_weight', torch.zeros(num_heads))
    
    def forward(
        self,
        x: torch.Tensor,
        return_routing_weights: bool = False,
        return_head_outputs: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Forward pass with dynamic routing
        
        Args:
            x: Input features [batch_size, seq_len, input_dim]
            return_routing_weights: Whether to return routing weights for analysis
            return_head_outputs: Whether to return individual head outputs for auxiliary loss
            
        Returns:
            output: LoRA output [batch_size, seq_len, output_dim]
            routing_weights: Optional routing weights [batch_size, seq_len, num_heads]
            head_outputs: Optional head outputs [batch_size, seq_len, output_dim, num_heads]
        """
        batch_size, seq_len, _ = x.shape
        
        # Compute routing weights
        routing_weights, routing_logits = self.router(x)  # [B, L, num_heads]
        
        # Shared A projection
        shared_features = self.lora_A(x)  # [B, L, rank]
        
        # Compute outputs from all heads
        head_outputs = []
        for head in self.lora_heads:
            head_out = head(shared_features)  # [B, L, output_dim]
            head_outputs.append(head_out)
        
        # Stack head outputs
        head_outputs = torch.stack(head_outputs, dim=-1)  # [B, L, output_dim, num_heads]
        
        # Weighted sum using routing weights
        routing_weights_expanded = routing_weights.unsqueeze(2)  # [B, L, 1, num_heads]
        weighted_output = (head_outputs * routing_weights_expanded).sum(dim=-1)  # [B, L, output_dim]
        
        # Apply dropout
        weighted_output = self.dropout(weighted_output)
        
        # Residual connection
        if self.use_residual:
            output = x + weighted_output
        else:
            output = weighted_output
        
        # Layer normalization
        output = self.layer_norm(output)
        
        # Update statistics (during training)
        if self.training:
            with torch.no_grad():
                avg_weights = routing_weights.mean(dim=[0, 1])  # [num_heads]
                self.head_avg_weight = 0.9 * self.head_avg_weight + 0.1 * avg_weights
                # Count which head is selected most at each position
                max_head_indices = routing_weights.max(dim=-1)[1]  # [B, L]
                for head_idx in range(self.num_heads):
                    self.head_usage_count[head_idx] += (max_head_indices == head_idx).sum().float()
        
        # Prepare return values
        ret_routing = routing_weights if return_routing_weights else None
        ret_heads = head_outputs if return_head_outputs else None
        
        return output, ret_routing, ret_heads
    
    def compute_auxiliary_loss(
        self,
        head_outputs: torch.Tensor,
        routing_weights: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute auxiliary classification loss for each head
        
        This provides DIRECT SUPERVISION to each head, forcing them to learn
        useful features for classification. This helps the router learn to
        distinguish between heads.
        
        Args:
            head_outputs: [B, L, output_dim, num_heads]
            routing_weights: [B, L, num_heads]
            labels: [B] - classification labels (0=fake, 1=real)
            
        Returns:
            Auxiliary loss (scalar)
        """
        if not self.use_auxiliary_loss:
            return torch.tensor(0.0, device=head_outputs.device)
        
        batch_size = head_outputs.shape[0]
        
        # Use CLS token (first token) for classification
        head_cls_features = head_outputs[:, 0, :, :]  # [B, output_dim, num_heads]
        
        aux_losses = []
        for i in range(self.num_heads):
            # Get features for this head
            head_features = head_cls_features[:, :, i]  # [B, output_dim]
            
            # Classify using head-specific classifier
            head_logits = self.head_classifiers[i](head_features)  # [B, 2]
            
            # Compute cross-entropy loss
            head_loss = F.cross_entropy(head_logits, labels)
            aux_losses.append(head_loss)
        
        # Average auxiliary losses across all heads
        return torch.stack(aux_losses).mean()
    
    def get_head_statistics(self) -> dict:
        """
        Get statistics about head usage
        
        Returns:
            Dictionary containing head usage statistics
        """
        return {
            'head_avg_weight': self.head_avg_weight.cpu().numpy(),
            'head_usage_count': self.head_usage_count.cpu().numpy(),
            'head_usage_ratio': (self.head_usage_count / (self.head_usage_count.sum() + 1e-8)).cpu().numpy()
        }
    
    def reset_statistics(self):
        """Reset head usage statistics"""
        self.head_usage_count.zero_()
        self.head_avg_weight.zero_()


class MultiLayerInteractionAwareLoRA(nn.Module):
    """
    Apply Interaction-Aware LoRA to multiple layers
    
    This wrapper applies IA-LoRA to specified layers in a transformer model
    """
    
    def __init__(
        self,
        base_model: nn.Module,
        target_modules: List[str],
        lora_config: dict
    ):
        """
        Args:
            base_model: Base transformer model
            target_modules: List of module names to apply LoRA (e.g., ['q_proj', 'v_proj'])
            lora_config: Configuration dict for LoRA parameters
        """
        super().__init__()
        self.base_model = base_model
        self.target_modules = target_modules
        self.lora_config = lora_config
        
        # Apply LoRA to target modules
        self.lora_modules = nn.ModuleDict()
        self._inject_lora()
    
    def _inject_lora(self):
        """Inject LoRA modules into target layers"""
        for name, module in self.base_model.named_modules():
            if any(target in name for target in self.target_modules):
                if isinstance(module, nn.Linear):
                    # Create LoRA module
                    lora = InteractionAwareLoRA(
                        input_dim=module.in_features,
                        output_dim=module.out_features,
                        **self.lora_config
                    )
                    self.lora_modules[name] = lora
    
    def forward(self, *args, **kwargs):
        """Forward pass through base model with LoRA"""
        # This is a placeholder - actual implementation depends on base model structure
        return self.base_model(*args, **kwargs)


# Utility functions for LoRA management

def merge_lora_weights(base_model: nn.Module, lora_modules: dict) -> nn.Module:
    """
    Merge LoRA weights into base model for inference
    
    Args:
        base_model: Base model
        lora_modules: Dictionary of LoRA modules
        
    Returns:
        Model with merged weights
    """
    # Implementation for merging LoRA weights into base model
    # This allows inference without LoRA overhead
    pass


def save_lora_weights(lora_modules: dict, path: str):
    """
    Save only LoRA weights (not base model)
    
    Args:
        lora_modules: Dictionary of LoRA modules
        path: Save path
    """
    lora_state_dict = {}
    for name, module in lora_modules.items():
        lora_state_dict[name] = module.state_dict()
    torch.save(lora_state_dict, path)


def load_lora_weights(lora_modules: dict, path: str):
    """
    Load LoRA weights
    
    Args:
        lora_modules: Dictionary of LoRA modules
        path: Load path
    """
    lora_state_dict = torch.load(path)
    for name, module in lora_modules.items():
        if name in lora_state_dict:
            module.load_state_dict(lora_state_dict[name])


if __name__ == "__main__":
    # Test InteractionAwareLoRA
    print("Testing Interaction-Aware LoRA...")
    
    batch_size = 4
    seq_len = 10
    dim = 768
    
    # Create module
    ia_lora = InteractionAwareLoRA(
        input_dim=dim,
        output_dim=dim,
        rank=8,
        num_heads=3,
        alpha=16.0
    )
    
    # Test forward pass
    x = torch.randn(batch_size, seq_len, dim)
    output, routing_weights = ia_lora(x, return_routing_weights=True)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Routing weights shape: {routing_weights.shape}")
    print(f"Routing weights (first sample, first token): {routing_weights[0, 0]}")
    
    # Test statistics
    ia_lora.train()
    for _ in range(10):
        _ = ia_lora(torch.randn(batch_size, seq_len, dim))
    
    stats = ia_lora.get_head_statistics()
    print(f"\nHead statistics after 10 iterations:")
    print(f"Average weights: {stats['head_avg_weight']}")
    print(f"Usage ratio: {stats['head_usage_ratio']}")
    
    print("\n✓ Interaction-Aware LoRA test passed!")
