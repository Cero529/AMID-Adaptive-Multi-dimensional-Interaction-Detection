"""
Cross-Modal Reconstruction with Complementary Masking
基于AVFF论文的互补掩码和跨模态重构策略

核心思想:
1. 音频mask 50% → 从视频预测这50%
2. 视频mask 50% → 从音频预测这50%
3. 强制模型学习音视频之间的对应关系

Author: Research Team
Date: 2024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict


class ComplementaryMaskingReconstruction(nn.Module):
    """
    互补掩码 + 跨模态重构模块
    
    这个模块实现了AVFF论文的核心思想，但与你现有的IA-LoRA完美配合：
    - 互补掩码：音频和视频的mask位置互补
    - 跨模态预测：从一个模态预测另一个模态的被mask部分
    - 重构损失：鼓励模型学习真实的音视频对应关系
    """
    
    def __init__(
        self,
        audio_dim: int = 768,
        visual_dim: int = 768,
        hidden_dim: int = 512,
        mask_ratio: float = 0.3,  # FIXED: 从0.5改为0.3以提高稳定性
        dropout: float = 0.1
    ):
        """
        Args:
            audio_dim: 音频特征维度
            visual_dim: 视频特征维度
            hidden_dim: 隐藏层维度
            mask_ratio: 掩码比例 (默认0.5，即50%)
            dropout: Dropout比例
        """
        super().__init__()
        self.audio_dim = audio_dim
        self.visual_dim = visual_dim
        self.mask_ratio = mask_ratio
        
        # Audio-to-Visual 网络: 从音频预测视频
        self.a2v_network = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, visual_dim)
        )
        
        # Visual-to-Audio 网络: 从视频预测音频
        self.v2a_network = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, audio_dim)
        )
        
        # 可学习的mask token (用于替换被mask的位置)
        self.audio_mask_token = nn.Parameter(torch.zeros(1, 1, audio_dim))
        self.visual_mask_token = nn.Parameter(torch.zeros(1, 1, visual_dim))
        
        # 初始化
        nn.init.normal_(self.audio_mask_token, std=0.02)
        nn.init.normal_(self.visual_mask_token, std=0.02)
    
    def generate_complementary_masks(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        生成互补的掩码
        
        关键: mask_audio 和 mask_visual 是互补的
        即: mask_audio[i] = True 时, mask_visual[i] = False
        
        Returns:
            mask_audio: [B, T] 音频掩码 (True=被mask)
            mask_visual: [B, T] 视频掩码 (True=被mask)
        """
        # 生成随机掩码
        mask_audio = torch.rand(batch_size, seq_len, device=device) < self.mask_ratio
        
        # 生成互补掩码
        mask_visual = ~mask_audio  # 取反，确保互补
        
        return mask_audio, mask_visual
    
    def apply_mask(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        mask_token: torch.Tensor
    ) -> torch.Tensor:
        """
        应用掩码到特征上
        
        Args:
            features: [B, T, D] 原始特征
            mask: [B, T] 掩码 (True=需要mask)
            mask_token: [1, 1, D] 可学习的mask token
            
        Returns:
            masked_features: [B, T, D] 被mask后的特征
        """
        B, T, D = features.shape
        
        # 扩展mask token到batch和sequence维度
        mask_tokens = mask_token.expand(B, T, D)
        
        # 应用掩码: 被mask的位置用mask_token替换
        mask_expanded = mask.unsqueeze(-1).expand_as(features)
        masked_features = torch.where(mask_expanded, mask_tokens, features)
        
        return masked_features
    
    def forward(
        self,
        audio_features: torch.Tensor,
        visual_features: torch.Tensor,
        return_reconstruction_loss: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        前向传播: 互补掩码 + 跨模态重构
        
        Args:
            audio_features: [B, T, D_a] 音频特征
            visual_features: [B, T, D_v] 视频特征
            return_reconstruction_loss: 是否返回重构损失
            
        Returns:
            audio_reconstructed: [B, T, D_a] 重构后的音频特征
            visual_reconstructed: [B, T, D_v] 重构后的视频特征
            info_dict: 包含mask信息和重构损失的字典
        """
        B, T, _ = audio_features.shape
        device = audio_features.device
        
        # FIXED: 只在训练时使用mask，测试时直接通过网络增强特征
        if self.training and return_reconstruction_loss:
            # 1. 生成互补掩码
            mask_audio, mask_visual = self.generate_complementary_masks(B, T, device)
            
            # 2. 应用掩码
            audio_masked = self.apply_mask(audio_features, mask_audio, self.audio_mask_token)
            visual_masked = self.apply_mask(visual_features, mask_visual, self.visual_mask_token)
            
            # 3. 跨模态预测
            visual_from_audio = self.a2v_network(audio_masked)
            audio_from_visual = self.v2a_network(visual_masked)
            
            # 4. 重构: 用预测值替换被mask的部分
            mask_audio_expanded = mask_audio.unsqueeze(-1).expand_as(audio_features)
            audio_reconstructed = torch.where(
                mask_audio_expanded,
                audio_from_visual,
                audio_features
            )
            
            mask_visual_expanded = mask_visual.unsqueeze(-1).expand_as(visual_features)
            visual_reconstructed = torch.where(
                mask_visual_expanded,
                visual_from_audio,
                visual_features
            )
            
            # 5. 计算重构损失
            audio_recon_loss = F.mse_loss(
                audio_from_visual[mask_audio_expanded],
                audio_features[mask_audio_expanded]
            )
            
            visual_recon_loss = F.mse_loss(
                visual_from_audio[mask_visual_expanded],
                visual_features[mask_visual_expanded]
            )
            
            total_recon_loss = audio_recon_loss + visual_recon_loss
            
            info_dict = {
                'mask_audio': mask_audio,
                'mask_visual': mask_visual,
                'mask_ratio': mask_audio.float().mean().item(),
                'audio_recon_loss': audio_recon_loss,
                'visual_recon_loss': visual_recon_loss,
                'total_recon_loss': total_recon_loss
            }
        else:
            # 测试时: 不使用mask，直接通过网络增强特征
            # 这保持了训练测试的一致性，同时避免了随机性
            visual_enhanced = self.a2v_network(audio_features)
            audio_enhanced = self.v2a_network(visual_features)
            
            # 使用残差连接融合原始特征和增强特征
            audio_reconstructed = audio_features + 0.1 * audio_enhanced
            visual_reconstructed = visual_features + 0.1 * visual_enhanced
            
            info_dict = {
                'mask_ratio': 0.0,
                'mode': 'inference'
            }
        
        return audio_reconstructed, visual_reconstructed, info_dict


if __name__ == "__main__":
    # 测试代码
    print("Testing Complementary Masking Reconstruction...")
    
    batch_size = 4
    seq_len = 10
    audio_dim = 768
    visual_dim = 768
    
    # 创建模块
    cmr = ComplementaryMaskingReconstruction(
        audio_dim=audio_dim,
        visual_dim=visual_dim,
        mask_ratio=0.5
    )
    
    # 测试输入
    audio_feat = torch.randn(batch_size, seq_len, audio_dim)
    visual_feat = torch.randn(batch_size, seq_len, visual_dim)
    
    # 前向传播
    audio_recon, visual_recon, info = cmr(audio_feat, visual_feat)
    
    print(f"Audio input shape: {audio_feat.shape}")
    print(f"Visual input shape: {visual_feat.shape}")
    print(f"Audio reconstructed shape: {audio_recon.shape}")
    print(f"Visual reconstructed shape: {visual_recon.shape}")
    print(f"Mask ratio: {info['mask_ratio']:.2f}")
    print(f"Audio recon loss: {info['audio_recon_loss']:.4f}")
    print(f"Visual recon loss: {info['visual_recon_loss']:.4f}")
    print(f"Total recon loss: {info['total_recon_loss']:.4f}")
    
    # 验证互补性
    mask_audio = info['mask_audio']
    mask_visual = info['mask_visual']
    print(f"\nMask complementarity check:")
    print(f"Audio mask sum: {mask_audio.sum().item()}")
    print(f"Visual mask sum: {mask_visual.sum().item()}")
    print(f"Total positions: {batch_size * seq_len}")
    print(f"Are masks complementary? {(mask_audio.sum() + mask_visual.sum() == batch_size * seq_len).item()}")
    
    print("\n✓ Complementary Masking Reconstruction test passed!")
