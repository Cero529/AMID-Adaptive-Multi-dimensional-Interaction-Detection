"""
MRDF with Interaction-Aware LoRA and Disentangled Encoder
Interpretable Audio-Visual Deepfake Detection Framework

This is the main model file that integrates:
1. MRDF's cross-modality and within-modality regularization
2. Interaction-Aware LoRA for adaptive multi-dimensional modeling
3. Disentangled Encoder for interpretable representation learning

Author: Research Team
Date: 2024
"""

from typing import Dict, List, Optional, Union, Sequence, Tuple

import torch
import numpy as np
from pytorch_lightning import LightningModule
from torch import Tensor
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.loss import ContrastLoss, MarginLoss
from model.interaction_aware_lora import InteractionAwareLoRA
from model.disentangled_encoder import DisentangledEncoder
from model.cross_modal_reconstruction import ComplementaryMaskingReconstruction

import fairseq
from fairseq.modules import LayerNorm
from fairseq.data.dictionary import Dictionary
import model.avhubert.hubert as hubert
import model.avhubert.hubert_pretraining as hubert_pretraining
import torchmetrics


def Average(lst):
    return sum(lst) / len(lst)


def Opposite(a):
    a = a + 1
    a[a > 1.5] = 0
    return a


class MRDF_Interpretable(LightningModule):
    """
    Interpretable MRDF with Interaction-Aware LoRA and Disentangled Encoder
    
    This model extends MRDF with:
    1. Interaction-Aware LoRA: Multi-head LoRA with dynamic routing for
       modeling temporal, spatial, and semantic interactions
    2. Disentangled Encoder: Explicit separation of interaction dimensions
       for interpretability
    3. Enhanced regularization: Combines MRDF's regularization with
       disentanglement constraints
    
    The model maintains MRDF's architecture while adding interpretable
    components that can be analyzed and visualized.
    """

    def __init__(
        self,
        margin_contrast=0.0,
        margin_audio=0.0,
        margin_visual=0.0,
        weight_decay=0.0001,
        learning_rate=0.0005,  # FIXED: 从0.0002改为0.0005 (5e-4)
        distributed=False,
        # LoRA configuration (OPTIMIZED)
        use_lora=True,
        lora_rank=16,  # FIXED: 从8改为16
        lora_alpha=24.0,  # FIXED: 从16.0改为24.0
        lora_num_heads=3,
        lora_dropout=0.1,
        # Disentangled encoder configuration (OPTIMIZED)
        use_disentangle=True,
        disentangle_dim=256,
        disentangle_layers=3,  # FIXED: 从2改为3
        ortho_weight=0.03,  # FIXED: 从0.1改为0.03
        recon_weight=0.15,  # FIXED: 从0.1改为0.15
        # Loss weights (OPTIMIZED)
        lambda_ce=1.0,
        lambda_contrast=1.0,
        lambda_margin=1.0,
        lambda_disentangle=0.5,
        lambda_lora_reg=0.03  # FIXED: 从0.01改为0.03
    ):
        super().__init__()
        
        # Save hyperparameters
        self.save_hyperparameters()
        
        # Base AV-HuBERT model
        self.model = hubert.AVHubertModel(
            cfg=hubert.AVHubertConfig,
            task_cfg=hubert_pretraining.AVHubertPretrainingConfig,
            dictionaries=hubert_pretraining.AVHubertPretrainingTask
        )

        self.embed = 768
        self.dropout = 0.1
        
        # Configuration
        self.use_lora = use_lora
        self.use_disentangle = use_disentangle
        self.lambda_ce = lambda_ce
        self.lambda_contrast = lambda_contrast
        self.lambda_margin = lambda_margin
        self.lambda_disentangle = lambda_disentangle
        self.lambda_lora_reg = lambda_lora_reg
        
        # NEW: Cross-Modal Reconstruction with Complementary Masking
        self.use_cross_modal_recon = True  # 启用跨模态重构
        self.lambda_cross_modal_recon = 0.4  # OPTIMIZED: 从0.3增加到0.4

        # Feature extractors from AV-HuBERT
        self.feature_extractor_audio_hubert = self.model.feature_extractor_audio
        self.feature_extractor_video_hubert = self.model.feature_extractor_video

        # Projection layers
        self.project_audio = nn.Sequential(
            LayerNorm(self.embed),
            nn.Linear(self.embed, self.embed),
            nn.Dropout(self.dropout)
        )

        self.project_video = nn.Sequential(
            LayerNorm(self.embed),
            nn.Linear(self.embed, self.embed),
            nn.Dropout(self.dropout)
        )

        self.project_hubert = nn.Sequential(
            self.model.layer_norm,
            self.model.post_extract_proj,
            self.model.dropout_input
        )

        # Fusion encoder
        self.fusion_encoder_hubert = self.model.encoder

        # Cross-Modal Reconstruction Module (NEW - inspired by AVFF)
        if self.use_cross_modal_recon:
            self.cross_modal_recon = ComplementaryMaskingReconstruction(
                audio_dim=self.embed,
                visual_dim=self.embed,
                hidden_dim=512,
                mask_ratio=0.3,  # 降低到0.3以提高稳定性
                dropout=self.dropout
            )
        
        # Disentangled Encoder (NEW)
        if self.use_disentangle:
            self.disentangled_encoder = DisentangledEncoder(
                input_dim=self.embed,
                hidden_dim=disentangle_dim,
                num_layers=disentangle_layers,
                use_reconstruction=True,
                ortho_weight=ortho_weight,  # FIXED: 使用传入的参数而不是硬编码
                recon_weight=recon_weight
            )
            classifier_input_dim = disentangle_dim
        else:
            classifier_input_dim = self.embed

        # Interaction-Aware LoRA (NEW)
        if self.use_lora:
            self.ia_lora = InteractionAwareLoRA(
                input_dim=classifier_input_dim,
                output_dim=classifier_input_dim,
                rank=lora_rank,  # FIXED: 使用传入的参数而不是硬编码
                num_heads=lora_num_heads,
                alpha=lora_alpha,
                dropout=lora_dropout,
                use_residual=True,
                use_auxiliary_loss=True  # 启用辅助分类损失
            )

        # Classifiers
        self.video_classifier = nn.Sequential(nn.Linear(self.embed, 2))
        self.audio_classifier = nn.Sequential(nn.Linear(self.embed, 2))
        
        self.mm_classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, classifier_input_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(classifier_input_dim, 2)
        )

        # Loss functions
        self.contrast_loss = ContrastLoss(
            loss_fn=nn.CosineSimilarity(dim=-1),
            margin=margin_contrast
        )
        self.mm_cls = CrossEntropyLoss()
        self.a_cls = CrossEntropyLoss()
        self.v_cls = CrossEntropyLoss()

        # Optimizer configuration
        self.weight_decay = weight_decay
        self.learning_rate = learning_rate
        self.distributed = distributed

        # Metrics
        self.acc = torchmetrics.classification.BinaryAccuracy()
        self.auroc = torchmetrics.classification.BinaryAUROC(thresholds=None)
        self.f1score = torchmetrics.classification.BinaryF1Score()
        self.recall = torchmetrics.classification.BinaryRecall()
        self.precisions = torchmetrics.classification.BinaryPrecision()

        # Best metrics tracking
        self.best_loss = 1e9
        self.best_acc, self.best_auroc = 0.0, 0.0
        self.best_real_f1score, self.best_real_recall, self.best_real_precision = 0.0, 0.0, 0.0
        self.best_fake_f1score, self.best_fake_recall, self.best_fake_precision = 0.0, 0.0, 0.0

        self.softmax = nn.Softmax(dim=1)
        
        # For collecting step outputs
        self.training_step_outputs = []
        self.validation_step_outputs = []
        self.test_step_outputs = []
        
        # For storing routing weights and disentangled features (for analysis)
        self.routing_weights_buffer = []
        self.disentangled_features_buffer = []

    def forward(
        self,
        video: Tensor,
        audio: Tensor,
        mask: Tensor,
        return_interpretable: bool = False
    ) -> Union[Tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
               Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Dict]]:
        """
        Forward pass with optional interpretable outputs
        
        Args:
            video: Video input [B, T, C, H, W]
            audio: Audio input [B, T, F]
            mask: Padding mask [B, T]
            return_interpretable: Whether to return interpretable features
            
        Returns:
            m_logits: Multimodal classification logits
            v_cross_embeds: Visual cross-modal embeddings
            a_cross_embeds: Audio cross-modal embeddings
            v_embeds: Visual embeddings for classification
            a_embeds: Audio embeddings for classification
            interpretable_dict: Optional dict with routing weights and disentangled features
        """
        # Extract features using AV-HuBERT
        a_features = self.feature_extractor_audio_hubert(audio).transpose(1, 2)
        v_features = self.feature_extractor_video_hubert(video).transpose(1, 2)
        
        # CRITICAL FIX: Align sequence lengths before concatenation
        # Audio and video may have different sequence lengths after feature extraction
        min_len = min(a_features.size(1), v_features.size(1))
        a_features = a_features[:, :min_len, :]
        v_features = v_features[:, :min_len, :]
        
        av_features = torch.cat([a_features, v_features], dim=2)

        # Cross-modal embeddings for contrastive loss
        a_cross_embeds = a_features.mean(1)
        v_cross_embeds = v_features.mean(1)

        # Project features
        a_features = self.project_audio(a_features)
        v_features = self.project_video(v_features)
        
        # Initialize interpretable_dict early
        interpretable_dict = {}
        
        # FIXED: Apply Cross-Modal Reconstruction (训练和测试都使用，保持一致性)
        if self.use_cross_modal_recon:
            a_features_recon, v_features_recon, recon_info = self.cross_modal_recon(
                a_features, v_features, return_reconstruction_loss=self.training
            )
            # 使用重构后的特征继续forward
            a_features = a_features_recon
            v_features = v_features_recon
            
            if return_interpretable or self.training:
                interpretable_dict['cross_modal_recon'] = recon_info
        
        av_features = self.project_hubert(torch.cat([a_features, v_features], dim=2))

        # Unimodal embeddings for within-modality regularization
        a_embeds = a_features.mean(1)
        v_embeds = v_features.mean(1)

        # Unimodal classification
        a_embeds_cls = self.audio_classifier(a_embeds)
        v_embeds_cls = self.video_classifier(v_embeds)

        # CRITICAL FIX: Adjust mask to match feature sequence length
        # After feature extraction, sequence length changes, so we need to adjust mask
        if mask.size(1) != av_features.size(1):
            # Truncate or pad mask to match av_features length
            if mask.size(1) > av_features.size(1):
                mask = mask[:, :av_features.size(1)]
            else:
                # Pad with False (not masked)
                padding = torch.zeros(
                    mask.size(0), 
                    av_features.size(1) - mask.size(1),
                    dtype=mask.dtype,
                    device=mask.device
                )
                mask = torch.cat([mask, padding], dim=1)
        
        # Fusion encoding
        av_features, _ = self.fusion_encoder_hubert(av_features, padding_mask=mask)
        
        # FIXED: Apply Disentangled Encoder to full sequence
        if self.use_disentangle:
            # 使用完整序列而不是只用CLS token
            disentangled_features, disentangle_dict = self.disentangled_encoder(
                av_features,  # [B, seq_len, embed]
                return_disentangled=True
            )
            
            if return_interpretable or self.training:
                interpretable_dict['disentangled'] = {
                    'temporal': disentangle_dict['temporal'][:, 0, :],  # 只保存CLS用于可视化
                    'spatial': disentangle_dict['spatial'][:, 0, :],
                    'semantic': disentangle_dict['semantic'][:, 0, :],
                    'ortho_loss': disentangle_dict['ortho_loss'],
                    'recon_loss': disentangle_dict.get('recon_loss', torch.tensor(0.0)),
                    'disentangle_loss': disentangle_dict['disentangle_loss']
                }
            
            # FIXED: Apply LoRA to full sequence
            if self.use_lora:
                lora_output, routing_weights, head_outputs = self.ia_lora(
                    disentangled_features,  # [B, seq_len, hidden_dim]
                    return_routing_weights=True,
                    return_head_outputs=True
                )
                
                if return_interpretable or self.training:
                    interpretable_dict['lora'] = {
                        'routing_weights': routing_weights[:, 0, :] if routing_weights is not None else None,  # 只保存CLS的路由权重
                        'head_outputs': head_outputs,
                        'head_statistics': self.ia_lora.get_head_statistics()
                    }
                
                # 取CLS token用于分类
                classifier_input = lora_output[:, 0, :]  # [B, hidden_dim]
            else:
                classifier_input = disentangled_features[:, 0, :]
        else:
            classifier_input = av_features[:, 0, :]
        
        # Multimodal classification
        m_logits = self.mm_classifier(classifier_input)

        if return_interpretable:
            return m_logits, v_cross_embeds, a_cross_embeds, v_embeds_cls, a_embeds_cls, interpretable_dict
        else:
            return m_logits, v_cross_embeds, a_cross_embeds, v_embeds_cls, a_embeds_cls

    def loss_fn(
        self,
        m_logits: Tensor,
        v_feats: Tensor,
        a_feats: Tensor,
        v_logits: Tensor,
        a_logits: Tensor,
        v_label: Tensor,
        a_label: Tensor,
        c_label: Tensor,
        m_label: Tensor,
        interpretable_dict: Optional[Dict] = None
    ) -> Dict[str, Tensor]:
        """
        Compute total loss with all components
        
        Args:
            m_logits: Multimodal classification logits
            v_feats: Visual features for contrastive loss
            a_feats: Audio features for contrastive loss
            v_logits: Visual classification logits
            a_logits: Audio classification logits
            v_label: Visual labels
            a_label: Audio labels
            c_label: Contrastive labels (paired or not)
            m_label: Multimodal labels
            interpretable_dict: Optional dict with interpretable components
            
        Returns:
            Dictionary of losses
        """
        # MRDF losses
        contrast_loss = self.contrast_loss(v_feats, a_feats, c_label)
        a_loss = self.a_cls(a_logits, a_label)
        v_loss = self.v_cls(v_logits, v_label)
        mm_loss = self.mm_cls(m_logits, m_label)
        
        # Base loss
        loss = (self.lambda_ce * mm_loss +
                self.lambda_margin * (a_loss + v_loss) +
                self.lambda_contrast * contrast_loss)
        
        loss_dict = {
            "loss": loss,
            "mm_loss": mm_loss,
            "contrast_loss": contrast_loss,
            "audio_loss": a_loss,
            "visual_loss": v_loss
        }
        
        # Add disentanglement loss
        if self.use_disentangle and interpretable_dict and 'disentangled' in interpretable_dict:
            disentangle_loss = interpretable_dict['disentangled']['disentangle_loss']
            loss = loss + self.lambda_disentangle * disentangle_loss
            loss_dict['disentangle_loss'] = disentangle_loss
            loss_dict['ortho_loss'] = interpretable_dict['disentangled']['ortho_loss']
            if 'recon_loss' in interpretable_dict['disentangled']:
                loss_dict['recon_loss'] = interpretable_dict['disentangled']['recon_loss']
        
        # Add LoRA regularization (optional)
        if self.use_lora and self.lambda_lora_reg > 0:
            # L2 regularization on LoRA weights
            lora_reg = 0.0
            for param in self.ia_lora.parameters():
                lora_reg += torch.norm(param, p=2)
            loss = loss + self.lambda_lora_reg * lora_reg
            loss_dict['lora_reg'] = lora_reg
        
        # CRITICAL FIX: Add routing entropy loss to encourage peaked distributions
        # This prevents routing weights from being stuck at 1/3, 1/3, 1/3
        if self.use_lora and interpretable_dict and 'lora' in interpretable_dict:
            routing_weights = interpretable_dict['lora']['routing_weights']
            if routing_weights is not None:
                # Expand to [B, 1, num_heads] for entropy computation
                entropy_loss = self.ia_lora.router.compute_routing_entropy_loss(routing_weights.unsqueeze(1))
                # FIXED: Increase weight from 0.1 to 0.5 for stronger peaked distribution
                loss = loss + 0.5 * entropy_loss
                loss_dict['routing_entropy'] = entropy_loss
                
                # CRITICAL FIX: Add auxiliary head classification loss
                # This provides direct supervision to each head, forcing them to learn different features
                head_outputs = interpretable_dict['lora']['head_outputs']
                if head_outputs is not None and self.ia_lora.use_auxiliary_loss:
                    aux_loss = self.ia_lora.compute_auxiliary_loss(
                        head_outputs, routing_weights.unsqueeze(1), m_label
                    )
                    # FIXED: Increase weight from 0.2 to 0.8 for stronger supervision
                    loss = loss + 0.8 * aux_loss
                    loss_dict['auxiliary_loss'] = aux_loss
        
        # NEW: Add cross-modal reconstruction loss
        if self.use_cross_modal_recon and interpretable_dict and 'cross_modal_recon' in interpretable_dict:
            recon_info = interpretable_dict['cross_modal_recon']
            if 'total_recon_loss' in recon_info:
                cross_modal_recon_loss = recon_info['total_recon_loss']
                loss = loss + self.lambda_cross_modal_recon * cross_modal_recon_loss
                loss_dict['cross_modal_recon_loss'] = cross_modal_recon_loss
                loss_dict['audio_recon_loss'] = recon_info['audio_recon_loss']
                loss_dict['visual_recon_loss'] = recon_info['visual_recon_loss']
        
        loss_dict['loss'] = loss
        
        return loss_dict

    def training_step(
        self,
        batch: Optional[Union[Tensor, Sequence[Tensor]]] = None,
        batch_idx: Optional[int] = None
    ) -> Tensor:
        """Training step"""
        outputs = self(batch['video'], batch['audio'], batch['padding_mask'], return_interpretable=True)
        
        if len(outputs) == 6:
            m_logits, v_feats, a_feats, v_logits, a_logits, interpretable_dict = outputs
        else:
            m_logits, v_feats, a_feats, v_logits, a_logits = outputs
            interpretable_dict = None
        
        loss_dict = self.loss_fn(
            m_logits, v_feats, a_feats, v_logits, a_logits,
            batch['v_label'], batch['a_label'], batch['c_label'], batch['m_label'],
            interpretable_dict
        )
        
        preds = torch.argmax(self.softmax(m_logits), dim=1)

        self.log_dict(
            {f"train_{k}": v for k, v in loss_dict.items()},
            on_step=True, on_epoch=True, prog_bar=False, sync_dist=self.distributed,
            batch_size=batch['m_label'].size(0)  # 明确指定batch_size避免警告
        )

        output = {
            "loss": loss_dict["loss"],
            "preds": preds.detach(),
            "targets": batch['m_label'].detach()
        }
        self.training_step_outputs.append(output)
        return output

    def validation_step(
        self,
        batch: Optional[Union[Tensor, Sequence[Tensor]]] = None,
        batch_idx: Optional[int] = None
    ) -> Tensor:
        """Validation step"""
        outputs = self(batch['video'], batch['audio'], batch['padding_mask'], return_interpretable=True)
        
        if len(outputs) == 6:
            m_logits, v_feats, a_feats, v_logits, a_logits, interpretable_dict = outputs
        else:
            m_logits, v_feats, a_feats, v_logits, a_logits = outputs
            interpretable_dict = None
        
        loss_dict = self.loss_fn(
            m_logits, v_feats, a_feats, v_logits, a_logits,
            batch['v_label'], batch['a_label'], batch['c_label'], batch['m_label'],
            interpretable_dict
        )
        
        preds = torch.argmax(self.softmax(m_logits), dim=1)

        self.log_dict(
            {f"val_{k}": v for k, v in loss_dict.items()},
            on_step=True, on_epoch=True, prog_bar=False, sync_dist=self.distributed,
            batch_size=batch['m_label'].size(0)  # 明确指定batch_size避免警告
        )

        output = {
            "loss": loss_dict["mm_loss"],
            "preds": preds.detach(),
            "targets": batch['m_label'].detach()
        }
        self.validation_step_outputs.append(output)
        return output

    def test_step(
        self,
        batch: Optional[Union[Tensor, Sequence[Tensor]]] = None,
        batch_idx: Optional[int] = None
    ) -> Tensor:
        """Test step with interpretable outputs"""
        outputs = self(batch['video'], batch['audio'], batch['padding_mask'], return_interpretable=True)
        
        if len(outputs) == 6:
            m_logits, v_feats, a_feats, v_logits, a_logits, interpretable_dict = outputs
            
            # Store interpretable features for analysis
            if interpretable_dict:
                self.routing_weights_buffer.append(
                    interpretable_dict.get('lora', {}).get('routing_weights', None)
                )
                self.disentangled_features_buffer.append(
                    interpretable_dict.get('disentangled', {})
                )
        else:
            m_logits, v_feats, a_feats, v_logits, a_logits = outputs
            interpretable_dict = None
        
        loss_dict = self.loss_fn(
            m_logits, v_feats, a_feats, v_logits, a_logits,
            batch['v_label'], batch['a_label'], batch['c_label'], batch['m_label'],
            interpretable_dict
        )
        
        preds = torch.argmax(self.softmax(m_logits), dim=1)

        output = {
            "loss": loss_dict["mm_loss"],
            "preds": preds.detach(),
            "targets": batch['m_label'].detach()
        }
        self.test_step_outputs.append(output)
        return output

    def training_step_end(self, training_step_outputs):
        """End of training step"""
        train_acc = self.acc(training_step_outputs['preds'], training_step_outputs['targets']).item()
        train_auroc = self.auroc(training_step_outputs['preds'], training_step_outputs['targets']).item()
        
        batch_size = training_step_outputs['targets'].size(0)
        self.log("train_acc", train_acc, prog_bar=True, batch_size=batch_size)
        self.log("train_auroc", train_auroc, prog_bar=True, batch_size=batch_size)

    def validation_step_end(self, validation_step_outputs):
        """End of validation step"""
        val_acc = self.acc(validation_step_outputs['preds'], validation_step_outputs['targets']).item()
        val_auroc = self.auroc(validation_step_outputs['preds'], validation_step_outputs['targets']).item()
        
        batch_size = validation_step_outputs['targets'].size(0)
        self.log("val_re", val_acc + val_auroc, prog_bar=True, batch_size=batch_size)
        self.log("val_acc", val_acc, prog_bar=True, batch_size=batch_size)
        self.log("val_auroc", val_auroc, prog_bar=True, batch_size=batch_size)

    def on_train_epoch_end(self):
        """End of training epoch"""
        if not self.training_step_outputs:
            return
        
        training_step_outputs = self.training_step_outputs
        train_loss = Average([i["loss"] for i in training_step_outputs]).item()
        preds = [item for output in training_step_outputs for item in output["preds"]]
        targets = [item for output in training_step_outputs for item in output["targets"]]
        preds = torch.stack(preds, dim=0)
        targets = torch.stack(targets, dim=0)

        train_acc = self.acc(preds, targets).item()
        train_auroc = self.auroc(preds, targets).item()

        print("Train - loss:", train_loss, "acc:", train_acc, "auroc:", train_auroc)
        
        # Print LoRA head statistics with detailed info
        if self.use_lora:
            stats = self.ia_lora.get_head_statistics()
            print(f"LoRA Head Avg Weights: {stats['head_avg_weight']}")
            print(f"LoRA Head Usage Ratio: {stats['head_usage_ratio']}")
            # Check if routing is working (weights should NOT be uniform)
            weights = stats['head_avg_weight']
            is_uniform = all(abs(w - 1.0/len(weights)) < 0.05 for w in weights)
            if is_uniform:
                print("⚠️  WARNING: Routing weights are nearly uniform! Router may not be learning.")
            else:
                print("✓ Routing weights show differentiation - router is learning!")
        
        self.training_step_outputs.clear()

    def on_validation_epoch_end(self):
        """End of validation epoch"""
        if not self.validation_step_outputs:
            return
        
        validation_step_outputs = self.validation_step_outputs
        valid_loss = Average([i["loss"] for i in validation_step_outputs]).item()
        preds = [item for output in validation_step_outputs for item in output["preds"]]
        targets = [item for output in validation_step_outputs for item in output["targets"]]
        preds = torch.stack(preds, dim=0)
        targets = torch.stack(targets, dim=0)

        self.best_acc = self.acc(preds, targets).item()
        self.best_auroc = self.auroc(preds, targets).item()
        self.best_real_f1score = self.f1score(preds, targets).item()
        self.best_real_recall = self.recall(preds, targets).item()
        self.best_real_precision = self.precisions(preds, targets).item()

        self.best_fake_f1score = self.f1score(Opposite(preds), Opposite(targets)).item()
        self.best_fake_recall = self.recall(Opposite(preds), Opposite(targets)).item()
        self.best_fake_precision = self.precisions(Opposite(preds), Opposite(targets)).item()

        self.best_loss = valid_loss
        print("Valid loss:", self.best_loss, "acc:", self.best_acc, "auroc:", self.best_auroc,
              "real_f1score:", self.best_real_f1score, "real_recall:", self.best_real_recall,
              "real_precision:", self.best_real_precision, "fake_f1score:", self.best_fake_f1score,
              "fake_recall:", self.best_fake_recall, "fake_precision:", self.best_fake_precision)
        
        self.validation_step_outputs.clear()

    def on_test_epoch_end(self):
        """End of test epoch"""
        if not self.test_step_outputs:
            return
        
        test_step_outputs = self.test_step_outputs
        test_loss = Average([i["loss"] for i in test_step_outputs]).item()
        preds = [item for output in test_step_outputs for item in output["preds"]]
        targets = [item for output in test_step_outputs for item in output["targets"]]

        preds = torch.stack(preds, dim=0)
        targets = torch.stack(targets, dim=0)

        test_acc = self.acc(preds, targets).item()
        test_auroc = self.auroc(preds, targets).item()
        test_real_f1score = self.f1score(preds, targets).item()
        test_real_recall = self.recall(preds, targets).item()
        test_real_precision = self.precisions(preds, targets).item()

        test_fake_f1score = self.f1score(Opposite(preds), Opposite(targets)).item()
        test_fake_recall = self.recall(Opposite(preds), Opposite(targets)).item()
        test_fake_precision = self.precisions(Opposite(preds), Opposite(targets)).item()

        self.log("test_acc", test_acc)
        self.log("test_auroc", test_auroc)
        self.log("test_real_f1score", test_real_f1score)
        self.log("test_real_recall", test_real_recall)
        self.log("test_real_precision", test_real_precision)
        self.log("test_fake_f1score", test_fake_f1score)
        self.log("test_fake_recall", test_fake_recall)
        self.log("test_fake_precision", test_fake_precision)
        
        self.test_step_outputs.clear()

    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler"""
        optimizer = Adam(
            self.parameters(),
            lr=self.learning_rate,
            betas=(0.5, 0.9),
            weight_decay=self.weight_decay
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": ReduceLROnPlateau(
                    optimizer, 
                    factor=0.5, 
                    patience=3,  # 3个epoch没改善就降低学习率
                    min_lr=1e-8
                    # 注意: ReduceLROnPlateau不支持verbose参数
                    # 学习率变化会通过LrLogger回调自动记录
                ),
                "monitor": "val_loss"
            }
        }
    
    def get_interpretable_outputs(self):
        """
        Get stored interpretable outputs for analysis
        
        Returns:
            Dictionary with routing weights and disentangled features
        """
        return {
            'routing_weights': self.routing_weights_buffer,
            'disentangled_features': self.disentangled_features_buffer
        }
    
    def clear_interpretable_buffers(self):
        """Clear interpretable output buffers"""
        self.routing_weights_buffer.clear()
        self.disentangled_features_buffer.clear()
