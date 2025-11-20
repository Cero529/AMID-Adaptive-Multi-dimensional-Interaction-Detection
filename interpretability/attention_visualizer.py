"""
Attention and Routing Weights Visualization Tools

This module provides comprehensive visualization tools for analyzing:
1. LoRA head routing weights across different samples
2. Disentangled feature distributions
3. Attention patterns in the model
4. Comparative analysis across fake types (FAFV, FARV, RAFV, RARV)

Author: Research Team
Date: 2024
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import os
from pathlib import Path


class AttentionVisualizer:
    """
    Comprehensive visualization tool for interpretable deepfake detection
    """
    
    def __init__(self, save_dir: str = "./visualizations"):
        """
        Args:
            save_dir: Directory to save visualization outputs
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 12
        
        # Color schemes
        self.head_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']  # Temporal, Spatial, Semantic
        self.fake_type_colors = {
            'FAFV': '#E74C3C',  # Red
            'FARV': '#F39C12',  # Orange
            'RAFV': '#3498DB',  # Blue
            'RARV': '#2ECC71'   # Green
        }
    
    def plot_routing_weights_distribution(
        self,
        routing_weights: torch.Tensor,
        labels: torch.Tensor,
        fake_types: Optional[List[str]] = None,
        save_name: str = "routing_weights_dist.png"
    ):
        """
        Plot distribution of routing weights across different sample types
        
        Args:
            routing_weights: Routing weights [N, num_heads]
            labels: Binary labels [N]
            fake_types: Optional list of fake types for each sample
            save_name: Filename to save the plot
        """
        if isinstance(routing_weights, torch.Tensor):
            routing_weights = routing_weights.cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        
        num_heads = routing_weights.shape[1]
        head_names = ['Temporal', 'Spatial', 'Semantic'][:num_heads]
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Distribution by Real/Fake
        ax = axes[0]
        real_mask = labels == 1
        fake_mask = labels == 0
        
        x = np.arange(num_heads)
        width = 0.35
        
        real_means = routing_weights[real_mask].mean(axis=0)
        fake_means = routing_weights[fake_mask].mean(axis=0)
        real_stds = routing_weights[real_mask].std(axis=0)
        fake_stds = routing_weights[fake_mask].std(axis=0)
        
        ax.bar(x - width/2, real_means, width, label='Real', 
               yerr=real_stds, capsize=5, color='#2ECC71', alpha=0.8)
        ax.bar(x + width/2, fake_means, width, label='Fake',
               yerr=fake_stds, capsize=5, color='#E74C3C', alpha=0.8)
        
        ax.set_xlabel('LoRA Head', fontsize=14, fontweight='bold')
        ax.set_ylabel('Average Routing Weight', fontsize=14, fontweight='bold')
        ax.set_title('Routing Weights: Real vs Fake', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(head_names)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Distribution by Fake Type (if available)
        ax = axes[1]
        if fake_types is not None:
            unique_types = sorted(set(fake_types))
            x = np.arange(num_heads)
            width = 0.8 / len(unique_types)
            
            for i, fake_type in enumerate(unique_types):
                type_mask = np.array([ft == fake_type for ft in fake_types])
                type_means = routing_weights[type_mask].mean(axis=0)
                type_stds = routing_weights[type_mask].std(axis=0)
                
                ax.bar(x + i * width - 0.4 + width/2, type_means, width,
                       label=fake_type, yerr=type_stds, capsize=3,
                       color=self.fake_type_colors.get(fake_type, '#95A5A6'),
                       alpha=0.8)
            
            ax.set_xlabel('LoRA Head', fontsize=14, fontweight='bold')
            ax.set_ylabel('Average Routing Weight', fontsize=14, fontweight='bold')
            ax.set_title('Routing Weights by Fake Type', fontsize=16, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(head_names)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
        else:
            # Plot violin plot for each head
            data_to_plot = [routing_weights[:, i] for i in range(num_heads)]
            parts = ax.violinplot(data_to_plot, positions=range(num_heads),
                                 showmeans=True, showmedians=True)
            
            for i, pc in enumerate(parts['bodies']):
                pc.set_facecolor(self.head_colors[i])
                pc.set_alpha(0.7)
            
            ax.set_xlabel('LoRA Head', fontsize=14, fontweight='bold')
            ax.set_ylabel('Routing Weight', fontsize=14, fontweight='bold')
            ax.set_title('Routing Weight Distribution', fontsize=16, fontweight='bold')
            ax.set_xticks(range(num_heads))
            ax.set_xticklabels(head_names)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved routing weights distribution to {self.save_dir / save_name}")
    
    def plot_routing_heatmap(
        self,
        routing_weights: torch.Tensor,
        sample_ids: Optional[List[str]] = None,
        save_name: str = "routing_heatmap.png"
    ):
        """
        Plot heatmap of routing weights for individual samples
        
        Args:
            routing_weights: Routing weights [N, num_heads]
            sample_ids: Optional list of sample identifiers
            save_name: Filename to save the plot
        """
        if isinstance(routing_weights, torch.Tensor):
            routing_weights = routing_weights.cpu().numpy()
        
        num_samples, num_heads = routing_weights.shape
        head_names = ['Temporal', 'Spatial', 'Semantic'][:num_heads]
        
        # Limit to first 50 samples for readability
        if num_samples > 50:
            routing_weights = routing_weights[:50]
            num_samples = 50
            if sample_ids:
                sample_ids = sample_ids[:50]
        
        fig, ax = plt.subplots(figsize=(10, max(8, num_samples * 0.3)))
        
        # Create heatmap
        im = ax.imshow(routing_weights, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
        
        # Set ticks
        ax.set_xticks(np.arange(num_heads))
        ax.set_yticks(np.arange(num_samples))
        ax.set_xticklabels(head_names, fontsize=12, fontweight='bold')
        
        if sample_ids:
            ax.set_yticklabels(sample_ids, fontsize=8)
        else:
            ax.set_yticklabels([f'Sample {i+1}' for i in range(num_samples)], fontsize=8)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Routing Weight', rotation=270, labelpad=20, fontsize=12, fontweight='bold')
        
        # Add title
        ax.set_title('LoRA Head Routing Weights per Sample', fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('LoRA Head', fontsize=14, fontweight='bold')
        ax.set_ylabel('Sample', fontsize=14, fontweight='bold')
        
        # Add grid
        ax.set_xticks(np.arange(num_heads + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(num_samples + 1) - 0.5, minor=True)
        ax.grid(which='minor', color='white', linestyle='-', linewidth=2)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved routing heatmap to {self.save_dir / save_name}")
    
    def plot_disentangled_features_tsne(
        self,
        temporal_features: torch.Tensor,
        spatial_features: torch.Tensor,
        semantic_features: torch.Tensor,
        labels: torch.Tensor,
        save_name: str = "disentangled_tsne.png"
    ):
        """
        Plot t-SNE visualization of disentangled features
        
        Args:
            temporal_features: Temporal features [N, D]
            spatial_features: Spatial features [N, D]
            semantic_features: Semantic features [N, D]
            labels: Binary labels [N]
            save_name: Filename to save the plot
        """
        from sklearn.manifold import TSNE
        
        # Convert to numpy
        if isinstance(temporal_features, torch.Tensor):
            temporal_features = temporal_features.cpu().numpy()
        if isinstance(spatial_features, torch.Tensor):
            spatial_features = spatial_features.cpu().numpy()
        if isinstance(semantic_features, torch.Tensor):
            semantic_features = semantic_features.cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        
        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        
        temporal_2d = tsne.fit_transform(temporal_features)
        spatial_2d = tsne.fit_transform(spatial_features)
        semantic_2d = tsne.fit_transform(semantic_features)
        
        # Plot
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        features_2d = [temporal_2d, spatial_2d, semantic_2d]
        titles = ['Temporal Features', 'Spatial Features', 'Semantic Features']
        
        for ax, feat_2d, title in zip(axes, features_2d, titles):
            # Plot real samples
            real_mask = labels == 1
            ax.scatter(feat_2d[real_mask, 0], feat_2d[real_mask, 1],
                      c='#2ECC71', label='Real', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
            
            # Plot fake samples
            fake_mask = labels == 0
            ax.scatter(feat_2d[fake_mask, 0], feat_2d[fake_mask, 1],
                      c='#E74C3C', label='Fake', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
            
            ax.set_title(title, fontsize=14, fontweight='bold')
            ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
            ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('t-SNE Visualization of Disentangled Features', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved disentangled features t-SNE to {self.save_dir / save_name}")
    
    def plot_head_activation_by_fake_type(
        self,
        routing_weights: Dict[str, torch.Tensor],
        save_name: str = "head_activation_by_type.png"
    ):
        """
        Plot head activation patterns for different fake types
        
        Args:
            routing_weights: Dict mapping fake type to routing weights [N, num_heads]
            save_name: Filename to save the plot
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        fake_types = list(routing_weights.keys())
        num_heads = routing_weights[fake_types[0]].shape[1]
        head_names = ['Temporal', 'Spatial', 'Semantic'][:num_heads]
        
        # Prepare data
        data = []
        for fake_type in fake_types:
            weights = routing_weights[fake_type]
            if isinstance(weights, torch.Tensor):
                weights = weights.cpu().numpy()
            data.append(weights.mean(axis=0))
        
        data = np.array(data)  # [num_types, num_heads]
        
        # Create grouped bar chart
        x = np.arange(len(fake_types))
        width = 0.25
        
        for i in range(num_heads):
            offset = (i - num_heads/2 + 0.5) * width
            ax.bar(x + offset, data[:, i], width, label=head_names[i],
                   color=self.head_colors[i], alpha=0.8)
        
        ax.set_xlabel('Fake Type', fontsize=14, fontweight='bold')
        ax.set_ylabel('Average Routing Weight', fontsize=14, fontweight='bold')
        ax.set_title('LoRA Head Activation by Fake Type', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(fake_types, fontsize=12)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved head activation by fake type to {self.save_dir / save_name}")
    
    def plot_confusion_matrix_with_routing(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor,
        routing_weights: torch.Tensor,
        save_name: str = "confusion_with_routing.png"
    ):
        """
        Plot confusion matrix with average routing weights for each cell
        
        Args:
            predictions: Predicted labels [N]
            labels: True labels [N]
            routing_weights: Routing weights [N, num_heads]
            save_name: Filename to save the plot
        """
        from sklearn.metrics import confusion_matrix
        
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        if isinstance(routing_weights, torch.Tensor):
            routing_weights = routing_weights.cpu().numpy()
        
        # Compute confusion matrix
        cm = confusion_matrix(labels, predictions)
        
        num_heads = routing_weights.shape[1]
        head_names = ['Temporal', 'Spatial', 'Semantic'][:num_heads]
        
        fig, axes = plt.subplots(1, num_heads + 1, figsize=(5 * (num_heads + 1), 5))
        
        # Plot confusion matrix
        ax = axes[0]
        im = ax.imshow(cm, cmap='Blues', aspect='auto')
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Fake', 'Real'], fontsize=12)
        ax.set_yticklabels(['Fake', 'Real'], fontsize=12)
        ax.set_xlabel('Predicted', fontsize=12, fontweight='bold')
        ax.set_ylabel('True', fontsize=12, fontweight='bold')
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        
        # Add text annotations
        for i in range(2):
            for j in range(2):
                text = ax.text(j, i, cm[i, j], ha="center", va="center",
                             color="white" if cm[i, j] > cm.max() / 2 else "black",
                             fontsize=16, fontweight='bold')
        
        plt.colorbar(im, ax=ax)
        
        # Plot average routing weights for each confusion matrix cell
        for head_idx in range(num_heads):
            ax = axes[head_idx + 1]
            
            # Compute average routing weight for each cell
            routing_cm = np.zeros((2, 2))
            for i in range(2):
                for j in range(2):
                    mask = (labels == i) & (predictions == j)
                    if mask.sum() > 0:
                        routing_cm[i, j] = routing_weights[mask, head_idx].mean()
            
            im = ax.imshow(routing_cm, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(['Fake', 'Real'], fontsize=12)
            ax.set_yticklabels(['Fake', 'Real'], fontsize=12)
            ax.set_xlabel('Predicted', fontsize=12, fontweight='bold')
            ax.set_ylabel('True', fontsize=12, fontweight='bold')
            ax.set_title(f'{head_names[head_idx]} Head Weight', fontsize=14, fontweight='bold')
            
            # Add text annotations
            for i in range(2):
                for j in range(2):
                    text = ax.text(j, i, f'{routing_cm[i, j]:.3f}', ha="center", va="center",
                                 color="white" if routing_cm[i, j] > 0.5 else "black",
                                 fontsize=14, fontweight='bold')
            
            plt.colorbar(im, ax=ax)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved confusion matrix with routing to {self.save_dir / save_name}")
    
    def generate_comprehensive_report(
        self,
        routing_weights: torch.Tensor,
        labels: torch.Tensor,
        predictions: torch.Tensor,
        disentangled_features: Optional[Dict[str, torch.Tensor]] = None,
        fake_types: Optional[List[str]] = None,
        save_prefix: str = "report"
    ):
        """
        Generate a comprehensive visualization report
        
        Args:
            routing_weights: Routing weights [N, num_heads]
            labels: True labels [N]
            predictions: Predicted labels [N]
            disentangled_features: Optional dict with temporal/spatial/semantic features
            fake_types: Optional list of fake types
            save_prefix: Prefix for saved files
        """
        print("\n" + "="*60)
        print("Generating Comprehensive Visualization Report")
        print("="*60)
        
        # 1. Routing weights distribution
        self.plot_routing_weights_distribution(
            routing_weights, labels, fake_types,
            save_name=f"{save_prefix}_routing_dist.png"
        )
        
        # 2. Routing heatmap
        self.plot_routing_heatmap(
            routing_weights,
            save_name=f"{save_prefix}_routing_heatmap.png"
        )
        
        # 3. Confusion matrix with routing
        self.plot_confusion_matrix_with_routing(
            predictions, labels, routing_weights,
            save_name=f"{save_prefix}_confusion_routing.png"
        )
        
        # 4. Disentangled features t-SNE (if available)
        if disentangled_features is not None:
            self.plot_disentangled_features_tsne(
                disentangled_features['temporal'],
                disentangled_features['spatial'],
                disentangled_features['semantic'],
                labels,
                save_name=f"{save_prefix}_disentangled_tsne.png"
            )
        
        # 5. Head activation by fake type (if available)
        if fake_types is not None:
            routing_by_type = {}
            for fake_type in set(fake_types):
                mask = np.array([ft == fake_type for ft in fake_types])
                routing_by_type[fake_type] = routing_weights[mask]
            
            self.plot_head_activation_by_fake_type(
                routing_by_type,
                save_name=f"{save_prefix}_head_activation.png"
            )
        
        print("="*60)
        print(f"✓ Report generated successfully in {self.save_dir}")
        print("="*60 + "\n")


if __name__ == "__main__":
    # Test visualization
    print("Testing Attention Visualizer...")
    
    # Generate dummy data
    num_samples = 100
    num_heads = 3
    
    routing_weights = torch.softmax(torch.randn(num_samples, num_heads), dim=1)
    labels = torch.randint(0, 2, (num_samples,))
    predictions = torch.randint(0, 2, (num_samples,))
    fake_types = np.random.choice(['FAFV', 'FARV', 'RAFV', 'RARV'], num_samples).tolist()
    
    disentangled_features = {
        'temporal': torch.randn(num_samples, 256),
        'spatial': torch.randn(num_samples, 256),
        'semantic': torch.randn(num_samples, 256)
    }
    
    # Create visualizer
    visualizer = AttentionVisualizer(save_dir="./test_visualizations")
    
    # Generate report
    visualizer.generate_comprehensive_report(
        routing_weights=routing_weights,
        labels=labels,
        predictions=predictions,
        disentangled_features=disentangled_features,
        fake_types=fake_types,
        save_prefix="test"
    )
    
    print("\n✓ Attention Visualizer test passed!")
