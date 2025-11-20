"""
Grad-CAM for Audio-Visual Deepfake Detection

This module implements Grad-CAM (Gradient-weighted Class Activation Mapping)
for both audio and visual modalities to provide interpretable explanations
of model predictions.

Features:
1. Visual Grad-CAM: Highlights important regions in video frames
2. Audio Grad-CAM: Highlights important time-frequency regions in spectrograms
3. Multi-modal fusion visualization
4. Comparative analysis across different fake types

Author: Research Team
Date: 2024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2
from typing import Optional, Tuple, List, Dict
from pathlib import Path


class GradCAM:
    """
    Base Grad-CAM implementation
    """
    
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        """
        Args:
            model: The model to explain
            target_layer: The layer to compute gradients from
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Hook to save forward activations"""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Hook to save backward gradients"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate Class Activation Map
        
        Args:
            input_tensor: Input to the model
            target_class: Target class for gradient computation (None for predicted class)
            
        Returns:
            CAM heatmap [H, W] normalized to [0, 1]
        """
        # Forward pass
        self.model.eval()
        output = self.model(input_tensor)
        
        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1)
        
        # Backward pass
        self.model.zero_grad()
        class_loss = output[0, target_class]
        class_loss.backward()
        
        # Compute CAM
        gradients = self.gradients[0]  # [C, H, W] or [C, T, F]
        activations = self.activations[0]  # [C, H, W] or [C, T, F]
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=tuple(range(1, len(gradients.shape))))  # [C]
        
        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU and normalize
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy()


class AudioVisualGradCAM:
    """
    Grad-CAM for Audio-Visual Deepfake Detection
    
    Provides interpretable visualizations for both audio and visual modalities
    """
    
    def __init__(
        self,
        model: nn.Module,
        audio_target_layer: nn.Module,
        visual_target_layer: nn.Module,
        save_dir: str = "./gradcam_visualizations"
    ):
        """
        Args:
            model: The interpretable MRDF model
            audio_target_layer: Target layer for audio Grad-CAM
            visual_target_layer: Target layer for visual Grad-CAM
            save_dir: Directory to save visualizations
        """
        self.model = model
        self.audio_gradcam = GradCAM(model, audio_target_layer)
        self.visual_gradcam = GradCAM(model, visual_target_layer)
        
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def visualize_video_frame(
        self,
        frame: np.ndarray,
        cam: np.ndarray,
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Overlay CAM heatmap on video frame
        
        Args:
            frame: Original frame [H, W, 3] in range [0, 255]
            cam: CAM heatmap [H, W] in range [0, 1]
            alpha: Transparency of overlay
            
        Returns:
            Overlaid image [H, W, 3]
        """
        # Resize CAM to match frame size
        h, w = frame.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        
        # Convert CAM to heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Ensure frame is in correct format
        if frame.max() <= 1.0:
            frame = (frame * 255).astype(np.uint8)
        
        # Overlay
        overlaid = cv2.addWeighted(frame, 1 - alpha, heatmap, alpha, 0)
        
        return overlaid
    
    def visualize_audio_spectrogram(
        self,
        spectrogram: np.ndarray,
        cam: np.ndarray,
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Overlay CAM heatmap on audio spectrogram
        
        Args:
            spectrogram: Original spectrogram [T, F]
            cam: CAM heatmap [T, F] in range [0, 1]
            alpha: Transparency of overlay
            
        Returns:
            Overlaid spectrogram visualization
        """
        # Normalize spectrogram for visualization
        spec_norm = (spectrogram - spectrogram.min()) / (spectrogram.max() - spectrogram.min() + 1e-8)
        spec_img = np.uint8(255 * spec_norm)
        spec_img = cv2.applyColorMap(spec_img, cv2.COLORMAP_VIRIDIS)
        
        # Resize CAM to match spectrogram size
        cam_resized = cv2.resize(cam, (spectrogram.shape[1], spectrogram.shape[0]))
        
        # Convert CAM to heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        
        # Overlay
        overlaid = cv2.addWeighted(spec_img, 1 - alpha, heatmap, alpha, 0)
        
        return overlaid
    
    def generate_multimodal_visualization(
        self,
        video_frames: List[np.ndarray],
        audio_spectrogram: np.ndarray,
        video_cams: List[np.ndarray],
        audio_cam: np.ndarray,
        prediction: str,
        confidence: float,
        save_name: str = "multimodal_gradcam.png"
    ):
        """
        Generate comprehensive multi-modal Grad-CAM visualization
        
        Args:
            video_frames: List of video frames
            audio_spectrogram: Audio spectrogram
            video_cams: List of CAM heatmaps for video frames
            audio_cam: CAM heatmap for audio
            prediction: Model prediction ('Real' or 'Fake')
            confidence: Prediction confidence
            save_name: Filename to save
        """
        num_frames = len(video_frames)
        
        # Create figure
        fig = plt.figure(figsize=(20, 10))
        gs = fig.add_gridspec(3, num_frames, hspace=0.3, wspace=0.2)
        
        # Row 1: Original video frames
        for i, frame in enumerate(video_frames):
            ax = fig.add_subplot(gs[0, i])
            ax.imshow(frame)
            ax.set_title(f'Frame {i+1}', fontsize=10, fontweight='bold')
            ax.axis('off')
        
        # Row 2: Video frames with Grad-CAM
        for i, (frame, cam) in enumerate(zip(video_frames, video_cams)):
            ax = fig.add_subplot(gs[1, i])
            overlaid = self.visualize_video_frame(frame, cam)
            ax.imshow(overlaid)
            ax.set_title(f'Grad-CAM {i+1}', fontsize=10, fontweight='bold')
            ax.axis('off')
        
        # Row 3: Audio spectrogram and Grad-CAM
        ax_audio_orig = fig.add_subplot(gs[2, :num_frames//2])
        ax_audio_orig.imshow(audio_spectrogram, aspect='auto', origin='lower', cmap='viridis')
        ax_audio_orig.set_title('Audio Spectrogram', fontsize=12, fontweight='bold')
        ax_audio_orig.set_xlabel('Time', fontsize=10)
        ax_audio_orig.set_ylabel('Frequency', fontsize=10)
        
        ax_audio_cam = fig.add_subplot(gs[2, num_frames//2:])
        overlaid_audio = self.visualize_audio_spectrogram(audio_spectrogram, audio_cam)
        ax_audio_cam.imshow(overlaid_audio, aspect='auto', origin='lower')
        ax_audio_cam.set_title('Audio Grad-CAM', fontsize=12, fontweight='bold')
        ax_audio_cam.set_xlabel('Time', fontsize=10)
        ax_audio_cam.set_ylabel('Frequency', fontsize=10)
        
        # Add prediction info
        color = 'green' if prediction == 'Real' else 'red'
        fig.suptitle(f'Prediction: {prediction} (Confidence: {confidence:.2%})',
                    fontsize=16, fontweight='bold', color=color, y=0.98)
        
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved multi-modal Grad-CAM to {self.save_dir / save_name}")
    
    def compare_fake_types(
        self,
        samples_by_type: Dict[str, Dict],
        save_name: str = "gradcam_comparison.png"
    ):
        """
        Compare Grad-CAM visualizations across different fake types
        
        Args:
            samples_by_type: Dict mapping fake type to sample data
                            Each sample should have 'frame', 'cam', 'prediction', 'confidence'
            save_name: Filename to save
        """
        fake_types = list(samples_by_type.keys())
        num_types = len(fake_types)
        
        fig, axes = plt.subplots(2, num_types, figsize=(5*num_types, 10))
        
        for i, fake_type in enumerate(fake_types):
            sample = samples_by_type[fake_type]
            frame = sample['frame']
            cam = sample['cam']
            pred = sample['prediction']
            conf = sample['confidence']
            
            # Original frame
            axes[0, i].imshow(frame)
            axes[0, i].set_title(f'{fake_type}\nOriginal', fontsize=12, fontweight='bold')
            axes[0, i].axis('off')
            
            # Grad-CAM overlay
            overlaid = self.visualize_video_frame(frame, cam)
            axes[1, i].imshow(overlaid)
            color = 'green' if pred == 'Real' else 'red'
            axes[1, i].set_title(f'Grad-CAM\n{pred} ({conf:.2%})',
                               fontsize=12, fontweight='bold', color=color)
            axes[1, i].axis('off')
        
        plt.suptitle('Grad-CAM Comparison Across Fake Types',
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved Grad-CAM comparison to {self.save_dir / save_name}")
    
    def generate_temporal_attention_map(
        self,
        video_frames: List[np.ndarray],
        temporal_cams: List[np.ndarray],
        timestamps: List[float],
        save_name: str = "temporal_attention.png"
    ):
        """
        Visualize temporal attention across video frames
        
        Args:
            video_frames: List of video frames
            temporal_cams: List of temporal CAM heatmaps
            timestamps: List of timestamps for each frame
            save_name: Filename to save
        """
        num_frames = len(video_frames)
        
        fig, axes = plt.subplots(2, num_frames, figsize=(3*num_frames, 6))
        
        # Compute average attention for each frame
        avg_attentions = [cam.mean() for cam in temporal_cams]
        
        for i in range(num_frames):
            # Original frame
            axes[0, i].imshow(video_frames[i])
            axes[0, i].set_title(f't={timestamps[i]:.2f}s', fontsize=10)
            axes[0, i].axis('off')
            
            # Grad-CAM
            overlaid = self.visualize_video_frame(video_frames[i], temporal_cams[i])
            axes[1, i].imshow(overlaid)
            axes[1, i].set_title(f'Attn: {avg_attentions[i]:.3f}', fontsize=10)
            axes[1, i].axis('off')
        
        plt.suptitle('Temporal Attention Map', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved temporal attention map to {self.save_dir / save_name}")


class InterpretabilityAnalyzer:
    """
    Comprehensive interpretability analysis combining multiple techniques
    """
    
    def __init__(
        self,
        model: nn.Module,
        save_dir: str = "./interpretability_analysis"
    ):
        """
        Args:
            model: The interpretable MRDF model
            save_dir: Directory to save analysis results
        """
        self.model = model
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def analyze_feature_importance(
        self,
        sample: Dict,
        save_name: str = "feature_importance.png"
    ):
        """
        Analyze and visualize feature importance using integrated gradients
        
        Args:
            sample: Input sample dict with 'video', 'audio', 'mask'
            save_name: Filename to save
        """
        # This is a placeholder for integrated gradients implementation
        # Full implementation would compute integrated gradients
        pass
    
    def generate_counterfactual_explanation(
        self,
        sample: Dict,
        target_class: int,
        save_name: str = "counterfactual.png"
    ):
        """
        Generate counterfactual explanation
        
        Args:
            sample: Input sample
            target_class: Target class for counterfactual
            save_name: Filename to save
        """
        # This is a placeholder for counterfactual generation
        # Full implementation would use optimization to find minimal changes
        pass


if __name__ == "__main__":
    # Test Grad-CAM
    print("Testing Audio-Visual Grad-CAM...")
    
    # Create dummy model and data
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 64, 3, padding=1)
            self.fc = nn.Linear(64, 2)
        
        def forward(self, x):
            x = self.conv(x)
            x = F.adaptive_avg_pool2d(x, 1).squeeze()
            return self.fc(x)
    
    model = DummyModel()
    
    # Create Grad-CAM
    gradcam = GradCAM(model, model.conv)
    
    # Test with dummy input
    dummy_input = torch.randn(1, 3, 224, 224)
    cam = gradcam.generate_cam(dummy_input)
    
    print(f"CAM shape: {cam.shape}")
    print(f"CAM range: [{cam.min():.3f}, {cam.max():.3f}]")
    
    print("\n✓ Grad-CAM test passed!")
