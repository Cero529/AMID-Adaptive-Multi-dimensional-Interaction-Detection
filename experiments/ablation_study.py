"""
Automated Ablation Study for Interpretable MRDF

This script performs comprehensive ablation studies to analyze:
1. Contribution of each LoRA head
2. Impact of disentangled encoder
3. Effect of different loss components
4. Comparison with baseline MRDF

Author: Research Team
Date: 2024
"""

import torch
import argparse
import json
import pandas as pd
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns

# Import models
import sys
sys.path.append('..')
from model.mrdf_interpretable import MRDF_Interpretable
from model.mrdf_ce import MRDF_CE
from dataset.fakeavceleb import FakeavcelebDataModule
from pytorch_lightning import Trainer


class AblationStudy:
    """
    Automated ablation study framework
    """
    
    def __init__(
        self,
        data_root: str,
        output_dir: str = "./ablation_results",
        gpus: int = 1,
        batch_size: int = 64
    ):
        """
        Args:
            data_root: Path to dataset
            output_dir: Directory to save results
            gpus: Number of GPUs
            batch_size: Batch size for training
        """
        self.data_root = data_root
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.gpus = gpus
        self.batch_size = batch_size
        
        self.results = []
    
    def run_experiment(
        self,
        config: Dict,
        experiment_name: str,
        train_fold: str = "train_1.txt",
        max_epochs: int = 30
    ) -> Dict:
        """
        Run single experiment with given configuration
        
        Args:
            config: Model configuration dict
            experiment_name: Name of the experiment
            train_fold: Training fold file
            max_epochs: Maximum training epochs
            
        Returns:
            Dictionary with results
        """
        print(f"\n{'='*60}")
        print(f"Running Experiment: {experiment_name}")
        print(f"{'='*60}")
        print(f"Configuration: {json.dumps(config, indent=2)}")
        
        # Create model
        model = MRDF_Interpretable(**config)
        
        # Create data module
        dm = FakeavcelebDataModule(
            root=self.data_root,
            train_fold=train_fold,
            batch_size=self.batch_size,
            num_workers=0  # Set to 0 for Windows compatibility
        )
        
        # Create trainer
        trainer = Trainer(
            max_epochs=max_epochs,
            accelerator="auto",
            devices=self.gpus,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=True
        )
        
        # Train
        trainer.fit(model, dm)
        
        # Test
        test_results = trainer.test(model, dm.test_dataloader())
        
        # Extract metrics
        results = {
            'experiment': experiment_name,
            'config': config,
            'test_acc': test_results[0]['test_acc'],
            'test_auroc': test_results[0]['test_auroc'],
            'test_real_f1': test_results[0]['test_real_f1score'],
            'test_fake_f1': test_results[0]['test_fake_f1score']
        }
        
        print(f"\nResults:")
        print(f"  ACC: {results['test_acc']:.4f}")
        print(f"  AUROC: {results['test_auroc']:.4f}")
        print(f"  Real F1: {results['test_real_f1']:.4f}")
        print(f"  Fake F1: {results['test_fake_f1']:.4f}")
        
        self.results.append(results)
        
        return results
    
    def ablation_lora_heads(self):
        """
        Ablation study on LoRA heads
        
        Tests:
        1. No LoRA
        2. Single head LoRA
        3. Two heads LoRA
        4. Three heads LoRA (full)
        """
        print("\n" + "="*60)
        print("ABLATION STUDY: LoRA Heads")
        print("="*60)
        
        base_config = {
            'learning_rate': 1e-3,
            'weight_decay': 1e-4,
            'use_disentangle': False  # Isolate LoRA effect
        }
        
        # 1. No LoRA
        config = {**base_config, 'use_lora': False}
        self.run_experiment(config, "No_LoRA")
        
        # 2. Single head
        config = {**base_config, 'use_lora': True, 'lora_num_heads': 1}
        self.run_experiment(config, "LoRA_1_Head")
        
        # 3. Two heads
        config = {**base_config, 'use_lora': True, 'lora_num_heads': 2}
        self.run_experiment(config, "LoRA_2_Heads")
        
        # 4. Three heads (full)
        config = {**base_config, 'use_lora': True, 'lora_num_heads': 3}
        self.run_experiment(config, "LoRA_3_Heads")
    
    def ablation_disentangled_encoder(self):
        """
        Ablation study on disentangled encoder
        
        Tests:
        1. No disentanglement
        2. With disentanglement (no reconstruction)
        3. With disentanglement (with reconstruction)
        """
        print("\n" + "="*60)
        print("ABLATION STUDY: Disentangled Encoder")
        print("="*60)
        
        base_config = {
            'learning_rate': 1e-3,
            'weight_decay': 1e-4,
            'use_lora': False  # Isolate disentanglement effect
        }
        
        # 1. No disentanglement
        config = {**base_config, 'use_disentangle': False}
        self.run_experiment(config, "No_Disentangle")
        
        # 2. With disentanglement (no reconstruction)
        config = {
            **base_config,
            'use_disentangle': True,
            'recon_weight': 0.0
        }
        self.run_experiment(config, "Disentangle_No_Recon")
        
        # 3. With disentanglement (with reconstruction)
        config = {
            **base_config,
            'use_disentangle': True,
            'recon_weight': 0.1
        }
        self.run_experiment(config, "Disentangle_With_Recon")
    
    def ablation_loss_components(self):
        """
        Ablation study on loss components
        
        Tests different combinations of loss weights
        """
        print("\n" + "="*60)
        print("ABLATION STUDY: Loss Components")
        print("="*60)
        
        base_config = {
            'learning_rate': 1e-3,
            'weight_decay': 1e-4,
            'use_lora': True,
            'lora_num_heads': 3,
            'use_disentangle': True
        }
        
        # 1. Only classification loss
        config = {
            **base_config,
            'lambda_ce': 1.0,
            'lambda_contrast': 0.0,
            'lambda_margin': 0.0,
            'lambda_disentangle': 0.0
        }
        self.run_experiment(config, "Only_CE_Loss")
        
        # 2. CE + Contrast
        config = {
            **base_config,
            'lambda_ce': 1.0,
            'lambda_contrast': 1.0,
            'lambda_margin': 0.0,
            'lambda_disentangle': 0.0
        }
        self.run_experiment(config, "CE_Contrast")
        
        # 3. CE + Contrast + Margin
        config = {
            **base_config,
            'lambda_ce': 1.0,
            'lambda_contrast': 1.0,
            'lambda_margin': 1.0,
            'lambda_disentangle': 0.0
        }
        self.run_experiment(config, "CE_Contrast_Margin")
        
        # 4. Full (all losses)
        config = {
            **base_config,
            'lambda_ce': 1.0,
            'lambda_contrast': 1.0,
            'lambda_margin': 1.0,
            'lambda_disentangle': 0.5
        }
        self.run_experiment(config, "Full_Loss")
    
    def ablation_lora_rank(self):
        """
        Ablation study on LoRA rank
        
        Tests different rank values
        """
        print("\n" + "="*60)
        print("ABLATION STUDY: LoRA Rank")
        print("="*60)
        
        base_config = {
            'learning_rate': 1e-3,
            'weight_decay': 1e-4,
            'use_lora': True,
            'lora_num_heads': 3,
            'use_disentangle': False
        }
        
        for rank in [4, 8, 16, 32]:
            config = {**base_config, 'lora_rank': rank}
            self.run_experiment(config, f"LoRA_Rank_{rank}")
    
    def full_model_comparison(self):
        """
        Compare full model with baseline MRDF
        """
        print("\n" + "="*60)
        print("FULL MODEL COMPARISON")
        print("="*60)
        
        # Full interpretable model
        config = {
            'learning_rate': 1e-3,
            'weight_decay': 1e-4,
            'use_lora': True,
            'lora_rank': 8,
            'lora_num_heads': 3,
            'use_disentangle': True,
            'lambda_ce': 1.0,
            'lambda_contrast': 1.0,
            'lambda_margin': 1.0,
            'lambda_disentangle': 0.5
        }
        self.run_experiment(config, "Full_Interpretable_Model")
    
    def save_results(self):
        """Save results to CSV and JSON"""
        # Save to CSV
        df = pd.DataFrame(self.results)
        csv_path = self.output_dir / "ablation_results.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n✓ Results saved to {csv_path}")
        
        # Save to JSON
        json_path = self.output_dir / "ablation_results.json"
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"✓ Results saved to {json_path}")
    
    def visualize_results(self):
        """Generate visualization of ablation results"""
        df = pd.DataFrame(self.results)
        
        # Plot 1: Comparison of all experiments
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        metrics = ['test_acc', 'test_auroc', 'test_real_f1', 'test_fake_f1']
        titles = ['Accuracy', 'AUROC', 'Real F1-Score', 'Fake F1-Score']
        
        for ax, metric, title in zip(axes.flat, metrics, titles):
            df_sorted = df.sort_values(metric, ascending=False)
            ax.barh(df_sorted['experiment'], df_sorted[metric], color='skyblue')
            ax.set_xlabel(title, fontsize=12, fontweight='bold')
            ax.set_title(f'{title} Comparison', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "ablation_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Visualization saved to {self.output_dir / 'ablation_comparison.png'}")
        
        # Plot 2: Radar chart for top models
        self.plot_radar_chart(df)
    
    def plot_radar_chart(self, df: pd.DataFrame):
        """Plot radar chart comparing top models"""
        from math import pi
        
        # Select top 5 models by accuracy
        top_models = df.nlargest(5, 'test_acc')
        
        categories = ['ACC', 'AUROC', 'Real F1', 'Fake F1']
        N = len(categories)
        
        angles = [n / float(N) * 2 * pi for n in range(N)]
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        for idx, row in top_models.iterrows():
            values = [
                row['test_acc'],
                row['test_auroc'],
                row['test_real_f1'],
                row['test_fake_f1']
            ]
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=2, label=row['experiment'])
            ax.fill(angles, values, alpha=0.15)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=12)
        ax.set_ylim(0, 1)
        ax.set_title('Top 5 Models Comparison', fontsize=16, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "radar_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Radar chart saved to {self.output_dir / 'radar_comparison.png'}")
    
    def run_full_ablation(self):
        """Run complete ablation study"""
        print("\n" + "="*80)
        print(" " * 20 + "COMPREHENSIVE ABLATION STUDY")
        print("="*80)
        
        # Run all ablation studies
        self.ablation_lora_heads()
        self.ablation_disentangled_encoder()
        self.ablation_loss_components()
        self.ablation_lora_rank()
        self.full_model_comparison()
        
        # Save and visualize results
        self.save_results()
        self.visualize_results()
        
        print("\n" + "="*80)
        print(" " * 20 + "ABLATION STUDY COMPLETE")
        print("="*80)
        print(f"\nResults saved to: {self.output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Ablation Study for Interpretable MRDF")
    parser.add_argument("--data_root", type=str, required=True,
                       help="Path to FakeAVCeleb dataset")
    parser.add_argument("--output_dir", type=str, default="./ablation_results",
                       help="Directory to save results")
    parser.add_argument("--gpus", type=int, default=1,
                       help="Number of GPUs")
    parser.add_argument("--batch_size", type=int, default=64,
                       help="Batch size")
    parser.add_argument("--max_epochs", type=int, default=30,
                       help="Maximum training epochs per experiment")
    parser.add_argument("--study_type", type=str, default="full",
                       choices=["full", "lora", "disentangle", "loss", "rank"],
                       help="Type of ablation study to run")
    
    args = parser.parse_args()
    
    # Create ablation study
    study = AblationStudy(
        data_root=args.data_root,
        output_dir=args.output_dir,
        gpus=args.gpus,
        batch_size=args.batch_size
    )
    
    # Run selected study
    if args.study_type == "full":
        study.run_full_ablation()
    elif args.study_type == "lora":
        study.ablation_lora_heads()
        study.save_results()
        study.visualize_results()
    elif args.study_type == "disentangle":
        study.ablation_disentangled_encoder()
        study.save_results()
        study.visualize_results()
    elif args.study_type == "loss":
        study.ablation_loss_components()
        study.save_results()
        study.visualize_results()
    elif args.study_type == "rank":
        study.ablation_lora_rank()
        study.save_results()
        study.visualize_results()


if __name__ == "__main__":
    main()
