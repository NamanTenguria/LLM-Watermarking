"""
Utility functions for LLM watermarking.

This module contains utility functions for visualization, analysis, and
other helper functions used throughout the watermarking project.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Optional, Dict, Any
import logging
from pathlib import Path
import json

logger = logging.getLogger(__name__)

def create_visualization(
    regular_ppls: List[float],
    regular_z_scores: List[float],
    watermarked_ppls: List[float],
    watermarked_z_scores: List[float],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8),
    alpha: float = 0.7,
    marker_size: int = 50
) -> plt.Figure:
    """
    Create a scatter plot comparing perplexity and Z-scores for regular and watermarked text.
    
    Args:
        regular_ppls: Perplexity scores for regular text
        regular_z_scores: Z-scores for regular text
        watermarked_ppls: Perplexity scores for watermarked text
        watermarked_z_scores: Z-scores for watermarked text
        save_path: Path to save the plot (optional)
        figsize: Figure size
        alpha: Transparency of points
        marker_size: Size of markers
        
    Returns:
        Matplotlib figure object
    """
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create scatter plot
    ax.scatter(
        regular_ppls, regular_z_scores,
        label="Regular Text", alpha=alpha, s=marker_size,
        color='#1f77b4', edgecolors='black', linewidth=0.5
    )
    ax.scatter(
        watermarked_ppls, watermarked_z_scores,
        label="Watermarked Text", alpha=alpha, s=marker_size,
        color='#ff7f0e', edgecolors='black', linewidth=0.5
    )
    
    # Add threshold line
    ax.axhline(y=2.0, color='red', linestyle='--', alpha=0.7, label='Detection Threshold (Z=2.0)')
    
    # Customize plot
    ax.set_xlabel("Perplexity", fontsize=14, fontweight='bold')
    ax.set_ylabel("Z-score", fontsize=14, fontweight='bold')
    ax.set_title("Perplexity vs Z-score Analysis", fontsize=16, fontweight='bold')
    ax.legend(fontsize=12, loc='upper right')
    ax.grid(True, alpha=0.3)
    
    # Add statistics text
    stats_text = f"""Statistics:
Regular: μ_Z={np.mean(regular_z_scores):.2f}, σ_Z={np.std(regular_z_scores):.2f}
Watermarked: μ_Z={np.mean(watermarked_z_scores):.2f}, σ_Z={np.std(watermarked_z_scores):.2f}
Separation: {np.mean(watermarked_z_scores) - np.mean(regular_z_scores):.2f}"""
    
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    return fig

def create_distribution_plot(
    regular_z_scores: List[float],
    watermarked_z_scores: List[float],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6)
) -> plt.Figure:
    """
    Create a distribution plot comparing Z-scores for regular and watermarked text.
    
    Args:
        regular_z_scores: Z-scores for regular text
        watermarked_z_scores: Z-scores for watermarked text
        save_path: Path to save the plot (optional)
        figsize: Figure size
        
    Returns:
        Matplotlib figure object
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Histogram
    ax1.hist(regular_z_scores, bins=30, alpha=0.7, label="Regular", color='#1f77b4', density=True)
    ax1.hist(watermarked_z_scores, bins=30, alpha=0.7, label="Watermarked", color='#ff7f0e', density=True)
    ax1.axvline(x=2.0, color='red', linestyle='--', alpha=0.7, label='Threshold')
    ax1.set_xlabel("Z-score", fontsize=12)
    ax1.set_ylabel("Density", fontsize=12)
    ax1.set_title("Z-score Distribution", fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Box plot
    data = [regular_z_scores, watermarked_z_scores]
    labels = ['Regular', 'Watermarked']
    ax2.boxplot(data, labels=labels)
    ax2.axhline(y=2.0, color='red', linestyle='--', alpha=0.7, label='Threshold')
    ax2.set_ylabel("Z-score", fontsize=12)
    ax2.set_title("Z-score Box Plot", fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Distribution plot saved to {save_path}")
    
    return fig

def calculate_metrics(
    regular_ppls: List[float],
    regular_z_scores: List[float],
    watermarked_ppls: List[float],
    watermarked_z_scores: List[float],
    threshold: float = 2.0
) -> Dict[str, float]:
    """
    Calculate comprehensive metrics for watermarking evaluation.
    
    Args:
        regular_ppls: Perplexity scores for regular text
        regular_z_scores: Z-scores for regular text
        watermarked_ppls: Perplexity scores for watermarked text
        watermarked_z_scores: Z-scores for watermarked text
        threshold: Z-score threshold for detection
        
    Returns:
        Dictionary with calculated metrics
    """
    metrics = {
        # Perplexity metrics
        'regular_ppl_mean': np.mean(regular_ppls),
        'regular_ppl_std': np.std(regular_ppls),
        'watermarked_ppl_mean': np.mean(watermarked_ppls),
        'watermarked_ppl_std': np.std(watermarked_ppls),
        'ppl_increase': np.mean(watermarked_ppls) - np.mean(regular_ppls),
        'ppl_increase_percent': ((np.mean(watermarked_ppls) - np.mean(regular_ppls)) / np.mean(regular_ppls)) * 100,
        
        # Z-score metrics
        'regular_z_mean': np.mean(regular_z_scores),
        'regular_z_std': np.std(regular_z_scores),
        'watermarked_z_mean': np.mean(watermarked_z_scores),
        'watermarked_z_std': np.std(watermarked_z_scores),
        'z_separation': np.mean(watermarked_z_scores) - np.mean(regular_z_scores),
        
        # Detection metrics
        'detection_rate': np.mean(np.array(watermarked_z_scores) > threshold),
        'false_positive_rate': np.mean(np.array(regular_z_scores) > threshold),
        'true_negative_rate': np.mean(np.array(regular_z_scores) <= threshold),
        'false_negative_rate': np.mean(np.array(watermarked_z_scores) <= threshold),
        
        # Additional metrics
        'threshold': threshold,
        'num_samples_regular': len(regular_z_scores),
        'num_samples_watermarked': len(watermarked_z_scores)
    }
    
    # Calculate F1 score
    precision = metrics['detection_rate'] / (metrics['detection_rate'] + metrics['false_positive_rate'])
    recall = metrics['detection_rate']
    metrics['f1_score'] = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return metrics

def print_metrics_summary(metrics: Dict[str, float]):
    """
    Print a formatted summary of the metrics.
    
    Args:
        metrics: Dictionary with calculated metrics
    """
    print("\n" + "="*60)
    print("WATERMARKING EVALUATION METRICS")
    print("="*60)
    
    print(f"\n📊 PERPLEXITY ANALYSIS:")
    print(f"  Regular Text:     {metrics['regular_ppl_mean']:.2f} ± {metrics['regular_ppl_std']:.2f}")
    print(f"  Watermarked Text: {metrics['watermarked_ppl_mean']:.2f} ± {metrics['watermarked_ppl_std']:.2f}")
    print(f"  Increase:         {metrics['ppl_increase']:.2f} ({metrics['ppl_increase_percent']:.1f}%)")
    
    print(f"\n🎯 Z-SCORE ANALYSIS:")
    print(f"  Regular Text:     {metrics['regular_z_mean']:.2f} ± {metrics['regular_z_std']:.2f}")
    print(f"  Watermarked Text: {metrics['watermarked_z_mean']:.2f} ± {metrics['watermarked_z_std']:.2f}")
    print(f"  Separation:       {metrics['z_separation']:.2f}")
    
    print(f"\n🔍 DETECTION PERFORMANCE (Threshold: {metrics['threshold']}):")
    print(f"  Detection Rate (TPR):      {metrics['detection_rate']:.1%}")
    print(f"  False Positive Rate (FPR): {metrics['false_positive_rate']:.1%}")
    print(f"  True Negative Rate (TNR):  {metrics['true_negative_rate']:.1%}")
    print(f"  False Negative Rate (FNR): {metrics['false_negative_rate']:.1%}")
    print(f"  F1 Score:                  {metrics['f1_score']:.3f}")
    
    print(f"\n📈 SAMPLE SIZES:")
    print(f"  Regular Samples:     {metrics['num_samples_regular']}")
    print(f"  Watermarked Samples: {metrics['num_samples_watermarked']}")
    
    print("="*60)

def save_results(
    metrics: Dict[str, float],
    regular_ppls: List[float],
    regular_z_scores: List[float],
    watermarked_ppls: List[float],
    watermarked_z_scores: List[float],
    save_dir: str = "output"
):
    """
    Save results to files.
    
    Args:
        metrics: Dictionary with calculated metrics
        regular_ppls: Perplexity scores for regular text
        regular_z_scores: Z-scores for regular text
        watermarked_ppls: Perplexity scores for watermarked text
        watermarked_z_scores: Z-scores for watermarked text
        save_dir: Directory to save results
    """
    save_path = Path(save_dir)
    save_path.mkdir(exist_ok=True)
    
    # Save metrics as JSON
    metrics_path = save_path / "metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")
    
    # Save raw data as JSON
    data = {
        'regular_ppls': regular_ppls,
        'regular_z_scores': regular_z_scores,
        'watermarked_ppls': watermarked_ppls,
        'watermarked_z_scores': watermarked_z_scores
    }
    
    data_path = save_path / "raw_data.json"
    with open(data_path, 'w') as f:
        json.dump(data, f, indent=2)
    logger.info(f"Raw data saved to {data_path}")

def load_results(save_dir: str = "output") -> Tuple[Dict[str, float], Dict[str, List[float]]]:
    """
    Load previously saved results.
    
    Args:
        save_dir: Directory containing saved results
        
    Returns:
        Tuple of (metrics, raw_data)
    """
    save_path = Path(save_dir)
    
    # Load metrics
    metrics_path = save_path / "metrics.json"
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    # Load raw data
    data_path = save_path / "raw_data.json"
    with open(data_path, 'r') as f:
        raw_data = json.load(f)
    
    logger.info(f"Results loaded from {save_path}")
    return metrics, raw_data

def create_comprehensive_report(
    metrics: Dict[str, float],
    save_path: Optional[str] = None
) -> str:
    """
    Create a comprehensive text report of the watermarking evaluation.
    
    Args:
        metrics: Dictionary with calculated metrics
        save_path: Path to save the report (optional)
        
    Returns:
        Report text
    """
    report = f"""
LLM Watermarking Evaluation Report
{'='*50}

EXECUTIVE SUMMARY:
The watermarking implementation shows {'excellent' if metrics['f1_score'] > 0.9 else 'good' if metrics['f1_score'] > 0.7 else 'moderate'} performance
with an F1 score of {metrics['f1_score']:.3f}. The Z-score separation of {metrics['z_separation']:.2f} indicates
{'strong' if metrics['z_separation'] > 5 else 'moderate' if metrics['z_separation'] > 2 else 'weak'} watermark signal.

DETAILED ANALYSIS:

1. TEXT QUALITY IMPACT:
   - Perplexity increase: {metrics['ppl_increase']:.2f} ({metrics['ppl_increase_percent']:.1f}%)
   - This indicates {'minimal' if metrics['ppl_increase_percent'] < 10 else 'moderate' if metrics['ppl_increase_percent'] < 25 else 'significant'} impact on text quality

2. WATERMARK DETECTION:
   - Detection Rate: {metrics['detection_rate']:.1%} (True Positive Rate)
   - False Positive Rate: {metrics['false_positive_rate']:.1%}
   - Z-score separation: {metrics['z_separation']:.2f}

3. STATISTICAL SIGNIFICANCE:
   - Regular text Z-score: {metrics['regular_z_mean']:.2f} ± {metrics['regular_z_std']:.2f}
   - Watermarked text Z-score: {metrics['watermarked_z_mean']:.2f} ± {metrics['watermarked_z_std']:.2f}

4. PRACTICAL IMPLICATIONS:
   - The watermarking system can reliably distinguish between watermarked and non-watermarked text
   - The quality degradation is {'acceptable' if metrics['ppl_increase_percent'] < 15 else 'concerning'}
   - Recommended threshold: {metrics['threshold']} (current setting)

RECOMMENDATIONS:
- {'Consider reducing delta parameter' if metrics['ppl_increase_percent'] > 20 else 'Current parameters are well-balanced'}
- {'Increase gamma parameter' if metrics['z_separation'] < 3 else 'Gamma parameter is appropriate'}
- {'Lower detection threshold' if metrics['false_positive_rate'] > 0.05 else 'Detection threshold is appropriate'}

Generated on: {torch.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(report)
        logger.info(f"Report saved to {save_path}")
    
    return report
