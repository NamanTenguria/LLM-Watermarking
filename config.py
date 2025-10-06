"""
Configuration file for LLM Watermarking Implementation

This file contains all configuration parameters for the watermarking project.
"""

import torch
from transformers import AutoTokenizer

# Model Configuration
MODEL_CONFIG = {
    'model_name': 'gpt2',
    'tokenizer_name': 'gpt2',
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'torch_dtype': torch.float32
}

# Watermarking Parameters
WATERMARK_CONFIG = {
    'gamma': 0.5,        # Proportion of vocabulary in green list
    'delta': 2.0,        # Bias strength for green list tokens
    'max_length': 200,   # Maximum generation length
    'seed': 42,          # Random seed for reproducibility
}

# Generation Parameters
GENERATION_CONFIG = {
    'batch_size': 16,    # Batch size for generation
    'num_samples': 128,  # Total number of samples to generate
    'temperature': 1.0,  # Sampling temperature
    'top_p': 1.0,       # Top-p sampling parameter
    'do_sample': True,   # Whether to use sampling
}

# Detection Parameters
DETECTION_CONFIG = {
    'confidence_threshold': 2.0,  # Z-score threshold for watermark detection
    'min_length': 10,             # Minimum text length for detection
    'hash_function': 'sha256',    # Hash function for green list generation
}

# Visualization Configuration
VISUALIZATION_CONFIG = {
    'figure_size': (12, 8),
    'dpi': 100,
    'style': 'default',
    'color_palette': ['#1f77b4', '#ff7f0e'],  # Blue and orange
    'alpha': 0.7,
    'marker_size': 50,
}

# File Paths
PATHS = {
    'output_dir': 'output',
    'models_dir': 'models',
    'data_dir': 'data',
    'logs_dir': 'logs',
}

# Create directories if they don't exist
import os
for directory in PATHS.values():
    os.makedirs(directory, exist_ok=True)

# Logging Configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': 'logs/watermarking.log'
}

# Evaluation Metrics
METRICS_CONFIG = {
    'compute_perplexity': True,
    'compute_z_score': True,
    'compute_bleu': False,  # Optional: requires additional dependencies
    'compute_rouge': False, # Optional: requires additional dependencies
}

# Advanced Parameters
ADVANCED_CONFIG = {
    'use_custom_hash': False,
    'hash_seed': 12345,
    'enable_gradient_checkpointing': False,
    'mixed_precision': False,
    'compile_model': False,  # PyTorch 2.0+ compilation
}

# Default hash function
def default_hash_fn(tensor):
    """Default hash function for green list generation."""
    from hashlib import sha256
    return int(sha256(str(tensor).encode('utf-8')).hexdigest(), 16) % (10 ** 8)

# Custom hash function (example)
def custom_hash_fn(tensor, seed=ADVANCED_CONFIG['hash_seed']):
    """Custom hash function with seed for reproducible results."""
    import hashlib
    data = f"{tensor}_{seed}".encode('utf-8')
    return int(hashlib.sha256(data).hexdigest(), 16) % (10 ** 8)

# Configuration validation
def validate_config():
    """Validate configuration parameters."""
    assert 0 < WATERMARK_CONFIG['gamma'] < 1, "gamma must be between 0 and 1"
    assert WATERMARK_CONFIG['delta'] > 0, "delta must be positive"
    assert WATERMARK_CONFIG['max_length'] > 0, "max_length must be positive"
    assert GENERATION_CONFIG['batch_size'] > 0, "batch_size must be positive"
    assert GENERATION_CONFIG['num_samples'] > 0, "num_samples must be positive"
    print("✅ Configuration validation passed")

# Print configuration summary
def print_config_summary():
    """Print a summary of the current configuration."""
    print("🔧 Configuration Summary:")
    print(f"  Model: {MODEL_CONFIG['model_name']}")
    print(f"  Device: {MODEL_CONFIG['device']}")
    print(f"  Watermarking: γ={WATERMARK_CONFIG['gamma']}, δ={WATERMARK_CONFIG['delta']}")
    print(f"  Generation: {GENERATION_CONFIG['num_samples']} samples, batch size {GENERATION_CONFIG['batch_size']}")
    print(f"  Detection threshold: {DETECTION_CONFIG['confidence_threshold']}")

if __name__ == "__main__":
    validate_config()
    print_config_summary()
