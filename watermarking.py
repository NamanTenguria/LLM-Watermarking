"""
Implementation of watermarking for language models as proposed in the paper
"A Watermark for Large Language Models"
by Kirchenbauer, Geiping et. al. (https://arxiv.org/abs/2301.10226v2).

This module contains the core watermarking functions for text generation and detection.
"""

import torch
import numpy as np
from hashlib import sha256
from typing import Optional, Callable, Union
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def default_hash_fn(tensor: torch.Tensor) -> int:
    """
    Returns the hash of the given tensor using the sha256 algorithm.
    
    Args:
        tensor: Input tensor to hash
        
    Returns:
        Hash value as integer
    """
    return int(sha256(str(tensor).encode('utf-8')).hexdigest(), 16) % (10 ** 8)

@torch.no_grad()
def generate(
    model: torch.nn.Module,
    prior_tokens: torch.Tensor,
    max_length: int = 200,
    watermark: bool = True,
    gamma: float = 0.5,
    delta: float = 2.0,
    hash_function: Callable[[torch.Tensor], int] = default_hash_fn,
    temperature: float = 1.0,
    top_p: float = 1.0,
    do_sample: bool = True
) -> torch.Tensor:
    """
    Generates text with the given model. Optionally, the text can be (soft) watermarked.
    
    Args:
        model: The language model to use for generation
        prior_tokens: Initial tokens to start generation from
        max_length: Maximum length of generated sequence
        watermark: Whether to apply watermarking
        gamma: Proportion of vocabulary in green list
        delta: Bias strength for green list tokens
        hash_function: Function to generate hash for green list selection
        temperature: Sampling temperature
        top_p: Top-p sampling parameter
        do_sample: Whether to use sampling
        
    Returns:
        Generated token sequences
    """
    B, T = prior_tokens.shape
    device = prior_tokens.device
    generated_tokens = prior_tokens.clone()
    
    logger.info(f"Generating text with watermark={watermark}, gamma={gamma}, delta={delta}")
    
    for step in range(max_length - T):
        # Get model logits
        l_t = model(generated_tokens)[:, -1, :]
        
        if watermark:
            # Generate green list based on previous token
            seeds = [hash_function(generated_tokens[i, -1]) for i in range(B)]
            generators = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
            vs = l_t.shape[-1]
            gls = int(gamma * vs)
            
            # Create green list indices
            gli = torch.stack([
                torch.randperm(vs, generator=generators[i], device=device) 
                for i in range(B)
            ])
            
            # Apply watermark bias
            l_t = l_t + delta * (gli < gls)
        
        # Apply temperature scaling
        if temperature != 1.0:
            l_t = l_t / temperature
            
        # Apply top-p filtering
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(l_t, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            
            # Remove tokens with cumulative probability above the threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            l_t[indices_to_remove] = float('-inf')
        
        # Sample next tokens
        if do_sample:
            probs = torch.softmax(l_t, dim=-1)
            next_tokens = torch.multinomial(probs, 1)
        else:
            next_tokens = torch.argmax(l_t, dim=-1, keepdim=True)
        
        generated_tokens = torch.cat([generated_tokens, next_tokens], dim=-1)
    
    logger.info(f"Generated {generated_tokens.shape[1]} tokens")
    return generated_tokens

def detect_watermark(
    ids: torch.Tensor,
    vocab_size: int,
    gamma: float = 0.5,
    hash_function: Callable[[torch.Tensor], int] = default_hash_fn
) -> torch.Tensor:
    """
    Returns the Z-score indicating the probability that a text was created by a 
    Language Model with watermarking.
    
    Args:
        ids: Token sequences to analyze
        vocab_size: Size of the vocabulary
        gamma: Proportion of vocabulary in green list
        hash_function: Function to generate hash for green list selection
        
    Returns:
        Z-scores for each sequence (higher values indicate watermarked text)
    """
    B, T = ids.shape
    device = ids.device
    gls = int(gamma * vocab_size)
    in_green_list = torch.zeros(B, dtype=torch.float32).to(device)
    
    logger.info(f"Detecting watermark in {B} sequences of length {T}")
    
    for i in range(T - 1):
        # Generate green list based on current token
        seeds = [hash_function(ids[j, i]) for j in range(B)]
        generators = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
        
        # Create green list indices
        gli = torch.stack([
            torch.randperm(vocab_size, generator=generators[i], device=device) 
            for i in range(B)
        ])
        
        # Check if next token is in green list
        next_tokens = ids[:, i + 1].unsqueeze(-1)
        in_green_list += (gli.gather(1, next_tokens) < gls).squeeze()
    
    # Calculate Z-score
    expected_green = gamma * (T - 1)
    variance = (T - 1) * gamma * (1 - gamma)
    z_scores = (in_green_list - expected_green) / np.sqrt(variance)
    
    logger.info(f"Z-scores: mean={z_scores.mean().item():.2f}, std={z_scores.std().item():.2f}")
    return z_scores

@torch.no_grad()
def get_perplexities(model: torch.nn.Module, ids: torch.Tensor) -> torch.Tensor:
    """
    Returns the perplexities of the model for the given texts.
    
    Args:
        model: The language model
        ids: Token sequences to evaluate
        
    Returns:
        Perplexity scores for each sequence
    """
    B, T = ids.shape
    device = ids.device
    perplexities = torch.zeros(B).to(device)
    
    logger.info(f"Computing perplexities for {B} sequences of length {T}")
    
    for i in range(T - 1):
        # Get model logits for current context
        l_t = model(ids[:, :i + 1])[:, -1, :]
        l_t = torch.softmax(l_t, dim=-1)
        
        # Get probability of actual next token
        l_t = l_t[range(B), ids[:, i + 1]]
        l_t = torch.log(l_t + 1e-8)  # Add small epsilon to avoid log(0)
        perplexities += l_t
    
    # Convert to perplexity
    perplexities = torch.exp(-perplexities / (T - 1))
    
    logger.info(f"Perplexities: mean={perplexities.mean().item():.2f}, std={perplexities.std().item():.2f}")
    return perplexities

def is_watermarked(
    z_score: Union[torch.Tensor, float],
    threshold: float = 2.0
) -> Union[torch.Tensor, bool]:
    """
    Determines if text is watermarked based on Z-score.
    
    Args:
        z_score: Z-score from watermark detection
        threshold: Z-score threshold for watermark detection
        
    Returns:
        Boolean indicating if text is watermarked
    """
    if isinstance(z_score, torch.Tensor):
        return z_score > threshold
    else:
        return z_score > threshold

def analyze_watermark_effectiveness(
    watermarked_scores: torch.Tensor,
    non_watermarked_scores: torch.Tensor,
    threshold: float = 2.0
) -> dict:
    """
    Analyzes the effectiveness of watermarking by comparing Z-scores.
    
    Args:
        watermarked_scores: Z-scores from watermarked text
        non_watermarked_scores: Z-scores from non-watermarked text
        threshold: Z-score threshold for detection
        
    Returns:
        Dictionary with analysis results
    """
    results = {
        'watermarked_mean': watermarked_scores.mean().item(),
        'watermarked_std': watermarked_scores.std().item(),
        'non_watermarked_mean': non_watermarked_scores.mean().item(),
        'non_watermarked_std': non_watermarked_scores.std().item(),
        'threshold': threshold,
        'watermarked_detection_rate': (watermarked_scores > threshold).float().mean().item(),
        'non_watermarked_false_positive_rate': (non_watermarked_scores > threshold).float().mean().item(),
        'separation': watermarked_scores.mean().item() - non_watermarked_scores.mean().item()
    }
    
    logger.info(f"Watermark effectiveness analysis:")
    logger.info(f"  Watermarked mean Z-score: {results['watermarked_mean']:.2f}")
    logger.info(f"  Non-watermarked mean Z-score: {results['non_watermarked_mean']:.2f}")
    logger.info(f"  Detection rate: {results['watermarked_detection_rate']:.2%}")
    logger.info(f"  False positive rate: {results['non_watermarked_false_positive_rate']:.2%}")
    
    return results
