"""
Model wrappers and utilities for LLM watermarking.

This module contains model wrappers and utilities for working with different
language models in the watermarking framework.
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from typing import Optional, Union, Dict, Any
import logging

logger = logging.getLogger(__name__)

class GPT2Wrapper(nn.Module):
    """
    A wrapper around the GPT2 model to take token IDs as input and return logits as output.
    This wrapper is designed to work seamlessly with the watermarking functions.
    """
    
    def __init__(
        self,
        model_name: str = "gpt2",
        device: Optional[torch.device] = None,
        torch_dtype: torch.dtype = torch.float32
    ):
        """
        Initialize the GPT2 wrapper.
        
        Args:
            model_name: Name of the GPT2 model to load
            device: Device to load the model on
            torch_dtype: Data type for the model
        """
        super(GPT2Wrapper, self).__init__()
        
        self.model_name = model_name
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.torch_dtype = torch_dtype
        
        logger.info(f"Loading {model_name} model...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map="auto" if self.device.type == "cuda" else None
        )
        
        # Add pad token if it doesn't exist
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Move to device if not using device_map
        if self.device.type == "cpu" or not hasattr(self.model, 'device'):
            self.model = self.model.to(self.device)
        
        logger.info(f"Model loaded on {self.device}")
        logger.info(f"Vocabulary size: {self.tokenizer.vocab_size}")
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            input_ids: Input token IDs of shape (batch_size, sequence_length)
            
        Returns:
            Logits of shape (batch_size, sequence_length, vocab_size)
        """
        outputs = self.model(input_ids)
        return outputs.logits
    
    def generate_text(
        self,
        prompt: str,
        max_length: int = 100,
        temperature: float = 1.0,
        top_p: float = 1.0,
        do_sample: bool = True,
        num_return_sequences: int = 1
    ) -> str:
        """
        Generate text from a prompt using the model's built-in generation.
        
        Args:
            prompt: Input text prompt
            max_length: Maximum length of generated text
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            do_sample: Whether to use sampling
            num_return_sequences: Number of sequences to generate
            
        Returns:
            Generated text
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return generated_text
    
    def get_vocab_size(self) -> int:
        """Get the vocabulary size of the model."""
        return self.tokenizer.vocab_size
    
    def encode(self, text: str) -> torch.Tensor:
        """Encode text to token IDs."""
        return self.tokenizer(text, return_tensors="pt")["input_ids"].to(self.device)
    
    def decode(self, token_ids: torch.Tensor) -> str:
        """Decode token IDs to text."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

class GenericModelWrapper(nn.Module):
    """
    A generic wrapper for any causal language model that can be used with watermarking.
    """
    
    def __init__(
        self,
        model_name: str,
        device: Optional[torch.device] = None,
        torch_dtype: torch.dtype = torch.float32,
        **kwargs
    ):
        """
        Initialize the generic model wrapper.
        
        Args:
            model_name: Name of the model to load
            device: Device to load the model on
            torch_dtype: Data type for the model
            **kwargs: Additional arguments for model loading
        """
        super(GenericModelWrapper, self).__init__()
        
        self.model_name = model_name
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.torch_dtype = torch_dtype
        
        logger.info(f"Loading {model_name} model...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map="auto" if self.device.type == "cuda" else None,
            **kwargs
        )
        
        # Add pad token if it doesn't exist
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Move to device if not using device_map
        if self.device.type == "cpu" or not hasattr(self.model, 'device'):
            self.model = self.model.to(self.device)
        
        logger.info(f"Model loaded on {self.device}")
        logger.info(f"Vocabulary size: {self.tokenizer.vocab_size}")
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        outputs = self.model(input_ids)
        return outputs.logits
    
    def get_vocab_size(self) -> int:
        """Get the vocabulary size of the model."""
        return self.tokenizer.vocab_size
    
    def encode(self, text: str) -> torch.Tensor:
        """Encode text to token IDs."""
        return self.tokenizer(text, return_tensors="pt")["input_ids"].to(self.device)
    
    def decode(self, token_ids: torch.Tensor) -> str:
        """Decode token IDs to text."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

def load_model(
    model_name: str = "gpt2",
    device: Optional[torch.device] = None,
    torch_dtype: torch.dtype = torch.float32,
    **kwargs
) -> Union[GPT2Wrapper, GenericModelWrapper]:
    """
    Load a model with appropriate wrapper.
    
    Args:
        model_name: Name of the model to load
        device: Device to load the model on
        torch_dtype: Data type for the model
        **kwargs: Additional arguments for model loading
        
    Returns:
        Model wrapper instance
    """
    if "gpt2" in model_name.lower():
        return GPT2Wrapper(model_name, device, torch_dtype)
    else:
        return GenericModelWrapper(model_name, device, torch_dtype, **kwargs)

def set_random_seed(seed: int = 42):
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    set_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Random seed set to {seed}")

def get_model_info(model: Union[GPT2Wrapper, GenericModelWrapper]) -> Dict[str, Any]:
    """
    Get information about the model.
    
    Args:
        model: Model wrapper instance
        
    Returns:
        Dictionary with model information
    """
    info = {
        'model_name': model.model_name,
        'device': str(model.device),
        'vocab_size': model.get_vocab_size(),
        'torch_dtype': str(model.torch_dtype)
    }
    
    # Add model-specific info
    if hasattr(model.model, 'config'):
        config = model.model.config
        info.update({
            'hidden_size': getattr(config, 'hidden_size', 'Unknown'),
            'num_layers': getattr(config, 'num_hidden_layers', 'Unknown'),
            'num_attention_heads': getattr(config, 'num_attention_heads', 'Unknown'),
            'max_position_embeddings': getattr(config, 'max_position_embeddings', 'Unknown')
        })
    
    return info
