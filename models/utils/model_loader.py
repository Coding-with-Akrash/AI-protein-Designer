#!/usr/bin/env python3
"""
Model Loading Utilities for AI Protein Design Pipeline
Handles loading and initialization of various model types
"""

import os
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
import json
import logging
from .model_architectures import (
    ProteinGenerator,
    ProteinDiscriminator,
    ProteinVAE,
    ProteinProGAN,
    SequenceQualityPredictor,
    ProteinSequenceClassifier
)

class ModelLoader:
    """Handles loading and initialization of protein design models"""
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.logger = logging.getLogger(__name__)
        
    def load_pretrained_model(
        self,
        model_type: str,
        model_name: str,
        device: str = "cpu"
    ) -> nn.Module:
        """
        Load a pretrained model
        
        Args:
            model_type: Type of model ('progan', 'vae', 'generator', 'discriminator')
            model_name: Name of the model to load
            device: Device to load the model on
            
        Returns:
            Loaded model
        """
        if model_type.lower() == 'progan':
            return self._load_progan_model(model_name, device)
        elif model_type.lower() == 'generator':
            return self._load_generator_model(model_name, device)
        elif model_type.lower() == 'discriminator':
            return self._load_discriminator_model(model_name, device)
        elif model_type.lower() == 'vae':
            return self._load_vae_model(model_name, device)
        elif model_type.lower() == 'quality_predictor':
            return self._load_quality_predictor(model_name, device)
        elif model_type.lower() == 'classifier':
            return self._load_classifier_model(model_name, device)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def _load_progan_model(self, model_name: str, device: str) -> ProteinProGAN:
        """Load ProGAN model"""
        model_path = self.models_dir / "progan" / "pretrained" / f"{model_name}.pth"
        
        if not model_path.exists():
            self.logger.warning(f"Model not found at {model_path}, creating new ProGAN")
            return self._create_default_progan()
        
        # Load model configuration
        config = self._load_model_config(model_path.parent.parent / "configs" / f"{model_name}_config.json")
        
        # Create model with default parameters
        model = ProteinProGAN(
            vocab_size=config.get('vocab_size', 21),
            latent_dim=config.get('latent_dim', 128),
            max_depth=config.get('max_depth', 8),
            start_depth=config.get('start_depth', 4)
        )
        
        # Load state dict
        state_dict = torch.load(model_path, map_location=device)
        
        # Handle different state dict formats
        if 'generator_state_dict' in state_dict:
            model.generator.load_state_dict(state_dict['generator_state_dict'])
            model.discriminator.load_state_dict(state_dict['discriminator_state_dict'])
        else:
            # Single state dict (legacy format)
            model.load_state_dict(state_dict)
        
        model.to(device)
        model.eval()
        
        self.logger.info(f"Loaded ProGAN model: {model_name}")
        return model
    
    def _load_generator_model(self, model_name: str, device: str) -> ProteinGenerator:
        """Load standalone generator model"""
        model_path = self.models_dir / "progan" / "pretrained" / f"{model_name}_generator.pth"
        
        if not model_path.exists():
            self.logger.warning(f"Generator model not found at {model_path}, creating new one")
            return self._create_default_generator()
        
        # Load configuration
        config = self._load_model_config(model_path.parent.parent / "configs" / f"{model_name}_config.json")
        
        # Create model
        model = ProteinGenerator(
            latent_dim=config.get('latent_dim', 128),
            embed_dim=config.get('embed_dim', 256),
            vocab_size=config.get('vocab_size', 21),
            max_length=config.get('max_length', 512),
            num_layers=config.get('num_layers', 6)
        )
        
        # Load state dict
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        
        model.to(device)
        model.eval()
        
        self.logger.info(f"Loaded Generator model: {model_name}")
        return model
    
    def _load_discriminator_model(self, model_name: str, device: str) -> ProteinDiscriminator:
        """Load standalone discriminator model"""
        model_path = self.models_dir / "progan" / "pretrained" / f"{model_name}_discriminator.pth"
        
        if not model_path.exists():
            self.logger.warning(f"Discriminator model not found at {model_path}, creating new one")
            return self._create_default_discriminator()
        
        # Load configuration
        config = self._load_model_config(model_path.parent.parent / "configs" / f"{model_name}_config.json")
        
        # Create model
        model = ProteinDiscriminator(
            vocab_size=config.get('vocab_size', 21),
            embed_dim=config.get('embed_dim', 256),
            max_length=config.get('max_length', 512),
            num_layers=config.get('num_layers', 6)
        )
        
        # Load state dict
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        
        model.to(device)
        model.eval()
        
        self.logger.info(f"Loaded Discriminator model: {model_name}")
        return model
    
    def _load_vae_model(self, model_name: str, device: str) -> ProteinVAE:
        """Load VAE model"""
        model_path = self.models_dir / "progan" / "pretrained" / f"{model_name}_vae.pth"
        
        if not model_path.exists():
            self.logger.warning(f"VAE model not found at {model_path}, creating new one")
            return self._create_default_vae()
        
        # Load configuration
        config = self._load_model_config(model_path.parent.parent / "configs" / f"{model_name}_config.json")
        
        # Create model
        model = ProteinVAE(
            vocab_size=config.get('vocab_size', 21),
            embed_dim=config.get('embed_dim', 256),
            max_length=config.get('max_length', 512),
            latent_dim=config.get('latent_dim', 128)
        )
        
        # Load state dict
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        
        model.to(device)
        model.eval()
        
        self.logger.info(f"Loaded VAE model: {model_name}")
        return model
    
    def _load_quality_predictor(self, model_name: str, device: str) -> SequenceQualityPredictor:
        """Load quality predictor model"""
        model_path = self.models_dir / "progan" / "pretrained" / f"{model_name}_quality.pth"
        
        if not model_path.exists():
            self.logger.warning(f"Quality predictor not found at {model_path}, creating new one")
            return self._create_default_quality_predictor()
        
        # Load configuration
        config = self._load_model_config(model_path.parent.parent / "configs" / f"{model_name}_config.json")
        
        # Create model
        model = SequenceQualityPredictor(
            vocab_size=config.get('vocab_size', 21),
            embed_dim=config.get('embed_dim', 128),
            max_length=config.get('max_length', 512)
        )
        
        # Load state dict
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        
        model.to(device)
        model.eval()
        
        self.logger.info(f"Loaded Quality Predictor model: {model_name}")
        return model
    
    def _load_classifier_model(self, model_name: str, device: str) -> ProteinSequenceClassifier:
        """Load classifier model"""
        model_path = self.models_dir / "progan" / "pretrained" / f"{model_name}_classifier.pth"
        
        if not model_path.exists():
            self.logger.warning(f"Classifier not found at {model_path}, creating new one")
            return self._create_default_classifier()
        
        # Load configuration
        config = self._load_model_config(model_path.parent.parent / "configs" / f"{model_name}_config.json")
        
        # Create model
        model = ProteinSequenceClassifier(
            vocab_size=config.get('vocab_size', 21),
            embed_dim=config.get('embed_dim', 256),
            max_length=config.get('max_length', 512),
            num_classes=config.get('num_classes', 10)
        )
        
        # Load state dict
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        
        model.to(device)
        model.eval()
        
        self.logger.info(f"Loaded Classifier model: {model_name}")
        return model
    
    def _load_model_config(self, config_path: Path) -> Dict[str, Any]:
        """Load model configuration"""
        if config_path.exists():
            with open(config_path, 'r') as f:
                return json.load(f)
        return {}
    
    def _create_default_progan(self) -> ProteinProGAN:
        """Create default ProGAN model"""
        return ProteinProGAN(
            vocab_size=21,
            latent_dim=128,
            max_depth=8,
            start_depth=4
        )
    
    def _create_default_generator(self) -> ProteinGenerator:
        """Create default generator model"""
        return ProteinGenerator(
            latent_dim=128,
            embed_dim=256,
            vocab_size=21,
            max_length=512,
            num_layers=6
        )
    
    def _create_default_discriminator(self) -> ProteinDiscriminator:
        """Create default discriminator model"""
        return ProteinDiscriminator(
            vocab_size=21,
            embed_dim=256,
            max_length=512,
            num_layers=6
        )
    
    def _create_default_vae(self) -> ProteinVAE:
        """Create default VAE model"""
        return ProteinVAE(
            vocab_size=21,
            embed_dim=256,
            max_length=512,
            latent_dim=128
        )
    
    def _create_default_quality_predictor(self) -> SequenceQualityPredictor:
        """Create default quality predictor"""
        return SequenceQualityPredictor(
            vocab_size=21,
            embed_dim=128,
            max_length=512
        )
    
    def _create_default_classifier(self) -> ProteinSequenceClassifier:
        """Create default classifier"""
        return ProteinSequenceClassifier(
            vocab_size=21,
            embed_dim=256,
            max_length=512,
            num_classes=10
        )
    
    def load_checkpoint(
        self,
        checkpoint_path: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: str = "cpu"
    ) -> Tuple[nn.Module, Optional[torch.optim.Optimizer], Dict[str, Any]]:
        """
        Load training checkpoint
        
        Args:
            checkpoint_path: Path to checkpoint file
            model: Model to load weights into
            optimizer: Optimizer to load state for
            device: Device to load on
            
        Returns:
            Tuple of (model, optimizer, training_state)
        """
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Load model weights
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        # Load optimizer state
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            optimizer = None  # Re-create optimizer with loaded state
        else:
            optimizer = None
        
        # Get training state
        training_state = {
            'epoch': checkpoint.get('epoch', 0),
            'best_loss': checkpoint.get('best_loss', float('inf')),
            'training_history': checkpoint.get('training_history', {}),
            'config': checkpoint.get('config', {})
        }
        
        self.logger.info(f"Loaded checkpoint from {checkpoint_path}")
        return model, optimizer, training_state

# Convenience functions
def load_progan_model(model_name: str = "default", device: str = "cpu") -> ProteinProGAN:
    """Load ProGAN model"""
    loader = ModelLoader()
    return loader.load_pretrained_model("progan", model_name, device)

def load_generator_model(model_name: str = "default", device: str = "cpu") -> ProteinGenerator:
    """Load generator model"""
    loader = ModelLoader()
    return loader.load_pretrained_model("generator", model_name, device)

def load_discriminator_model(model_name: str = "default", device: str = "cpu") -> ProteinDiscriminator:
    """Load discriminator model"""
    loader = ModelLoader()
    return loader.load_pretrained_model("discriminator", model_name, device)

def load_vae_model(model_name: str = "default", device: str = "cpu") -> ProteinVAE:
    """Load VAE model"""
    loader = ModelLoader()
    return loader.load_pretrained_model("vae", model_name, device)