#!/usr/bin/env python3
"""
Model Saving Utilities for AI Protein Design Pipeline
Handles saving and checkpointing of various model types
"""

import os
import torch
import torch.nn as nn
import json
from pathlib import Path
from typing import Dict, Any, Optional
import logging
from datetime import datetime

class ModelSaver:
    """Handles saving and checkpointing of protein design models"""
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.logger = logging.getLogger(__name__)
        
        # Ensure directories exist
        self.models_dir.mkdir(parents=True, exist_ok=True)
        (self.models_dir / "progan" / "pretrained").mkdir(parents=True, exist_ok=True)
        (self.models_dir / "progan" / "trained").mkdir(parents=True, exist_ok=True)
        (self.models_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (self.models_dir / "training_logs").mkdir(parents=True, exist_ok=True)
        (self.models_dir / "progan" / "configs").mkdir(parents=True, exist_ok=True)
        
    def save_model(
        self,
        model: nn.Module,
        model_type: str,
        model_name: str,
        config: Dict[str, Any],
        is_pretrained: bool = False,
        training_history: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Path:
        """
        Save a model with configuration and metadata
        
        Args:
            model: PyTorch model to save (can be None for config-only save)
            model_type: Type of model ('progan', 'generator', 'discriminator', 'vae', etc.)
            model_name: Name to save the model under
            config: Model configuration
            is_pretrained: Whether this is a pretrained model
            training_history: Training history and metrics
            metadata: Additional metadata
            
        Returns:
            Path to saved model
        """
        # Handle the actual model types first
        if model_type.lower() == 'progan':
            # Handle case where model is None (config-only save)
            if model is None:
                return self._save_progan_config_only(model_name, config, is_pretrained, training_history, metadata)
            return self._save_progan_model(model, model_name, config, is_pretrained, training_history, metadata)
        elif model_type.lower() == 'generator':
            # Handle case where model is None (config-only save)
            if model is None:
                return self._save_generator_config_only(model_name, config, is_pretrained, training_history, metadata)
            return self._save_generator_model(model, model_name, config, is_pretrained, training_history, metadata)
        elif model_type.lower() == 'discriminator':
            # Handle case where model is None (config-only save)
            if model is None:
                return self._save_discriminator_config_only(model_name, config, is_pretrained, training_history, metadata)
            return self._save_discriminator_model(model, model_name, config, is_pretrained, training_history, metadata)
        elif model_type.lower() == 'vae':
            # Handle case where model is None (config-only save)
            if model is None:
                return self._save_vae_config_only(model_name, config, is_pretrained, training_history, metadata)
            return self._save_vae_model(model, model_name, config, is_pretrained, training_history, metadata)
        elif model_type.lower() == 'quality_predictor':
            # Handle case where model is None (config-only save)
            if model is None:
                return self._save_quality_config_only(model_name, config, is_pretrained, training_history, metadata)
            return self._save_quality_predictor(model, model_name, config, is_pretrained, training_history, metadata)
        elif model_type.lower() == 'classifier':
            # Handle case where model is None (config-only save)
            if model is None:
                return self._save_classifier_config_only(model_name, config, is_pretrained, training_history, metadata)
            return self._save_classifier(model, model_name, config, is_pretrained, training_history, metadata)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def _save_progan_model(
        self,
        model,
        model_name: str,
        config: Dict[str, Any],
        is_pretrained: bool,
        training_history: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]]
    ) -> Path:
        """Save ProGAN model"""
        # Determine save directory
        if is_pretrained:
            save_dir = self.models_dir / "progan" / "pretrained"
        else:
            save_dir = self.models_dir / "progan" / "trained"
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model weights
        model_path = save_dir / f"{model_name}.pth"
        
        save_dict = {
            'generator_state_dict': model.generator.state_dict(),
            'discriminator_state_dict': model.discriminator.state_dict(),
            'config': config,
            'model_type': 'progan',
            'timestamp': datetime.now().isoformat(),
            'model_version': '1.0.0'
        }
        
        # Add training history if available
        if training_history:
            save_dict['training_history'] = training_history
            
        # Add metadata if available
        if metadata:
            save_dict['metadata'] = metadata
        
        torch.save(save_dict, model_path)
        
        # Save configuration
        config_path = self.models_dir / "progan" / "configs" / f"{model_name}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Saved ProGAN model: {model_path}")
        return model_path
    
    def _save_generator_model(
        self,
        model,
        model_name: str,
        config: Dict[str, Any],
        is_pretrained: bool,
        training_history: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]]
    ) -> Path:
        """Save generator model"""
        # Determine save directory
        if is_pretrained:
            save_dir = self.models_dir / "progan" / "pretrained"
        else:
            save_dir = self.models_dir / "progan" / "trained"
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model weights
        model_path = save_dir / f"{model_name}_generator.pth"
        
        save_dict = {
            'model_state_dict': model.state_dict(),
            'config': config,
            'model_type': 'generator',
            'timestamp': datetime.now().isoformat(),
            'model_version': '1.0.0'
        }
        
        if training_history:
            save_dict['training_history'] = training_history
            
        if metadata:
            save_dict['metadata'] = metadata
        
        torch.save(save_dict, model_path)
        
        # Save configuration
        config_path = self.models_dir / "progan" / "configs" / f"{model_name}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Saved Generator model: {model_path}")
        return model_path
    
    def _save_discriminator_model(
        self,
        model,
        model_name: str,
        config: Dict[str, Any],
        is_pretrained: bool,
        training_history: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]]
    ) -> Path:
        """Save discriminator model"""
        # Determine save directory
        if is_pretrained:
            save_dir = self.models_dir / "progan" / "pretrained"
        else:
            save_dir = self.models_dir / "progan" / "trained"
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model weights
        model_path = save_dir / f"{model_name}_discriminator.pth"
        
        save_dict = {
            'model_state_dict': model.state_dict(),
            'config': config,
            'model_type': 'discriminator',
            'timestamp': datetime.now().isoformat(),
            'model_version': '1.0.0'
        }
        
        if training_history:
            save_dict['training_history'] = training_history
            
        if metadata:
            save_dict['metadata'] = metadata
        
        torch.save(save_dict, model_path)
        
        # Save configuration
        config_path = self.models_dir / "progan" / "configs" / f"{model_name}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Saved Discriminator model: {model_path}")
        return model_path
    
    def _save_vae_model(
        self,
        model,
        model_name: str,
        config: Dict[str, Any],
        is_pretrained: bool,
        training_history: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]]
    ) -> Path:
        """Save VAE model"""
        # Determine save directory
        if is_pretrained:
            save_dir = self.models_dir / "progan" / "pretrained"
        else:
            save_dir = self.models_dir / "progan" / "trained"
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model weights
        model_path = save_dir / f"{model_name}_vae.pth"
        
        save_dict = {
            'model_state_dict': model.state_dict(),
            'config': config,
            'model_type': 'vae',
            'timestamp': datetime.now().isoformat(),
            'model_version': '1.0.0'
        }
        
        if training_history:
            save_dict['training_history'] = training_history
            
        if metadata:
            save_dict['metadata'] = metadata
        
        torch.save(save_dict, model_path)
        
        # Save configuration
        config_path = self.models_dir / "progan" / "configs" / f"{model_name}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Saved VAE model: {model_path}")
        return model_path
    
    def _save_quality_predictor(
        self,
        model,
        model_name: str,
        config: Dict[str, Any],
        is_pretrained: bool,
        training_history: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]]
    ) -> Path:
        """Save quality predictor model"""
        # Determine save directory
        if is_pretrained:
            save_dir = self.models_dir / "progan" / "pretrained"
        else:
            save_dir = self.models_dir / "progan" / "trained"
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model weights
        model_path = save_dir / f"{model_name}_quality.pth"
        
        save_dict = {
            'model_state_dict': model.state_dict(),
            'config': config,
            'model_type': 'quality_predictor',
            'timestamp': datetime.now().isoformat(),
            'model_version': '1.0.0'
        }
        
        if training_history:
            save_dict['training_history'] = training_history
            
        if metadata:
            save_dict['metadata'] = metadata
        
        torch.save(save_dict, model_path)
        
        # Save configuration
        config_path = self.models_dir / "progan" / "configs" / f"{model_name}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Saved Quality Predictor model: {model_path}")
        return model_path
    
    def _save_classifier(
        self,
        model,
        model_name: str,
        config: Dict[str, Any],
        is_pretrained: bool,
        training_history: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]]
    ) -> Path:
        """Save classifier model"""
        # Determine save directory
        if is_pretrained:
            save_dir = self.models_dir / "progan" / "pretrained"
        else:
            save_dir = self.models_dir / "progan" / "trained"
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model weights
        model_path = save_dir / f"{model_name}_classifier.pth"
        
        save_dict = {
            'model_state_dict': model.state_dict(),
            'config': config,
            'model_type': 'classifier',
            'timestamp': datetime.now().isoformat(),
            'model_version': '1.0.0'
        }
        
        if training_history:
            save_dict['training_history'] = training_history
            
        if metadata:
            save_dict['metadata'] = metadata
        
        torch.save(save_dict, model_path)
        
        # Save configuration
        config_path = self.models_dir / "progan" / "configs" / f"{model_name}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Saved Classifier model: {model_path}")
        return model_path

    # Config-only save methods
    def _save_progan_config_only(
        self,
        model_name: str,
        config: Dict[str, Any],
        is_pretrained: bool,
        training_history: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]]
    ) -> Path:
        """Save ProGAN configuration without model weights"""
        # Determine save directory
        if is_pretrained:
            save_dir = self.models_dir / "progan" / "pretrained"
        else:
            save_dir = self.models_dir / "progan" / "trained"
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model path (placeholder for config-only)
        model_path = save_dir / f"{model_name}_config.pth"
        
        save_dict = {
            'config': config,
            'model_type': 'progan',
            'timestamp': datetime.now().isoformat(),
            'model_version': '1.0.0',
            'config_only': True,
            'note': 'This is a configuration-only save. No model weights included.'
        }
        
        if training_history:
            save_dict['training_history'] = training_history
            
        if metadata:
            save_dict['metadata'] = metadata
        
        torch.save(save_dict, model_path)
        
        # Save configuration
        config_path = self.models_dir / "progan" / "configs" / f"{model_name}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Saved ProGAN configuration: {model_path}")
        return model_path

    def _save_generator_config_only(
        self,
        model_name: str,
        config: Dict[str, Any],
        is_pretrained: bool,
        training_history: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]]
    ) -> Path:
        """Save generator configuration without model weights"""
        # Determine save directory
        if is_pretrained:
            save_dir = self.models_dir / "progan" / "pretrained"
        else:
            save_dir = self.models_dir / "progan" / "trained"
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model path (placeholder for config-only)
        model_path = save_dir / f"{model_name}_generator_config.pth"
        
        save_dict = {
            'config': config,
            'model_type': 'generator',
            'timestamp': datetime.now().isoformat(),
            'model_version': '1.0.0',
            'config_only': True,
            'note': 'This is a configuration-only save. No model weights included.'
        }
        
        if training_history:
            save_dict['training_history'] = training_history
            
        if metadata:
            save_dict['metadata'] = metadata
        
        torch.save(save_dict, model_path)
        
        # Save configuration
        config_path = self.models_dir / "progan" / "configs" / f"{model_name}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Saved Generator configuration: {model_path}")
        return model_path

    def _save_discriminator_config_only(
        self,
        model_name: str,
        config: Dict[str, Any],
        is_pretrained: bool,
        training_history: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]]
    ) -> Path:
        """Save discriminator configuration without model weights"""
        # Determine save directory
        if is_pretrained:
            save_dir = self.models_dir / "progan" / "pretrained"
        else:
            save_dir = self.models_dir / "progan" / "trained"
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model path (placeholder for config-only)
        model_path = save_dir / f"{model_name}_discriminator_config.pth"
        
        save_dict = {
            'config': config,
            'model_type': 'discriminator',
            'timestamp': datetime.now().isoformat(),
            'model_version': '1.0.0',
            'config_only': True,
            'note': 'This is a configuration-only save. No model weights included.'
        }
        
        if training_history:
            save_dict['training_history'] = training_history
            
        if metadata:
            save_dict['metadata'] = metadata
        
        torch.save(save_dict, model_path)
        
        # Save configuration
        config_path = self.models_dir / "progan" / "configs" / f"{model_name}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Saved Discriminator configuration: {model_path}")
        return model_path

    def _save_vae_config_only(
        self,
        model_name: str,
        config: Dict[str, Any],
        is_pretrained: bool,
        training_history: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]]
    ) -> Path:
        """Save VAE configuration without model weights"""
        # Determine save directory
        if is_pretrained:
            save_dir = self.models_dir / "progan" / "pretrained"
        else:
            save_dir = self.models_dir / "progan" / "trained"
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model path (placeholder for config-only)
        model_path = save_dir / f"{model_name}_vae_config.pth"
        
        save_dict = {
            'config': config,
            'model_type': 'vae',
            'timestamp': datetime.now().isoformat(),
            'model_version': '1.0.0',
            'config_only': True,
            'note': 'This is a configuration-only save. No model weights included.'
        }
        
        if training_history:
            save_dict['training_history'] = training_history
            
        if metadata:
            save_dict['metadata'] = metadata
        
        torch.save(save_dict, model_path)
        
        # Save configuration
        config_path = self.models_dir / "progan" / "configs" / f"{model_name}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Saved VAE configuration: {model_path}")
        return model_path

    def _save_quality_config_only(
        self,
        model_name: str,
        config: Dict[str, Any],
        is_pretrained: bool,
        training_history: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]]
    ) -> Path:
        """Save quality predictor configuration without model weights"""
        # Determine save directory
        if is_pretrained:
            save_dir = self.models_dir / "progan" / "pretrained"
        else:
            save_dir = self.models_dir / "progan" / "trained"
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model path (placeholder for config-only)
        model_path = save_dir / f"{model_name}_quality_config.pth"
        
        save_dict = {
            'config': config,
            'model_type': 'quality_predictor',
            'timestamp': datetime.now().isoformat(),
            'model_version': '1.0.0',
            'config_only': True,
            'note': 'This is a configuration-only save. No model weights included.'
        }
        
        if training_history:
            save_dict['training_history'] = training_history
            
        if metadata:
            save_dict['metadata'] = metadata
        
        torch.save(save_dict, model_path)
        
        # Save configuration
        config_path = self.models_dir / "progan" / "configs" / f"{model_name}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Saved Quality Predictor configuration: {model_path}")
        return model_path

    def _save_classifier_config_only(
        self,
        model_name: str,
        config: Dict[str, Any],
        is_pretrained: bool,
        training_history: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]]
    ) -> Path:
        """Save classifier configuration without model weights"""
        # Determine save directory
        if is_pretrained:
            save_dir = self.models_dir / "progan" / "pretrained"
        else:
            save_dir = self.models_dir / "progan" / "trained"
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model path (placeholder for config-only)
        model_path = save_dir / f"{model_name}_classifier_config.pth"
        
        save_dict = {
            'config': config,
            'model_type': 'classifier',
            'timestamp': datetime.now().isoformat(),
            'model_version': '1.0.0',
            'config_only': True,
            'note': 'This is a configuration-only save. No model weights included.'
        }
        
        if training_history:
            save_dict['training_history'] = training_history
            
        if metadata:
            save_dict['metadata'] = metadata
        
        torch.save(save_dict, model_path)
        
        # Save configuration
        config_path = self.models_dir / "progan" / "configs" / f"{model_name}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Saved Classifier configuration: {model_path}")
        return model_path
    
    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        loss: float,
        model_name: str,
        training_history: Dict[str, Any],
        config: Dict[str, Any],
        is_best: bool = False
    ) -> Path:
        """
        Save training checkpoint
        
        Args:
            model: Model to save
            optimizer: Optimizer state
            epoch: Current epoch
            loss: Current loss
            model_name: Model name
            training_history: Training metrics history
            config: Model configuration
            is_best: Whether this is the best checkpoint so far
            
        Returns:
            Path to saved checkpoint
        """
        checkpoint_dir = self.models_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_path = checkpoint_dir / f"{model_name}_checkpoint_epoch_{epoch}.pth"
        
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'loss': loss,
            'training_history': training_history,
            'config': config,
            'timestamp': datetime.now().isoformat()
        }
        
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint separately
        if is_best:
            best_path = checkpoint_dir / f"{model_name}_best.pth"
            torch.save(checkpoint, best_path)
            self.logger.info(f"Saved best checkpoint: {best_path}")
        
        self.logger.info(f"Saved checkpoint: {checkpoint_path}")
        return checkpoint_path
    
    def save_training_log(
        self,
        model_name: str,
        training_history: Dict[str, Any],
        metadata: Dict[str, Any]
    ) -> Path:
        """
        Save training log with complete training history
        
        Args:
            model_name: Name of the model
            training_history: Complete training history
            metadata: Training metadata
            
        Returns:
            Path to saved log
        """
        log_dir = self.models_dir / "training_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        
        log_data = {
            'model_name': model_name,
            'training_history': training_history,
            'metadata': metadata,
            'timestamp': datetime.now().isoformat()
        }
        
        log_path = log_dir / f"{model_name}_training_log.json"
        
        with open(log_path, 'w') as f:
            json.dump(log_data, f, indent=2)
        
        self.logger.info(f"Saved training log: {log_path}")
        return log_path
    
    def list_available_models(self, model_type: str = None, pretrained: bool = None) -> Dict[str, Any]:
        """
        List available models
        
        Args:
            model_type: Filter by model type
            pretrained: Filter by pretrained/trained
            
        Returns:
            Dictionary of available models
        """
        available_models = {
            'progan': [],
            'generator': [],
            'discriminator': [],
            'vae': [],
            'quality_predictor': [],
            'classifier': []
        }
        
        # Check pretrained models
        pretrained_dir = self.models_dir / "progan" / "pretrained"
        if pretrained_dir.exists():
            for model_file in pretrained_dir.glob("*.pth"):
                model_name = model_file.stem
                
                # Check if it's a specific type
                if "_generator" in model_name:
                    available_models['generator'].append(model_name.replace("_generator", ""))
                elif "_discriminator" in model_name:
                    available_models['discriminator'].append(model_name.replace("_discriminator", ""))
                elif "_vae" in model_name:
                    available_models['vae'].append(model_name.replace("_vae", ""))
                elif "_quality" in model_name:
                    available_models['quality_predictor'].append(model_name.replace("_quality", ""))
                elif "_classifier" in model_name:
                    available_models['classifier'].append(model_name.replace("_classifier", ""))
                else:
                    available_models['progan'].append(model_name)
        
        # Filter results
        if model_type:
            model_type = model_type.lower()
            if model_type not in available_models:
                return {}
            result = {model_type: available_models[model_type]}
        else:
            result = available_models
        
        return result

# Convenience functions
def save_progan_model(
    model,
    model_name: str,
    config: Dict[str, Any],
    is_pretrained: bool = False,
    training_history: Optional[Dict[str, Any]] = None
) -> Path:
    """Save ProGAN model"""
    saver = ModelSaver()
    return saver.save_model(model, "progan", model_name, config, is_pretrained, training_history)

def save_generator_model(
    model,
    model_name: str,
    config: Dict[str, Any],
    is_pretrained: bool = False,
    training_history: Optional[Dict[str, Any]] = None
) -> Path:
    """Save generator model"""
    saver = ModelSaver()
    return saver.save_model(model, "generator", model_name, config, is_pretrained, training_history)

def save_training_checkpoint(
    model,
    optimizer,
    epoch,
    loss,
    model_name,
    training_history,
    config,
    is_best: bool = False
) -> Path:
    """Save training checkpoint"""
    saver = ModelSaver()
    return saver.save_checkpoint(model, optimizer, epoch, loss, model_name, training_history, config, is_best)