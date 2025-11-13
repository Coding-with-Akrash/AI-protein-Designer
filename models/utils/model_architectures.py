#!/usr/bin/env python3
"""
Model Architectures for AI Protein Design Pipeline
Contains neural network architectures for protein sequence generation and analysis
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict, Tuple
import math

class ProteinSequenceEmbedding(nn.Module):
    """Embeds protein sequences into continuous vector space"""
    
    def __init__(self, vocab_size: int, embed_dim: int = 256, max_length: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_length = max_length
        
        # Amino acid embedding
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Positional encoding for sequence position
        self.position_embedding = nn.Embedding(max_length, embed_dim)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(embed_dim)
        
        # Dropout
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            sequences: Tensor of shape (batch_size, seq_len)
            
        Returns:
            Embedded sequences: Tensor of shape (batch_size, seq_len, embed_dim)
        """
        batch_size, seq_len = sequences.shape
        
        # Token embeddings
        token_embeds = self.token_embedding(sequences)  # (batch_size, seq_len, embed_dim)
        
        # Position embeddings
        positions = torch.arange(seq_len, device=sequences.device).unsqueeze(0).expand(batch_size, seq_len)
        pos_embeds = self.position_embedding(positions)  # (batch_size, seq_len, embed_dim)
        
        # Combine embeddings
        embeds = token_embeds + pos_embeds
        
        # Apply layer norm and dropout
        embeds = self.layer_norm(embeds)
        embeds = self.dropout(embeds)
        
        return embeds

class ResidualBlock(nn.Module):
    """Residual block for deep networks"""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.dropout(out, p=0.1, training=self.training)
        
        return out + residual

class ProteinGenerator(nn.Module):
    """Generator network for ProGAN protein sequence generation"""
    
    def __init__(
        self,
        latent_dim: int = 128,
        embed_dim: int = 256,
        vocab_size: int = 21,
        max_length: int = 512,
        num_layers: int = 6,
        num_channels: int = 256
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.num_layers = num_layers
        
        # Input projection
        self.input_projection = nn.Linear(latent_dim, embed_dim)
        
        # Position embeddings
        self.position_embeddings = nn.Embedding(max_length, embed_dim)
        
        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_projection = nn.Linear(embed_dim, vocab_size)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(embed_dim)
        
    def forward(self, noise: torch.Tensor, return_sequences: bool = True) -> torch.Tensor:
        """
        Generate protein sequences from noise
        
        Args:
            noise: Random noise tensor (batch_size, latent_dim)
            return_sequences: If True, return discrete sequences
            
        Returns:
            Generated sequences or logits
        """
        batch_size = noise.shape[0]
        
        # Project noise to embedding space
        x = self.input_projection(noise)  # (batch_size, embed_dim)
        
        # Expand to sequence length
        x = x.unsqueeze(1).expand(-1, self.max_length, -1)  # (batch_size, max_length, embed_dim)
        
        # Add positional embeddings
        positions = torch.arange(self.max_length, device=noise.device).unsqueeze(0).expand(batch_size, self.max_length)
        x = x + self.position_embeddings(positions)
        
        # Apply transformer
        x = self.transformer(x)  # (batch_size, max_length, embed_dim)
        
        # Apply layer normalization
        x = self.layer_norm(x)
        
        # Output projection
        logits = self.output_projection(x)  # (batch_size, max_length, vocab_size)
        
        if return_sequences:
            # Sample sequences using temperature sampling
            sequences = self.sample_sequences(logits)
            return sequences
        
        return logits
    
    def sample_sequences(self, logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """Sample discrete sequences from logits"""
        batch_size, seq_len, vocab_size = logits.shape
        
        # Apply temperature
        scaled_logits = logits / temperature
        
        # Sample from categorical distribution
        sequences = torch.multinomial(
            F.softmax(scaled_logits.view(-1, vocab_size), dim=-1),
            num_samples=1
        ).view(batch_size, seq_len)
        
        return sequences

class ProteinDiscriminator(nn.Module):
    """Discriminator network for ProGAN protein sequence evaluation"""
    
    def __init__(
        self,
        vocab_size: int = 21,
        embed_dim: int = 256,
        max_length: int = 512,
        num_layers: int = 6,
        num_channels: int = 256
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_length = max_length
        
        # Sequence embedding
        self.embedding = ProteinSequenceEmbedding(vocab_size, embed_dim, max_length)
        
        # Feature extraction
        self.feature_extractors = nn.ModuleList([
            ResidualBlock(embed_dim, num_channels) for _ in range(4)
        ])
        
        # Global pooling
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        
        # Final classification layers
        self.classifier = nn.Sequential(
            nn.Linear(num_channels, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)  # Binary classification (real/fake)
        )
        
    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        """
        Discriminate protein sequences
        
        Args:
            sequences: Tensor of shape (batch_size, max_length)
            
        Returns:
            Discriminator scores: Tensor of shape (batch_size, 1)
        """
        # Embed sequences
        x = self.embedding(sequences)  # (batch_size, max_length, embed_dim)
        x = x.transpose(1, 2)  # (batch_size, embed_dim, max_length)
        
        # Extract features
        for layer in self.feature_extractors:
            x = F.relu(x)
            x = layer(x)
        
        # Global pooling
        x = self.global_avg_pool(x).squeeze(-1)  # (batch_size, num_channels)
        
        # Classification
        score = self.classifier(x)  # (batch_size, 1)
        
        return score

class ProteinVAE(nn.Module):
    """Variational Autoencoder for protein sequences"""
    
    def __init__(
        self,
        vocab_size: int = 21,
        embed_dim: int = 256,
        max_length: int = 512,
        latent_dim: int = 128,
        num_layers: int = 4
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_length = max_length
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder_embedding = ProteinSequenceEmbedding(vocab_size, embed_dim, max_length)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.encoder_transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Latent space parameters
        self.latent_mean = nn.Linear(embed_dim, latent_dim)
        self.latent_logvar = nn.Linear(embed_dim, latent_dim)
        
        # Decoder
        self.decoder_embedding = nn.Linear(latent_dim, embed_dim)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.decoder_transformer = nn.TransformerDecoder(decoder_layer, num_layers)
        
        self.output_projection = nn.Linear(embed_dim, vocab_size)
        
    def encode(self, sequences: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode sequences to latent space"""
        # Embed sequences
        x = self.encoder_embedding(sequences)  # (batch_size, max_length, embed_dim)
        
        # Apply transformer encoder
        x = self.encoder_transformer(x)  # (batch_size, max_length, embed_dim)
        
        # Pool to sequence level
        x = x.mean(dim=1)  # (batch_size, embed_dim)
        
        # Get latent parameters
        mean = self.latent_mean(x)
        logvar = self.latent_logvar(x)
        
        return mean, logvar
    
    def reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std
    
    def decode(self, z: torch.Tensor, target_sequences: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Decode latent vectors to sequences"""
        batch_size = z.shape[0]
        
        # Project to embedding space
        x = self.decoder_embedding(z)  # (batch_size, embed_dim)
        x = x.unsqueeze(1).expand(-1, self.max_length, -1)  # (batch_size, max_length, embed_dim)
        
        # Create memory for decoder
        memory = x
        
        # Apply transformer decoder
        if target_sequences is not None:
            # Training mode with teacher forcing
            target_embed = self.encoder_embedding(target_sequences)
            x = self.decoder_transformer(target_embed, memory)  # (batch_size, max_length, embed_dim)
        else:
            # Inference mode (autoregressive generation would need additional implementation)
            x = self.decoder_transformer(x, memory)
        
        # Output projection
        logits = self.output_projection(x)  # (batch_size, max_length, vocab_size)
        
        return logits
    
    def forward(self, sequences: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for training"""
        # Encode
        mean, logvar = self.encode(sequences)
        
        # Sample
        z = self.reparameterize(mean, logvar)
        
        # Decode
        logits = self.decode(z)
        
        return logits, mean, logvar
    
    def generate(self, num_samples: int, device: torch.device) -> torch.Tensor:
        """Generate new sequences"""
        # Sample from prior
        z = torch.randn(num_samples, self.latent_dim, device=device)
        
        # Decode
        logits = self.decode(z)
        
        # Sample sequences
        sequences = torch.multinomial(
            F.softmax(logits.view(-1, self.vocab_size), dim=-1),
            num_samples=1
        ).view(num_samples, self.max_length)
        
        return sequences

class ProteinProGAN(nn.Module):
    """Progressive Growing GAN for protein sequence generation"""
    
    def __init__(
        self,
        vocab_size: int = 21,
        latent_dim: int = 128,
        max_depth: int = 8,  # Max resolution depth
        start_depth: int = 4  # Starting sequence length
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.latent_dim = latent_dim
        self.max_depth = max_depth
        self.start_depth = start_depth
        
        # Initialize generator and discriminator
        self.generator = ProteinGenerator(
            latent_dim=latent_dim,
            vocab_size=vocab_size,
            max_length=2**start_depth
        )
        
        self.discriminator = ProteinDiscriminator(
            vocab_size=vocab_size,
            max_length=2**start_depth
        )
        
        # Growth parameters
        self.current_depth = 0
        self.alpha = 1.0  # Fade-in factor
        
    def grow_network(self, depth: int):
        """Grow network to higher resolution"""
        if depth <= self.current_depth:
            return
        
        # Update current depth
        self.current_depth = depth
        
        # Update sequence lengths
        new_length = 2**depth
        self.generator.max_length = new_length
        self.discriminator.max_length = new_length
        
        # Note: In practice, this would involve more complex growth logic
        # including fading in new layers and growing existing ones
        print(f"Grown network to depth {depth} (sequence length {new_length})")
    
    def fade_in_new_layers(self, old_output, new_output, alpha: float):
        """Fade in new layers during growth"""
        return alpha * new_output + (1 - alpha) * old_output
    
    def forward_generator(self, noise: torch.Tensor, return_sequences: bool = True) -> torch.Tensor:
        """Forward pass through generator"""
        return self.generator(noise, return_sequences)
    
    def forward_discriminator(self, sequences: torch.Tensor) -> torch.Tensor:
        """Forward pass through discriminator"""
        return self.discriminator(sequences)

# Quality assessment models
class SequenceQualityPredictor(nn.Module):
    """Predicts quality metrics for generated protein sequences"""
    
    def __init__(self, vocab_size: int = 21, embed_dim: int = 128, max_length: int = 512):
        super().__init__()
        self.embedding = ProteinSequenceEmbedding(vocab_size, embed_dim, max_length)
        
        # Multi-task heads for different quality metrics
        self.quality_heads = nn.ModuleDict({
            'diversity': nn.Linear(embed_dim, 1),
            'foldability': nn.Linear(embed_dim, 1),
            'stability': nn.Linear(embed_dim, 1),
            'synthetic': nn.Linear(embed_dim, 1)
        })
        
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        
    def forward(self, sequences: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Predict quality metrics"""
        # Embed sequences
        x = self.embedding(sequences)
        x = x.transpose(1, 2)  # (batch_size, embed_dim, max_length)
        
        # Pool to sequence level
        x = self.avg_pool(x).squeeze(-1)  # (batch_size, embed_dim)
        
        # Predict each quality metric
        predictions = {}
        for metric_name, head in self.quality_heads.items():
            predictions[metric_name] = torch.sigmoid(head(x))
        
        return predictions

class ProteinSequenceClassifier(nn.Module):
    """Multi-class classifier for protein sequence properties"""
    
    def __init__(
        self,
        vocab_size: int = 21,
        embed_dim: int = 256,
        max_length: int = 512,
        num_classes: int = 10
    ):
        super().__init__()
        self.embedding = ProteinSequenceEmbedding(vocab_size, embed_dim, max_length)
        
        # Feature extraction
        self.feature_layers = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        # Classification head
        self.classifier = nn.Linear(128, num_classes)
        
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        
    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        """Classify protein sequences"""
        # Embed sequences
        x = self.embedding(sequences)
        x = x.transpose(1, 2)  # (batch_size, embed_dim, max_length)
        
        # Pool to sequence level
        x = self.avg_pool(x).squeeze(-1)  # (batch_size, embed_dim)
        
        # Extract features
        features = self.feature_layers(x)
        
        # Classify
        logits = self.classifier(features)
        
        return logits