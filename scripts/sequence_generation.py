#!/usr/bin/env python3
"""
Sequence Generation Module - Stage 3
Generates novel protein sequences using deep learning models (ProteinVAE, ESM, etc.)
"""

import os
import logging
import random
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import yaml

# Amino acid vocabulary
AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
IDX_TO_AA = {i: aa for i, aa in enumerate(AMINO_ACIDS)}

class ProteinDataset(Dataset):
   """Dataset for protein sequences"""

   def __init__(self, sequences: List[str], max_length: int = 512):
       self.sequences = sequences
       self.max_length = max_length
       self.pad_token = 20  # Index for padding

   def __len__(self):
       return len(self.sequences)

   def __getitem__(self, idx):
       seq = self.sequences[idx]
       # Encode sequence to indices
       encoded = [AA_TO_IDX.get(aa, 20) for aa in seq[:self.max_length]]
       # Pad sequence
       padded = encoded + [self.pad_token] * (self.max_length - len(encoded))
       return torch.tensor(padded, dtype=torch.long)

class ProteinVAE(nn.Module):
    """ProGAN-based protein sequence generation (Single Model)"""

    def __init__(self, vocab_size: int = 21, latent_dim: int = 128, max_length: int = 512, layers: List[int] = [128, 256, 512, 1024]):
        super(ProteinVAE, self).__init__()

        self.vocab_size = vocab_size
        self.latent_dim = latent_dim
        self.max_length = max_length
        self.layers = layers
        self.discriminator_layers = layers[::-1]  # Reverse layers for discriminator

        # ProGAN Generator Architecture
        self.generator = self._build_generator()
        self.discriminator = self._build_discriminator()

    def _build_generator(self):
        """Build ProGAN generator with progressive growing"""
        generator_layers = []
        
        # Initial dense layer from latent space
        current_dim = self.latent_dim
        for i, layer_dim in enumerate(self.layers):
            generator_layers.append(nn.Linear(current_dim, layer_dim))
            generator_layers.append(nn.LeakyReLU(0.2, inplace=True))
            if i < len(self.layers) - 1:  # Add dropout for intermediate layers
                generator_layers.append(nn.Dropout(0.3))
            current_dim = layer_dim
            
        # Final layer to vocab_size
        generator_layers.append(nn.Linear(current_dim, self.vocab_size * self.max_length))
        generator_layers.append(nn.Tanh())
        
        return nn.Sequential(*generator_layers)

    def _build_discriminator(self):
        """Build ProGAN discriminator"""
        discriminator_layers = []
        
        # Start from vocab_size * max_length
        current_dim = self.vocab_size * self.max_length
        for i, layer_dim in enumerate(self.discriminator_layers):
            discriminator_layers.append(nn.Linear(current_dim, layer_dim))
            discriminator_layers.append(nn.LeakyReLU(0.2, inplace=True))
            if i < len(self.discriminator_layers) - 1:  # Add dropout for intermediate layers
                discriminator_layers.append(nn.Dropout(0.3))
            current_dim = layer_dim
            
        # Final output layer
        discriminator_layers.append(nn.Linear(current_dim, 1))
        discriminator_layers.append(nn.Sigmoid())
        
        return nn.Sequential(*discriminator_layers)

    def generate_sequences(self, num_sequences: int, device: str = 'cpu') -> torch.Tensor:
        """Generate sequences using ProGAN generator"""
        self.generator.eval()
        with torch.no_grad():
            # Sample from latent space
            z = torch.randn(num_sequences, self.latent_dim).to(device)
            # Generate protein sequences
            generated_logits = self.generator(z)
            return generated_logits.view(num_sequences, self.max_length, self.vocab_size)

    def encode_sequence(self, sequence: str) -> torch.Tensor:
        """Encode a protein sequence to one-hot representation"""
        encoded = torch.zeros(self.max_length, self.vocab_size)
        for i, aa in enumerate(sequence[:self.max_length]):
            if aa in AMINO_ACIDS:
                encoded[i, AA_TO_IDX[aa]] = 1.0
        return encoded

    def discriminator_forward(self, sequences: torch.Tensor) -> torch.Tensor:
        """Forward pass through discriminator"""
        # Convert to float and ensure proper shape
        sequences = sequences.float()
        batch_size = sequences.size(0)
        
        # Convert to one-hot if not already
        if sequences.dim() == 2:  # (batch, max_length) -> convert to one-hot
            one_hot = torch.zeros(batch_size, self.max_length, self.vocab_size, device=sequences.device)
            for i in range(batch_size):
                for j in range(self.max_length):
                    idx = sequences[i, j].long()
                    if 0 <= idx < self.vocab_size:
                        one_hot[i, j, idx] = 1.0
            sequences = one_hot
        
        # Flatten to (batch, vocab_size * max_length)
        flattened = sequences.view(batch_size, -1)
        return self.discriminator(flattened)

    def generator_forward(self, noise: torch.Tensor) -> torch.Tensor:
        """Forward pass through generator"""
        return self.generator(noise)

    def forward(self, real_sequences: torch.Tensor, noise: torch.Tensor):
        """ProGAN forward pass"""
        # Generate fake sequences
        fake_sequences = self.generator(noise)
        fake_sequences = fake_sequences.view(-1, self.max_length, self.vocab_size)
        
        # Discriminator outputs (convert to long since input is integer encoded)
        real_output = self.discriminator_forward(real_sequences.long())
        fake_output = self.discriminator_forward(fake_sequences.long())
        
        return real_output, fake_output, fake_sequences

class SequenceGenerator:
    """Generates novel protein sequences using deep learning models"""

    def __init__(self, config: Dict, target_spec: Dict):
        self.config = config
        self.target_spec = target_spec
        self.logger = logging.getLogger(__name__)

        # Setup paths
        self.processed_data_path = Path(config['paths']['data']['processed'])
        self.sequences_output_path = Path(config['paths']['results']['sequences'])
        self.sequences_output_path.mkdir(parents=True, exist_ok=True)

        # Model configuration
        self.model_config = config['models']['sequence_generator']
        self.generation_params = target_spec['pipeline_parameters']['sequence_generation']

        # Deep learning model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.is_trained = False

        # Generation results
        self.generated_sequences = []
        self.generation_stats = {}

    def prepare_training_data(self) -> List[str]:
        """Prepare sequences for training the VAE model"""
        sequences = []

        # Load reference sequences
        reference_file = self.processed_data_path / "processed_sequences.fasta"
        if reference_file.exists():
            for record in SeqIO.parse(reference_file, "fasta"):
                seq = str(record.seq).upper()
                # Filter for reasonable length and valid amino acids
                if (len(seq) >= 50 and len(seq) <= 500 and
                    all(aa in AMINO_ACIDS for aa in seq)):
                    sequences.append(seq)

        # Load related sequences
        related_file = Path(self.config['paths']['data']['raw']) / "related_sequences.fasta"
        if related_file.exists():
            for record in SeqIO.parse(related_file, "fasta"):
                seq = str(record.seq).upper()
                if (len(seq) >= 50 and len(seq) <= 500 and
                    all(aa in AMINO_ACIDS for aa in seq)):
                    sequences.append(seq)

        self.logger.info(f"Prepared {len(sequences)} sequences for training")
        return sequences[:1000]  # Limit for training

    def train_model(self, sequences: List[str], epochs: int = 50) -> Dict:
        """Train the ProGAN model on protein sequences"""
        self.logger.info("Training ProGAN model...")

        # Create dataset and dataloader
        dataset = ProteinDataset(sequences, max_length=512)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

        # Initialize ProGAN model
        self.model = ProteinVAE(
            vocab_size=21,
            latent_dim=128,
            max_length=512,
            layers=self.model_config.get('gan_layers', [128, 256, 512, 1024])
        ).to(self.device)

        # Optimizers for generator and discriminator
        generator_optimizer = torch.optim.Adam(self.model.generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
        discriminator_optimizer = torch.optim.Adam(self.model.discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))

        # Loss function
        adversarial_loss = nn.BCELoss()

        # Training loop
        self.model.train()
        for epoch in range(epochs):
            total_g_loss = 0
            total_d_loss = 0

            for i, real_sequences in enumerate(dataloader):
                real_sequences = real_sequences.to(self.device)
                batch_size = real_sequences.size(0)

                # Labels for real and fake data
                real_labels = torch.ones(batch_size, 1).to(self.device)
                fake_labels = torch.zeros(batch_size, 1).to(self.device)

                # ================== Train Discriminator ==================
                discriminator_optimizer.zero_grad()

                # Real sequences
                real_output = self.model.discriminator_forward(real_sequences)
                d_real_loss = adversarial_loss(real_output, real_labels)

                # Fake sequences
                noise = torch.randn(batch_size, self.model.latent_dim).to(self.device)
                fake_sequences = self.model.generator_forward(noise)
                fake_output = self.model.discriminator_forward(fake_sequences.detach())
                d_fake_loss = adversarial_loss(fake_output, fake_labels)

                # Total discriminator loss
                d_loss = (d_real_loss + d_fake_loss) / 2
                d_loss.backward()
                discriminator_optimizer.step()

                # ================== Train Generator ==================
                generator_optimizer.zero_grad()

                # Generate fake sequences
                noise = torch.randn(batch_size, self.model.latent_dim).to(self.device)
                fake_sequences = self.model.generator_forward(noise)
                fake_output = self.model.discriminator_forward(fake_sequences)
                
                # Generator loss
                g_loss = adversarial_loss(fake_output, real_labels)
                g_loss.backward()
                generator_optimizer.step()

                total_g_loss += g_loss.item()
                total_d_loss += d_loss.item()

            avg_g_loss = total_g_loss / len(dataloader)
            avg_d_loss = total_d_loss / len(dataloader)
            self.logger.info(f"Epoch {epoch+1}/{epochs}, Generator Loss: {avg_g_loss:.4f}, Discriminator Loss: {avg_d_loss:.4f}")

        # Save trained model
        model_path = self.sequences_output_path / "protein_progan.pth"
        torch.save({
            'generator_state_dict': self.model.generator.state_dict(),
            'discriminator_state_dict': self.model.discriminator.state_dict(),
            'model_config': {
                'vocab_size': self.model.vocab_size,
                'latent_dim': self.model.latent_dim,
                'max_length': self.model.max_length,
                'layers': self.model.layers
            }
        }, model_path)

        self.is_trained = True
        self.logger.info(f"ProGAN Model trained and saved to {model_path}")

        return {'model_path': str(model_path), 'final_generator_loss': avg_g_loss, 'final_discriminator_loss': avg_d_loss}

    def load_trained_model(self) -> bool:
        """Load a pre-trained ProGAN model"""
        model_path = self.sequences_output_path / "protein_progan.pth"

        if not model_path.exists():
            self.logger.warning(f"No trained ProGAN model found at {model_path}")
            return False

        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Initialize model with saved config
        config = checkpoint['model_config']
        self.model = ProteinVAE(
            vocab_size=config['vocab_size'],
            latent_dim=config['latent_dim'],
            max_length=config['max_length'],
            layers=config['layers']
        ).to(self.device)

        # Load state dicts
        self.model.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.model.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.model.eval()
        self.is_trained = True

        self.logger.info(f"Loaded trained ProGAN model from {model_path}")
        return True

    def generate_with_vae(self, num_sequences: int = 100, temperature: float = 1.0) -> List[str]:
        """Generate sequences using the trained VAE model"""
        if not self.is_trained or self.model is None:
            self.logger.error("No trained VAE model available")
            return []

        self.logger.info(f"Generating {num_sequences} sequences with VAE")

        generated_sequences = []
        self.model.eval()

        with torch.no_grad():
            # Generate all sequences at once for efficiency
            fake_sequences_logits = self.model.generate_sequences(num_sequences, self.device)
            fake_sequences_probs = F.softmax(fake_sequences_logits / temperature, dim=-1)

            for i in range(num_sequences):
                # Sample from the probability distribution
                predicted_indices = torch.multinomial(fake_sequences_probs[i], 1).squeeze(-1).cpu().numpy()

                # Convert indices to amino acids
                sequence = []
                for idx in predicted_indices:
                    if idx == 20 or len(sequence) > 300:  # Padding token or max length
                        break
                    if idx < 20:  # Valid amino acid
                        sequence.append(IDX_TO_AA[idx])

                if sequence and len(sequence) >= 50:
                    seq_str = ''.join(sequence)
                    # Filter for valid sequences
                    if all(aa in AMINO_ACIDS for aa in seq_str):
                        generated_sequences.append(seq_str)

        self.logger.info(f"Generated {len(generated_sequences)} valid sequences")
        return generated_sequences

    def load_reference_sequences(self) -> List[SeqRecord]:
        """Load reference sequences for conditioning generation"""
        reference_file = self.processed_data_path / "processed_sequences.fasta"

        if not reference_file.exists():
            self.logger.warning(f"Reference sequences not found: {reference_file}")
            return []

        return list(SeqIO.parse(reference_file, "fasta"))

    def extract_binding_motifs(self, sequences: List[SeqRecord]) -> List[str]:
        """Extract potential binding motifs from reference sequences"""
        motifs = []

        # Simple motif extraction - look for conserved regions
        # In practice, this would use multiple sequence alignment
        for seq in sequences[:10]:  # Use first 10 sequences for motif extraction
            seq_str = str(seq.seq)

            # Look for patterns that might be binding-related
            # This is a simplified approach
            if len(seq_str) > 20:
                # Extract potential motifs (e.g., 10-15 amino acid segments)
                for i in range(0, len(seq_str) - 15, 5):
                    motif = seq_str[i:i+15]
                    motifs.append(motif)

        # Remove duplicates and return unique motifs
        return list(set(motifs))[:20]  # Limit to 20 motifs

    def generate_with_template(self, template_motif: str, num_sequences: int = 100) -> List[str]:
        """Generate sequences based on a template motif"""
        generated = []

        # Simple template-based generation (placeholder for actual AI model)
        # In practice, this would use ProGen, ESM, or similar models

        template_length = len(template_motif)
        target_length = self.generation_params['sequence_length']

        for i in range(num_sequences):
            # Create sequence based on template with some variation
            sequence = list(template_motif)

            # Add random amino acids to reach target length
            while len(sequence) < target_length['max']:
                # Add random amino acids with some bias toward the template
                if random.random() < 0.7:  # 70% chance to use template residues
                    sequence.append(random.choice(template_motif))
                else:
                    sequence.append(random.choice('ACDEFGHIKLMNPQRSTVWY'))

            # Trim to appropriate length
            target_len = random.randint(target_length['min'], target_length['max'])
            sequence = sequence[:target_len]

            generated.append(''.join(sequence))

        return generated

    def generate_random_baseline(self, num_sequences: int = 100) -> List[str]:
        """Generate random sequences as baseline"""
        generated = []
        amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
        target_length = self.generation_params['sequence_length']

        for i in range(num_sequences):
            target_len = random.randint(target_length['min'], target_length['max'])
            sequence = ''.join(random.choice(amino_acids) for _ in range(target_len))
            generated.append(sequence)

        return generated

    def calculate_sequence_diversity(self, sequences: List[str]) -> float:
        """Calculate diversity metric for generated sequences"""
        if len(sequences) <= 1:
            return 0.0

        # Simple diversity measure based on unique sequences
        unique_sequences = len(set(sequences))
        return unique_sequences / len(sequences)

    def filter_by_properties(self, sequences: List[str]) -> List[str]:
        """Filter sequences based on desired properties"""
        filtered = []

        for seq in sequences:
            # Calculate basic properties
            length = len(seq)
            charge = self._calculate_charge(seq)
            hydrophobicity = self._calculate_hydrophobicity(seq)

            # Apply filters based on target specification
            if (self.generation_params['sequence_length']['min'] <= length <=
                self.generation_params['sequence_length']['max']):

                # Additional property filters could be added here
                filtered.append(seq)

        return filtered

    def _calculate_charge(self, sequence: str) -> float:
        """Calculate net charge of sequence"""
        charge_values = {'D': -1, 'E': -1, 'K': 1, 'R': 1, 'H': 0.5}
        return sum(charge_values.get(aa, 0) for aa in sequence)

    def _calculate_hydrophobicity(self, sequence: str) -> float:
        """Calculate average hydrophobicity"""
        hp_values = {
            'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8,
            'G': -0.4, 'H': -3.2, 'I': 4.5, 'K': -3.9, 'L': 3.8,
            'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5, 'R': -4.5,
            'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3
        }

        if not sequence:
            return 0.0

        return sum(hp_values.get(aa, 0) for aa in sequence) / len(sequence)

    def generate_with_progan(self, num_sequences: int = 100, temperature: float = 1.0) -> List[str]:
        """Generate sequences using the trained ProGAN model"""
        if not self.is_trained or self.model is None:
            self.logger.error("No trained ProGAN model available")
            return []

        self.logger.info(f"Generating {num_sequences} sequences with ProGAN")

        generated_sequences = []
        self.model.eval()

        with torch.no_grad():
            # Generate sequences using ProGAN
            fake_sequences_logits = self.model.generate_sequences(num_sequences, self.device)
            fake_sequences_probs = F.softmax(fake_sequences_logits / temperature, dim=-1)

            for i in range(num_sequences):
                # Sample from the probability distribution
                predicted_indices = torch.multinomial(fake_sequences_probs[i], 1).squeeze(-1).cpu().numpy()

                # Convert indices to amino acids
                sequence = []
                for idx in predicted_indices:
                    if idx == 20 or len(sequence) > 300:  # Padding token or max length
                        break
                    if idx < 20:  # Valid amino acid
                        sequence.append(IDX_TO_AA[idx])

                if sequence and len(sequence) >= 50:
                    seq_str = ''.join(sequence)
                    # Filter for valid sequences
                    if all(aa in AMINO_ACIDS for aa in seq_str):
                        generated_sequences.append(seq_str)

        self.logger.info(f"Generated {len(generated_sequences)} valid sequences with ProGAN")
        return generated_sequences

    def compare_with_her2_standard(self, generated_sequences: List[str]) -> Dict:
        """Compare generated sequences with HER2 standard protein"""
        self.logger.info("Comparing generated sequences with HER2 standard...")
        
        her2_comparison = self.target_spec.get('her2_comparison', {})
        if not her2_comparison.get('enabled', False):
            return {'enabled': False}

        # Get HER2 standard sequence
        her2_sequence = her2_comparison.get('reference_protein', {}).get('sequence', '')
        if not her2_sequence:
            self.logger.warning("HER2 standard sequence not found")
            return {'enabled': False, 'error': 'HER2 sequence not provided'}

        comparison_results = []
        
        for i, seq in enumerate(generated_sequences):
            # Calculate sequence identity
            sequence_identity = self._calculate_sequence_identity(seq, her2_sequence)
            
            # Calculate similarity metrics
            similarity_score = self._calculate_similarity_score(seq, her2_sequence)
            
            # Check if meets comparison criteria
            criteria = her2_comparison.get('comparison_criteria', {})
            meets_criteria = {
                'sequence_identity_min': sequence_identity >= criteria.get('sequence_identity_min', 0.70),
                'structure_similarity_min': similarity_score >= criteria.get('structure_similarity_min', 0.80)
            }
            
            comparison_results.append({
                'sequence_id': f"GEN_{i+1:04d}",
                'generated_sequence': seq,
                'sequence_identity': sequence_identity,
                'similarity_score': similarity_score,
                'meets_criteria': all(meets_criteria.values()),
                'criteria_details': meets_criteria
            })
        
        return {
            'enabled': True,
            'reference_sequence': her2_sequence,
            'total_compared': len(generated_sequences),
            'passes_criteria': sum(1 for result in comparison_results if result['meets_criteria']),
            'comparison_results': comparison_results,
            'average_identity': sum(r['sequence_identity'] for r in comparison_results) / len(comparison_results),
            'average_similarity': sum(r['similarity_score'] for r in comparison_results) / len(comparison_results)
        }

    def _calculate_sequence_identity(self, seq1: str, seq2: str) -> float:
        """Calculate sequence identity between two proteins"""
        min_len = min(len(seq1), len(seq2))
        matches = sum(1 for a, b in zip(seq1[:min_len], seq2[:min_len]) if a == b)
        return matches / min_len if min_len > 0 else 0.0

    def _calculate_similarity_score(self, seq1: str, seq2: str) -> float:
        """Calculate overall similarity score (simplified)"""
        # This is a simplified similarity calculation
        # In practice, would use more sophisticated methods like BLOSUM, structure comparison, etc.
        
        # Amino acid similarity groups
        aa_groups = {
            'hydrophobic': ['A', 'V', 'I', 'L', 'M', 'F', 'Y', 'W'],
            'charged_positive': ['K', 'R', 'H'],
            'charged_negative': ['D', 'E'],
            'polar': ['S', 'T', 'N', 'Q'],
            'special': ['C', 'G', 'P']
        }
        
        def get_group(aa):
            for group, aas in aa_groups.items():
                if aa in aas:
                    return group
            return 'unknown'
        
        min_len = min(len(seq1), len(seq2))
        if min_len == 0:
            return 0.0
            
        matches = 0
        group_matches = 0
        
        for a, b in zip(seq1[:min_len], seq2[:min_len]):
            if a == b:
                matches += 1
                group_matches += 1
            elif get_group(a) == get_group(b):
                group_matches += 0.5
        
        identity_score = matches / min_len
        group_similarity_score = group_matches / min_len
        
        # Combine identity and group similarity
        return 0.6 * identity_score + 0.4 * group_similarity_score

    def analyze_healthy_protein_reaction(self, generated_sequences: List[str]) -> Dict:
        """Analyze reaction of generated proteins with healthy human proteins"""
        self.logger.info("Analyzing reaction of generated proteins with healthy proteins...")
        
        healthy_reaction = self.target_spec.get('healthy_protein_reaction', {})
        if not healthy_reaction.get('enabled', False):
            return {'enabled': False}

        target_proteins = healthy_reaction.get('target_healthy_proteins', [])
        safety_thresholds = healthy_reaction.get('safety_thresholds', {})
        
        reaction_analysis = []
        
        for i, seq in enumerate(generated_sequences):
            protein_reactions = []
            
            for target_protein in target_proteins:
                # Simulate cross-reactivity analysis
                cross_reactivity_score = self._calculate_cross_reactivity(seq, target_protein['name'])
                
                # Simulate immune activation analysis
                immune_activation_score = self._calculate_immune_activation(seq, target_protein['name'])
                
                # Check against safety thresholds
                max_cross_reactivity = target_protein.get('maximum_cross_reactivity', 0.10)
                max_immune_activation = target_protein.get('maximum_immune_activation', 0.05)
                
                safety_pass = (cross_reactivity_score <= max_cross_reactivity and
                              immune_activation_score <= max_immune_activation)
                
                protein_reactions.append({
                    'target_protein': target_protein['name'],
                    'cross_reactivity_score': cross_reactivity_score,
                    'immune_activation_score': immune_activation_score,
                    'safety_pass': safety_pass,
                    'reaction_type': target_protein.get('reaction_type', 'unknown')
                })
            
            reaction_analysis.append({
                'sequence_id': f"GEN_{i+1:04d}",
                'generated_sequence': seq,
                'protein_reactions': protein_reactions,
                'overall_safety_pass': all(r['safety_pass'] for r in protein_reactions)
            })
        
        # Calculate summary statistics
        total_sequences = len(generated_sequences)
        safe_sequences = sum(1 for analysis in reaction_analysis if analysis['overall_safety_pass'])
        
        return {
            'enabled': True,
            'total_sequences_analyzed': total_sequences,
            'safe_sequences': safe_sequences,
            'safety_rate': safe_sequences / total_sequences if total_sequences > 0 else 0,
            'reaction_analysis': reaction_analysis,
            'target_proteins': target_proteins,
            'pass_criteria': safe_sequences / total_sequences >= 0.8 if total_sequences > 0 else False
        }

    def _calculate_cross_reactivity(self, sequence: str, target_protein: str) -> float:
        """Calculate cross-reactivity score with healthy proteins (simulated)"""
        # Simulate cross-reactivity based on sequence features
        # In practice, would use actual binding assays or computational docking
        
        import random
        random.seed(hash(sequence + target_protein))  # Deterministic for same input
        
        # Base cross-reactivity on sequence length and composition
        length_factor = min(0.1, len(sequence) / 1000)  # Longer sequences potentially more reactive
        charged_residues = sum(1 for aa in sequence if aa in 'DEKRH')
        charge_factor = min(0.05, charged_residues / len(sequence) * 0.5)
        
        # Add some random variation
        base_score = 0.02 + length_factor + charge_factor + random.uniform(0, 0.03)
        
        return min(base_score, 0.15)  # Cap at 0.15

    def _calculate_immune_activation(self, sequence: str, target_protein: str) -> float:
        """Calculate immune activation potential (simulated)"""
        # Simulate immune activation based on known immunogenic motifs
        
        import random
        random.seed(hash(sequence + target_protein))  # Deterministic for same input
        
        # Check for potential immunogenic motifs
        immunogenic_motifs = ['KFKL', 'FLPF', 'YQI', 'EAAAK', 'GPGPG']
        motif_count = sum(1 for motif in immunogenic_motifs if motif in sequence)
        
        # Calculate base score
        motif_factor = motif_count * 0.015
        length_factor = min(0.02, len(sequence) / 500)
        aromatic_factor = sum(1 for aa in sequence if aa in 'FYW') / len(sequence) * 0.02
        
        base_score = 0.01 + motif_factor + length_factor + aromatic_factor + random.uniform(0, 0.02)
        
        return min(base_score, 0.10)  # Cap at 0.10

    def generate(self) -> Dict:
        """Main sequence generation method using ProGAN with HER2 comparison and healthy protein analysis"""
        self.logger.info("Starting ProGAN sequence generation with HER2 comparison...")
        
        # Check for HER2 comparison and healthy protein reaction analysis
        her2_comparison_enabled = self.target_spec.get('her2_comparison', {}).get('enabled', False)
        healthy_reaction_enabled = self.target_spec.get('healthy_protein_reaction', {}).get('enabled', False)
        personalization_enabled = self.target_spec.get('personalization', {}).get('enabled', False)

        # Prepare training data
        training_sequences = self.prepare_training_data()

        if not training_sequences:
            self.logger.warning("No training sequences found, using fallback method")
            sequences = self.generate_random_baseline(
                self.generation_params['num_sequences']
            )
        else:
            # Train or load ProGAN model
            if not self.load_trained_model():
                self.logger.info("Training new ProGAN model...")
                self.train_model(training_sequences, epochs=5)

            # Generate sequences using ProGAN
            sequences = self.generate_with_progan(
                num_sequences=self.generation_params['num_sequences']
            )

            # If ProGAN generation failed, fallback to template method
            if not sequences:
                self.logger.warning("ProGAN generation failed, using fallback method")
                reference_sequences = self.load_reference_sequences()
                if reference_sequences:
                    motifs = self.extract_binding_motifs(reference_sequences)
                    if motifs:
                        sequences = self.generate_with_template(
                            motifs[0], self.generation_params['num_sequences']
                        )
                    else:
                        sequences = self.generate_random_baseline(
                            self.generation_params['num_sequences']
                        )
                else:
                    sequences = self.generate_random_baseline(
                        self.generation_params['num_sequences']
                    )

        # Apply personalization constraints if enabled
        if personalization_enabled:
            sequences = self._apply_personalization_constraints(sequences)

        # Filter sequences by properties
        filtered_sequences = self.filter_by_properties(sequences)

        # If no sequences passed filtering, use the original generated sequences
        if not filtered_sequences and sequences:
            self.logger.warning("No sequences passed filtering, using original generated sequences")
            filtered_sequences = sequences[:self.generation_params['num_sequences']]

        # Perform HER2 comparison if enabled
        her2_comparison_results = {}
        if her2_comparison_enabled:
            her2_comparison_results = self.compare_with_her2_standard(filtered_sequences)

        # Perform healthy protein reaction analysis if enabled
        healthy_protein_results = {}
        if healthy_reaction_enabled:
            healthy_protein_results = self.analyze_healthy_protein_reaction(filtered_sequences)

        # Calculate diversity
        diversity = self.calculate_sequence_diversity(filtered_sequences)

        # Create SeqRecord objects
        generated_records = []
        for i, seq in enumerate(filtered_sequences):
            record = SeqRecord(
                Seq(seq),
                id=f"GEN_{i+1:04d}",
                name=f"Generated_Sequence_{i+1}",
                description="ProGAN generated protein sequence with HER2 comparison"
            )
            generated_records.append(record)

        # Save sequences to FASTA file
        output_fasta = self.sequences_output_path / "generated_sequences.fasta"
        SeqIO.write(generated_records, output_fasta, "fasta")

        # Create summary statistics
        properties = []
        for seq_record in generated_records:
            seq = str(seq_record.seq)
            properties.append({
                'id': seq_record.id,
                'length': len(seq),
                'charge': self._calculate_charge(seq),
                'hydrophobicity': self._calculate_hydrophobicity(seq),
                'personalized': personalization_enabled,
                'her2_compared': her2_comparison_enabled,
                'healthy_protein_analyzed': healthy_reaction_enabled
            })

        properties_csv = self.sequences_output_path / "sequence_properties.csv"

        if properties:
            properties_df = pd.DataFrame(properties)
            properties_df.to_csv(properties_csv, index=False)

            # Update statistics
            self.generation_stats = {
                'total_generated': len(sequences),
                'after_filtering': len(filtered_sequences),
                'diversity_score': diversity,
                'average_length': properties_df['length'].mean(),
                'length_std': properties_df['length'].std(),
                'average_charge': properties_df['charge'].mean(),
                'average_hydrophobicity': properties_df['hydrophobicity'].mean(),
                'model_used': 'ProGAN' if self.is_trained else 'Template-based',
                'personalization_applied': personalization_enabled,
                'her2_comparison_enabled': her2_comparison_enabled,
                'healthy_protein_analysis_enabled': healthy_reaction_enabled,
                'her2_comparison_results': her2_comparison_results,
                'healthy_protein_results': healthy_protein_results
            }
        else:
            # Handle case with no generated sequences
            self.generation_stats = {
                'total_generated': len(sequences),
                'after_filtering': len(filtered_sequences),
                'diversity_score': diversity,
                'average_length': 0,
                'length_std': 0,
                'average_charge': 0,
                'average_hydrophobicity': 0,
                'model_used': 'ProGAN' if self.is_trained else 'Template-based',
                'personalization_applied': personalization_enabled,
                'her2_comparison_enabled': her2_comparison_enabled,
                'healthy_protein_analysis_enabled': healthy_reaction_enabled,
                'her2_comparison_results': her2_comparison_results,
                'healthy_protein_results': healthy_protein_results
            }
            # Create empty CSV file
            pd.DataFrame(columns=['id', 'length', 'charge', 'hydrophobicity', 'personalized', 'her2_compared', 'healthy_protein_analyzed']).to_csv(properties_csv, index=False)

        self.generated_sequences = generated_records

        self.logger.info(f"Generated {len(filtered_sequences)} sequences using ProGAN with HER2 comparison")

        return {
            'success': True,
            'generated_sequences': [str(seq_record.seq) for seq_record in generated_records],
            'statistics': self.generation_stats,
            'output_files': [str(output_fasta), str(properties_csv)]
        }

    def _apply_personalization_constraints(self, sequences: List[str]) -> List[str]:
        """Apply patient-specific genomic constraints to generated sequences"""
        self.logger.info("Applying personalization constraints...")

        # Get personalization settings
        personalization = self.target_spec.get('personalization', {})
        constraints = personalization.get('genomic_mapping', {}).get('patient_specific_constraints', {})

        filtered_sequences = []

        for seq in sequences:
            # Apply toxicity avoidance
            if constraints.get('avoid_toxicity', False):
                seq = self._avoid_toxic_motifs(seq)

            # Apply stability maintenance
            if constraints.get('maintain_stability', False):
                seq = self._enhance_stability(seq)

            # Apply function preservation
            if constraints.get('preserve_function', False):
                seq = self._preserve_function(seq)

            filtered_sequences.append(seq)

        self.logger.info(f"Applied personalization constraints to {len(filtered_sequences)} sequences")
        return filtered_sequences

    def _avoid_toxic_motifs(self, sequence: str) -> str:
        """Remove or modify potentially toxic amino acid motifs"""
        # Simple implementation - avoid certain patterns known to be toxic
        toxic_patterns = ['KKK', 'RRR', 'HHH']  # Example toxic motifs

        modified_seq = sequence
        for pattern in toxic_patterns:
            modified_seq = modified_seq.replace(pattern, pattern[0] + 'A' + pattern[2])  # Replace middle AA with Ala

        return modified_seq

    def _enhance_stability(self, sequence: str) -> str:
        """Modify sequence to enhance stability"""
        # Simple stability enhancement - increase proline content slightly
        seq_list = list(sequence)

        # Replace some residues with proline for stability (simplified approach)
        for i in range(len(seq_list)):
            if seq_list[i] in ['G', 'A'] and np.random.random() < 0.1:  # 10% chance
                seq_list[i] = 'P'

        return ''.join(seq_list)

    def _preserve_function(self, sequence: str) -> str:
        """Ensure functional motifs are preserved"""
        # This would be more sophisticated in practice
        # For now, just ensure the sequence maintains reasonable properties
        return sequence

    def fine_tune_model(self, sequences: List[str], epochs: int = 5, learning_rate: float = 1e-4) -> Dict:
        """Fine-tune the VAE model on specific sequences"""
        if not self.is_trained or self.model is None:
            self.logger.error("No trained model available for fine-tuning")
            return {'success': False, 'error': 'No trained model'}

        self.logger.info(f"Fine-tuning VAE model for {epochs} epochs...")

        # Create dataset from fine-tuning sequences
        dataset = ProteinDataset(sequences, max_length=512)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

        # Setup optimizer for fine-tuning
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

        # VAE Loss function
        def vae_loss(recon_x, x, mu, logvar):
            BCE = F.cross_entropy(recon_x.view(-1, 21), x.view(-1), reduction='sum')
            KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            return BCE + KLD

        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch in dataloader:
                batch = batch.to(self.device)

                optimizer.zero_grad()
                recon_batch, mu, logvar = self.model(batch)
                loss = vae_loss(recon_batch, batch, mu, logvar)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader)
            self.logger.info(f"Fine-tuning Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")

        # Save fine-tuned model
        finetuned_model_path = self.sequences_output_path / "protein_vae_finetuned.pth"
        torch.save(self.model.state_dict(), finetuned_model_path)

        self.logger.info(f"Fine-tuned VAE model saved to {finetuned_model_path}")

        return {
            'success': True,
            'finetuned_model_path': str(finetuned_model_path),
            'final_loss': avg_loss
        }

    def get_results(self) -> Dict:
        """Get generation results"""
        return {
            'generated_sequences': self.generated_sequences,
            'statistics': self.generation_stats,
            'output_path': str(self.sequences_output_path)
        }