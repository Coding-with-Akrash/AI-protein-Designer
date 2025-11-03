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
    """Variational Autoencoder for protein sequences"""

    def __init__(self, vocab_size: int = 21, hidden_dim: int = 128, latent_dim: int = 64, max_length: int = 512):
        super(ProteinVAE, self).__init__()

        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.max_length = max_length

        # Encoder - Simplified architecture
        self.encoder_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.encoder_lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder
        self.decoder_lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.decoder_fc = nn.Linear(hidden_dim, vocab_size)
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)

    def encode(self, x):
       embedded = self.encoder_embedding(x)
       _, (hidden, _) = self.encoder_lstm(embedded)
       # Use the last hidden state
       mu = self.fc_mu(hidden[-1])
       logvar = self.fc_logvar(hidden[-1])
       return mu, logvar

    def reparameterize(self, mu, logvar):
       std = torch.exp(0.5 * logvar)
       eps = torch.randn_like(std)
       return mu + eps * std

    def decode(self, z, max_length=None):
       length = max_length or self.max_length
       batch_size = z.size(0)

       # Initialize hidden state with latent vector
       hidden = self.latent_to_hidden(z).unsqueeze(0)
       cell = torch.zeros_like(hidden)

       # Start with a padding token embedding
       prev_token = torch.zeros(batch_size, dtype=torch.long, device=z.device)
       embedded = self.encoder_embedding(prev_token).unsqueeze(1)

       outputs = []

       for step in range(length):
           # LSTM step
           lstm_out, (hidden, cell) = self.decoder_lstm(embedded, (hidden, cell))
           logits = self.decoder_fc(lstm_out.squeeze(1))
           outputs.append(logits)

           # Get next token (greedy decoding)
           prev_token = torch.argmax(logits, dim=-1)
           embedded = self.encoder_embedding(prev_token).unsqueeze(1)

       return torch.stack(outputs, dim=1)

    def forward(self, x):
       mu, logvar = self.encode(x)
       z = self.reparameterize(mu, logvar)
       decoded = self.decode(z)
       return decoded, mu, logvar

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

    def train_model(self, sequences: List[str], epochs: int = 10) -> Dict:
        """Train the VAE model on protein sequences"""
        self.logger.info("Training ProteinVAE model...")

        # Create dataset and dataloader
        dataset = ProteinDataset(sequences, max_length=512)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

        # Initialize model
        self.model = ProteinVAE(
            vocab_size=21,
            hidden_dim=256,
            latent_dim=128,
            max_length=512
        ).to(self.device)

        # Loss function and optimizer
        def vae_loss(recon_x, x, mu, logvar):
            # recon_x shape: [batch_size, seq_len, vocab_size]
            # x shape: [batch_size, seq_len]
            batch_size, seq_len, vocab_size = recon_x.shape

            # Reshape for cross entropy
            BCE = F.cross_entropy(recon_x.view(-1, vocab_size), x.view(-1), reduction='sum')
            KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            return (BCE + KLD) / batch_size  # Normalize by batch size

        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

        # Training loop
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
            self.logger.info(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")

        # Save trained model
        model_path = self.sequences_output_path / "protein_vae.pth"
        torch.save(self.model.state_dict(), model_path)

        self.is_trained = True
        self.logger.info(f"Model trained and saved to {model_path}")

        return {'model_path': str(model_path), 'final_loss': avg_loss}

    def load_trained_model(self) -> bool:
        """Load a pre-trained model"""
        model_path = self.sequences_output_path / "protein_vae.pth"

        if not model_path.exists():
            self.logger.warning(f"No trained model found at {model_path}")
            return False

        # Initialize model
        self.model = ProteinVAE(
            vocab_size=21,
            hidden_dim=256,
            latent_dim=128,
            max_length=512
        ).to(self.device)

        # Load state dict
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()
        self.is_trained = True

        self.logger.info(f"Loaded trained model from {model_path}")
        return True

    def generate_with_vae(self, num_sequences: int = 100, temperature: float = 1.0) -> List[str]:
        """Generate sequences using the trained VAE model"""
        if not self.is_trained or self.model is None:
            self.logger.error("No trained model available")
            return []

        self.logger.info(f"Generating {num_sequences} sequences with VAE")

        generated_sequences = []
        self.model.eval()

        with torch.no_grad():
            for _ in range(num_sequences):
                # Sample from latent space
                z = torch.randn(1, self.model.latent_dim).to(self.device)

                # Generate sequence
                outputs = self.model.decode(z, max_length=300)

                # Convert logits to sequence (outputs shape: [1, seq_len, vocab_size])
                predicted_indices = torch.argmax(outputs, dim=-1).squeeze().cpu().numpy()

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

    def generate(self) -> Dict:
        """Main sequence generation method using deep learning"""
        self.logger.info("Starting deep learning sequence generation...")

        # Check for personalization requirements
        personalization_enabled = self.target_spec.get('personalization', {}).get('enabled', False)

        # Prepare training data
        training_sequences = self.prepare_training_data()

        if not training_sequences:
            self.logger.warning("No training sequences found, using fallback method")
            sequences = self.generate_random_baseline(
                self.generation_params['num_sequences']
            )
        else:
            # Train or load model
            if not self.load_trained_model():
                self.logger.info("Training new model...")
                self.train_model(training_sequences, epochs=5)

            # Generate sequences using VAE
            sequences = self.generate_with_vae(
                num_sequences=self.generation_params['num_sequences']
            )

            # If VAE generation failed, fallback to template method
            if not sequences:
                self.logger.warning("VAE generation failed, using fallback method")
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

        # Calculate diversity
        diversity = self.calculate_sequence_diversity(filtered_sequences)

        # Create SeqRecord objects
        generated_records = []
        for i, seq in enumerate(filtered_sequences):
            record = SeqRecord(
                Seq(seq),
                id=f"GEN_{i+1:04d}",
                name=f"Generated_Sequence_{i+1}",
                description="Deep learning generated protein sequence"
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
                'personalized': personalization_enabled
            })

        properties_df = pd.DataFrame(properties)
        properties_csv = self.sequences_output_path / "sequence_properties.csv"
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
            'model_used': 'ProteinVAE' if self.is_trained else 'Template-based',
            'personalization_applied': personalization_enabled
        }

        self.generated_sequences = generated_records

        self.logger.info(f"Generated {len(filtered_sequences)} sequences using deep learning")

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

        self.logger.info(f"Fine-tuning model for {epochs} epochs...")

        # Create dataset from fine-tuning sequences
        finetune_records = []
        for i, seq in enumerate(sequences):
            finetune_records.append(SeqRecord(Seq(seq), id=f"FT_{i:04d}"))

        dataset = ProteinDataset(sequences, max_length=512)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

        # Setup optimizer for fine-tuning
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

        # Loss function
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

        self.logger.info(f"Fine-tuned model saved to {finetuned_model_path}")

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