#!/usr/bin/env python3
"""
Training script for deep learning models in the AI Protein Design Pipeline
Demonstrates model training, fine-tuning, and evaluation
"""

import os
import logging
import argparse
from pathlib import Path
import yaml
import torch
from Bio import SeqIO

# Import our modules
from sequence_generation import SequenceGenerator, ProteinVAE, ProteinDataset, AMINO_ACIDS
from data_preprocessing import DataPreprocessor

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('training.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def load_config():
    """Load configuration files"""
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    with open('target_spec.yaml', 'r') as f:
        target_spec = yaml.safe_load(f)
    return config, target_spec

def train_base_model(config, target_spec, sequences, epochs=10):
    """Train a base VAE model on protein sequences"""
    logger = logging.getLogger(__name__)
    logger.info("Training base ProteinVAE model...")

    # Create sequence generator instance
    generator = SequenceGenerator(config, target_spec)

    # Train the model
    results = generator.train_model(sequences, epochs=epochs)

    if results:
        logger.info(f"Base model trained successfully: {results['model_path']}")
        return generator
    else:
        logger.error("Base model training failed")
        return None

def fine_tune_model(generator, finetune_sequences, epochs=5):
    """Fine-tune the model on specific sequences"""
    logger = logging.getLogger(__name__)
    logger.info("Fine-tuning model...")

    results = generator.fine_tune_model(finetune_sequences, epochs=epochs)

    if results['success']:
        logger.info(f"Model fine-tuned successfully: {results['finetuned_model_path']}")
        return results
    else:
        logger.error("Fine-tuning failed")
        return None

def generate_sequences(generator, num_sequences=100):
    """Generate sequences using the trained model"""
    logger = logging.getLogger(__name__)
    logger.info(f"Generating {num_sequences} sequences...")

    results = generator.generate()

    if results['success']:
        logger.info(f"Generated {len(results['generated_sequences'])} sequences")
        logger.info(f"Statistics: {results['statistics']}")

        # Save sample sequences
        sample_file = Path("results/sequences") / "sample_generated.txt"
        sample_file.parent.mkdir(parents=True, exist_ok=True)

        with open(sample_file, 'w') as f:
            for i, seq in enumerate(results['generated_sequences'][:10]):
                f.write(f">GEN_{i+1:04d}\n{seq}\n")

        logger.info(f"Sample sequences saved to {sample_file}")
        return results
    else:
        logger.error("Sequence generation failed")
        return None

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train deep learning models for protein design')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--finetune_epochs', type=int, default=5, help='Number of fine-tuning epochs')
    parser.add_argument('--num_sequences', type=int, default=100, help='Number of sequences to generate')
    parser.add_argument('--skip_training', action='store_true', help='Skip training and use existing model')

    args = parser.parse_args()

    # Setup logging
    logger = setup_logging()

    # Load configuration
    logger.info("Loading configuration...")
    config, target_spec = load_config()

    # Setup data paths
    raw_data_path = Path(config['paths']['data']['raw'])
    processed_data_path = Path(config['paths']['data']['processed'])

    # Load training sequences
    logger.info("Loading training sequences...")
    training_sequences = []

    # Load from processed data if available
    processed_fasta = processed_data_path / "processed_sequences.fasta"
    if processed_fasta.exists():
        for record in SeqIO.parse(processed_fasta, "fasta"):
            seq = str(record.seq).upper()
            if len(seq) >= 50 and all(aa in AMINO_ACIDS for aa in seq):
                training_sequences.append(seq)

    # Load from raw data if no processed data
    if not training_sequences:
        raw_files = list(raw_data_path.glob("*.fasta"))
        for fasta_file in raw_files:
            for record in SeqIO.parse(fasta_file, "fasta"):
                seq = str(record.seq).upper()
                if len(seq) >= 50 and all(aa in AMINO_ACIDS for aa in seq):
                    training_sequences.append(seq)

    if not training_sequences:
        logger.error("No training sequences found!")
        return

    logger.info(f"Loaded {len(training_sequences)} sequences for training")

    # Initialize sequence generator
    generator = SequenceGenerator(config, target_spec)

    # Train or load model
    if not args.skip_training:
        logger.info("Training base model...")
        generator = train_base_model(config, target_spec, training_sequences, epochs=args.epochs)

        if generator is None:
            logger.error("Training failed")
            return

        # Fine-tune on a subset of sequences (e.g., binding motifs)
        if len(training_sequences) > 20:
            finetune_subset = training_sequences[:20]  # Use first 20 for fine-tuning
            fine_tune_model(generator, finetune_subset, epochs=args.finetune_epochs)
    else:
        # Try to load existing model
        logger.info("Loading existing model...")
        if not generator.load_trained_model():
            logger.error("No trained model found")
            return

    # Generate sequences
    logger.info("Generating sequences...")
    results = generate_sequences(generator, num_sequences=args.num_sequences)

    if results:
        logger.info("Training and generation completed successfully!")
        logger.info(f"Output files: {results['output_files']}")
    else:
        logger.error("Training pipeline failed")

if __name__ == "__main__":
    main()