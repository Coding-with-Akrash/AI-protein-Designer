# Models Directory Structure

This directory contains trained models for the AI Protein Design Pipeline.

## Directory Structure

```
models/
├── README.md                    # This file
├── progan/                      # ProGAN sequence generation models
│   ├── pretrained/              # Pretrained weights
│   ├── trained/                 # Fully trained models
│   └── configs/                 # Model configurations
├── training_logs/               # Training history and logs
├── checkpoints/                 # Training checkpoints
└── utils/                       # Model utilities
    ├── model_loader.py          # Model loading utilities
    ├── model_saver.py           # Model saving utilities
    └── model_architectures.py   # Model architecture definitions
```

## Model Types

### 1. ProGAN (Protein GAN)
- **Purpose**: Generate novel protein sequences
- **Architecture**: Progressive Growing GAN for protein sequences
- **Input**: Random noise vectors
- **Output**: Protein sequences
- **Training Data**: Curated protein sequences from UniProt/PDB

### 2. Structure Predictor (ESMFold)
- **Purpose**: Predict 3D structure from sequences
- **Source**: Pre-trained Meta ESMFold model
- **Input**: Protein sequences
- **Output**: 3D structure coordinates

### 3. Discriminator Models
- **Purpose**: Judge sequence quality and validity
- **Types**: Binary/multi-class classifiers
- **Training**: On sequence datasets with quality labels

## Usage

### Loading Models
```python
from models.utils.model_loader import load_progan_model

# Load pretrained model
model = load_progan_model("pretrained", device="cuda")
```

### Training New Models
```python
from scripts.train_model import train_progan_model

# Train on new dataset
train_progan_model(dataset_path="datasets/train_sequences.fasta")
```

## Model Versions

- **v1.0.0**: Initial release with basic ProGAN
- **v1.1.0**: Enhanced discriminator with domain knowledge
- **v2.0.0**: Multi-target specific models (planned)

## Performance Metrics

- **Diversity Score**: Measures sequence variety
- **Quality Score**: Valid sequence generation rate
- **Training Time**: Convergence metrics
- **Memory Usage**: Model size and inference time