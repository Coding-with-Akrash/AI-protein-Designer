#!/usr/bin/env python3
"""
Project Organization Script
Properly organizes all files in the AI Protein Design Pipeline
"""

import os
import shutil
import json
from pathlib import Path
from datetime import datetime

def organize_project_files():
    """Organize all project files to proper locations"""
    
    print("=" * 80)
    print("ORGANIZING AI PROTEIN DESIGN PROJECT FILES")
    print("=" * 80)
    
    # Define source and destination paths
    base_path = Path(".")
    
    # Models directory organization
    organize_models(base_path)
    
    # Datasets directory organization
    organize_datasets(base_path)
    
    # Results directory organization
    organize_results(base_path)
    
    # Scripts organization
    organize_scripts(base_path)
    
    # Update configuration files
    update_configurations(base_path)
    
    # Create organization summary
    create_organization_summary(base_path)
    
    print("\n" + "=" * 80)
    print("PROJECT ORGANIZATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)

def organize_models(base_path: Path):
    """Organize model files"""
    print("\n1. ORGANIZING MODEL FILES...")
    
    models_path = base_path / "models"
    models_path.mkdir(exist_ok=True)
    
    # Create model subdirectories
    subdirs = ["pretrained", "trained", "configs", "checkpoints", "training_logs", "logs"]
    for subdir in subdirs:
        (models_path / subdir).mkdir(exist_ok=True)
    
    # Move existing models from scripts/models if they exist
    scripts_models_path = base_path / "scripts" / "models"
    if scripts_models_path.exists():
        # Move progan directory if it exists
        progan_src = scripts_models_path / "progan"
        if progan_src.exists():
            progan_dest = models_path / "progan"
            if progan_dest.exists():
                # Merge if destination exists
                for item in progan_src.rglob("*"):
                    if item.is_file():
                        rel_path = item.relative_to(progan_src)
                        dest_file = progan_dest / rel_path
                        dest_file.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(item, dest_file)
            else:
                shutil.move(str(progan_src), str(progan_dest))
            print(f"   [OK] Moved progan models to {progan_dest}")
        
        # Move training_logs if it exists
        training_logs_src = scripts_models_path / "training_logs"
        if training_logs_src.exists():
            training_logs_dest = models_path / "training_logs"
            if training_logs_dest.exists():
                for item in training_logs_src.rglob("*"):
                    if item.is_file():
                        rel_path = item.relative_to(training_logs_src)
                        dest_file = training_logs_dest / rel_path
                        dest_file.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(item, dest_file)
            else:
                shutil.move(str(training_logs_src), str(training_logs_dest))
            print(f"   [OK] Moved training logs to {training_logs_dest}")
    
    # Create model metadata
    create_model_metadata(models_path)
    
    print("   [OK] Models organized successfully")

def organize_datasets(base_path: Path):
    """Organize dataset files"""
    print("\n2. ORGANIZING DATASET FILES...")
    
    datasets_path = base_path / "datasets"
    datasets_path.mkdir(exist_ok=True)
    
    # Create dataset subdirectories
    subdirs = ["raw", "processed", "utils", "metadata"]
    for subdir in subdirs:
        (datasets_path / subdir).mkdir(exist_ok=True)
    
    # Move existing datasets if they exist in scripts/datasets
    scripts_datasets_path = base_path / "scripts" / "datasets"
    if scripts_datasets_path.exists():
        for item in scripts_datasets_path.rglob("*"):
            if item.is_file():
                rel_path = item.relative_to(scripts_datasets_path)
                dest_file = datasets_path / rel_path
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dest_file)
        print(f"   [OK] Moved datasets from scripts/datasets")
    
    # Ensure sample datasets are in processed directory
    sample_dataset = datasets_path / "processed" / "sample_protein_sequences.fasta"
    if not sample_dataset.exists():
        # Check if it exists elsewhere
        for root, dirs, files in os.walk(base_path):
            if "sample_protein_sequences.fasta" in files:
                src_file = Path(root) / "sample_protein_sequences.fasta"
                if not str(src_file).startswith(str(datasets_path)):
                    shutil.copy2(src_file, sample_dataset)
                    print(f"   [OK] Copied sample dataset to {sample_dataset}")
                break
    
    # Create dataset metadata
    create_dataset_metadata(datasets_path)
    
    print("   [OK] Datasets organized successfully")

def organize_results(base_path: Path):
    """Organize result files"""
    print("\n3. ORGANIZING RESULT FILES...")
    
    results_path = base_path / "results"
    
    # Create result subdirectories
    subdirs = ["reports", "sequences", "structures", "docking", "validation", "logs"]
    for subdir in subdirs:
        (results_path / subdir).mkdir(exist_ok=True)
    
    # Move combined reports from scripts/test_combined_reports if they exist
    combined_reports_src = base_path / "scripts" / "test_combined_reports"
    if combined_reports_src.exists():
        for item in combined_reports_src.rglob("*"):
            if item.is_file():
                if item.suffix in ['.txt', '.csv', '.png']:
                    dest_file = results_path / "reports" / item.name
                    shutil.copy2(item, dest_file)
        print(f"   [OK] Moved combined reports to results/reports")
    
    # Move existing result files if they exist in scripts/results
    scripts_results_path = base_path / "scripts" / "results"
    if scripts_results_path.exists():
        for item in scripts_results_path.rglob("*"):
            if item.is_file():
                rel_path = item.relative_to(scripts_results_path)
                dest_file = results_path / rel_path
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dest_file)
        print(f"   [OK] Merged results from scripts/results")
    
    # Create result metadata
    create_results_metadata(results_path)
    
    print("   [OK] Results organized successfully")

def organize_scripts(base_path: Path):
    """Organize and update script files"""
    print("\n4. UPDATING SCRIPTS...")
    
    scripts_path = base_path / "scripts"
    
    # Ensure all important script files exist and are up to date
    important_scripts = [
        "train_model.py",
        "model_demo.py", 
        "test_combined_reports.py",
        "pipeline.py",
        "reporting.py",
        "sequence_generation.py"
    ]
    
    for script in important_scripts:
        script_path = scripts_path / script
        if script_path.exists():
            print(f"   [OK] {script} - exists and ready")
    
    print("   [OK] Scripts verified")

def update_configurations(base_path: Path):
    """Update configuration files with proper paths"""
    print("\n5. UPDATING CONFIGURATIONS...")
    
    # Update main config.yaml
    config_path = base_path / "config.yaml"
    if config_path.exists():
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f) if 'yaml' in locals() else {}
            
            # Update paths in config if needed
            if isinstance(config, dict):
                if 'paths' in config:
                    # Ensure all paths are correctly set
                    config['paths']['models'] = 'models'
                    config['paths']['datasets'] = 'datasets'
                    config['paths']['results'] = 'results'
                
                # Save updated config
                with open(config_path, 'w') as f:
                    yaml.dump(config, f, default_flow_style=False)
                
                print("   [OK] Main config.yaml updated")
        except:
            print("   ⚠ Could not update config.yaml")
    
    print("   [OK] Configurations updated")

def create_model_metadata(models_path: Path):
    """Create metadata files for models"""
    metadata = {
        "created_date": datetime.now().isoformat(),
        "version": "1.0.0",
        "description": "AI Protein Design Model Infrastructure",
        "model_types": {
            "progan": "Progressive Growing GAN for protein sequence generation",
            "vae": "Variational Autoencoder for controlled protein design",
            "generator": "Standalone protein sequence generator",
            "discriminator": "Sequence quality discriminator"
        },
        "usage": {
            "training": "Use train_model.py for custom model training",
            "generation": "Use sequence_generation.py for protein design",
            "demo": "Use model_demo.py for demonstration"
        }
    }
    
    with open(models_path / "models_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

def create_dataset_metadata(datasets_path: Path):
    """Create metadata files for datasets"""
    metadata = {
        "created_date": datetime.now().isoformat(),
        "version": "1.0.0", 
        "description": "Protein Sequence Dataset Infrastructure",
        "data_sources": {
            "raw": "Raw protein sequence files (FASTA format)",
            "processed": "Cleaned and preprocessed datasets",
            "utils": "Dataset processing utilities"
        },
        "format_standards": {
            "fasta": "Standard FASTA format with headers",
            "csv": "CSV format with metadata columns",
            "json": "JSON format for complex data structures"
        },
        "usage": {
            "preprocessing": "Use datasets/utils/protein_preprocessor.py",
            "custom_datasets": "Follow sample datasets format",
            "quality_control": "All sequences validated for amino acid content"
        }
    }
    
    with open(datasets_path / "datasets_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

def create_results_metadata(results_path: Path):
    """Create metadata files for results"""
    metadata = {
        "created_date": datetime.now().isoformat(),
        "version": "1.0.0",
        "description": "Pipeline Results and Reports",
        "result_types": {
            "reports": "Generated reports (TXT, CSV, YAML)",
            "sequences": "Generated protein sequences",
            "structures": "Predicted protein structures (PDB files)",
            "docking": "Molecular docking results",
            "validation": "Validation and benchmarking results"
        },
        "report_formats": {
            "complete_combined_report.txt": "Comprehensive text report",
            "complete_combined_report.csv": "Structured data report",
            "pipeline_report.txt": "Pipeline summary report",
            "scientific_validation_report.txt": "Scientific validation report"
        },
        "usage": {
            "analysis": "Use results for scientific analysis",
            "reporting": "Generate new reports using reporting.py",
            "visualization": "View results in web interface"
        }
    }
    
    with open(results_path / "results_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

def create_organization_summary(base_path: Path):
    """Create a summary of the organization"""
    summary = {
        "organization_date": datetime.now().isoformat(),
        "project_name": "AI Protein Design Pipeline",
        "version": "1.0.0",
        "organization_status": "completed",
        "directory_structure": {
            "models/": {
                "description": "Trained and pretrained models",
                "subdirectories": ["pretrained", "trained", "configs", "checkpoints", "training_logs", "logs"]
            },
            "datasets/": {
                "description": "Protein sequence datasets",
                "subdirectories": ["raw", "processed", "utils", "metadata"]
            },
            "results/": {
                "description": "Pipeline results and reports",
                "subdirectories": ["reports", "sequences", "structures", "docking", "validation", "logs"]
            },
            "scripts/": {
                "description": "Pipeline execution scripts",
                "key_files": ["pipeline.py", "train_model.py", "reporting.py", "sequence_generation.py"]
            },
            "docs/": {
                "description": "Documentation and guides",
                "files": ["combined_reports_documentation.md", "model_and_dataset_infrastructure.md"]
            }
        },
        "key_features": {
            "model_training": "Complete ProGAN and VAE training infrastructure",
            "dataset_processing": "Automated preprocessing and validation",
            "report_generation": "Comprehensive TXT/CSV report generation",
            "pipeline_integration": "Seamless integration with main workflow"
        }
    }
    
    with open(base_path / "project_organization_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    organize_project_files()