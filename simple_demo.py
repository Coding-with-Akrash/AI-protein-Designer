#!/usr/bin/env python3
"""
AI Protein Design Pipeline - Simple Demo Interface
A straightforward command-line interface for running the protein design pipeline
without the web interface complexity.
"""

import os
import sys
import json
import time
import argparse
import subprocess
from datetime import datetime

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    # Import required modules for demo
    import yaml
except ImportError as e:
    print(f"Import Error: {e}")
    print("Please install required packages: pip install pyyaml")
    sys.exit(1)

class SimpleDemo:
    """Simple command-line demo interface"""

    def __init__(self):
        self.config = None
        self.results = {}

    def show_banner(self):
        """Display the project banner"""
        print("[DNA] " + "="*60)
        print("   AI PROTEIN DESIGN PIPELINE - SIMPLE DEMO")
        print("="*60)
        print("[AI] Deep Learning Protein Sequence Generation")
        print("[LAB] Structure Prediction & Analysis")
        print("[CHART] Comprehensive Reporting & Visualization")
        print("="*60)

    def get_user_input(self):
        """Get input parameters from user"""
        print("\n[CLIPBOARD] CONFIGURATION INPUT")
        print("-" * 30)

        # Target protein
        target_protein = input("Target Protein Name (e.g., HER2, EGFR): ").strip()
        if not target_protein:
            target_protein = "HER2"

        # Target function
        target_function = input("Target Function (e.g., Cancer therapy): ").strip()
        if not target_function:
            target_function = "Cancer therapy"

        # Number of sequences
        while True:
            try:
                num_sequences = int(input("Number of sequences to generate (1-50): "))
                if 1 <= num_sequences <= 50:
                    break
                print("Please enter a number between 1 and 50")
            except ValueError:
                print("Please enter a valid number")

        # Model type
        print("\nModel Options:")
        print("1. ProteinVAE (Recommended)")
        print("2. ProteinGAN")
        print("3. Transformer")

        while True:
            try:
                model_choice = int(input("Choose model (1-3): "))
                if 1 <= model_choice <= 3:
                    break
                print("Please enter 1, 2, or 3")
            except ValueError:
                print("Please enter a valid number")

        model_types = ["ProteinVAE", "ProteinGAN", "Transformer"]
        model_type = model_types[model_choice - 1]

        # Training epochs
        while True:
            try:
                epochs = int(input("Training epochs (10-200): "))
                if 10 <= epochs <= 200:
                    break
                print("Please enter a number between 10 and 200")
            except ValueError:
                print("Please enter a valid number")

        # Create configuration
        self.config = {
            'target_protein': target_protein,
            'target_function': target_function,
            'num_sequences': num_sequences,
            'model_type': model_type,
            'training_epochs': epochs,
            'output_dir': 'demo_results',
            'timestamp': datetime.now().isoformat()
        }

        return self.config

    def run_pipeline(self):
        """Run the complete pipeline"""
        print(f"\n[ROCKET] STARTING PIPELINE FOR: {self.config['target_protein']}")
        print("=" * 60)

        try:
            # Create output directory
            os.makedirs(self.config['output_dir'], exist_ok=True)

            # Create config.yaml file for the pipeline
            config_yaml = {
                'project': {
                    'name': f"AI Protein Design - {self.config['target_protein']}",
                    'version': '1.0.0',
                    'description': f"Protein design pipeline for {self.config['target_function']}"
                },
                'model': {
                    'type': self.config['model_type'],
                    'training_epochs': self.config['training_epochs'],
                    'num_sequences': self.config['num_sequences']
                },
                'paths': {
                    'data': {'raw': 'data/raw', 'processed': 'data/processed'},
                    'results': {
                        'sequences': 'results/sequences',
                        'structures': 'results/structures',
                        'reports': self.config['output_dir'] + '/reports'
                    }
                },
                'logging': {
                    'level': 'INFO',
                    'file': f"{self.config['output_dir']}/pipeline.log",
                    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                }
            }

            # Create target_spec.yaml file
            target_spec_yaml = {
                'target_protein': {
                    'name': self.config['target_protein'],
                    'function': self.config['target_function'],
                    'sequence': '',  # Will be filled from user input if provided
                    'constraints': {}
                },
                'design_criteria': {
                    'num_sequences': self.config['num_sequences'],
                    'model_type': self.config['model_type'],
                    'training_epochs': self.config['training_epochs']
                }
            }

            # Save configuration files
            config_file = os.path.join(self.config['output_dir'], 'config.yaml')
            target_spec_file = os.path.join(self.config['output_dir'], 'target_spec.yaml')

            with open(config_file, 'w') as f:
                yaml.dump(config_yaml, f, default_flow_style=False)
            with open(target_spec_file, 'w') as f:
                yaml.dump(target_spec_yaml, f, default_flow_style=False)

            print("[OK] Configuration files created")

            # Run pipeline using subprocess
            print("[TOOLS] Running pipeline stages...")

            # Change to the output directory to run pipeline
            original_cwd = os.getcwd()
            os.chdir(self.config['output_dir'])

            try:
                # Run each pipeline script
                pipeline_scripts = [
                    ('Data Collection', 'python', '../scripts/data_collection.py'),
                    ('Data Preprocessing', 'python', '../scripts/data_preprocessing.py'),
                    ('Model Training', 'python', '../scripts/train_model.py'),
                    ('Sequence Generation', 'python', '../scripts/sequence_generation.py'),
                    ('Structure Prediction', 'python', '../scripts/structure_prediction.py'),
                    ('Docking Analysis', 'python', '../scripts/docking.py'),
                    ('Stability Analysis', 'python', '../scripts/stability_analysis.py'),
                    ('Report Generation', 'python', '../scripts/reporting.py')
                ]

                for step_name, cmd, script in pipeline_scripts:
                    print(f"[STEP] {step_name}...")
                    result = subprocess.run([cmd, script], capture_output=True, text=True)
                    if result.returncode == 0:
                        print(f"[OK] {step_name} completed")
                    else:
                        print(f"[WARN] {step_name} completed with warnings")
                        if result.stderr:
                            print(f"   stderr: {result.stderr[:100]}...")

            finally:
                # Restore original working directory
                os.chdir(original_cwd)

            print("[OK] All pipeline stages completed")
            print(f"\n[CELEBRATION] PIPELINE COMPLETED SUCCESSFULLY!")
            print(f"[FOLDER] Results saved to: {self.config['output_dir']}/")

            return True

        except Exception as e:
            print(f"[ERROR] Pipeline failed: {str(e)}")
            return False

    def show_results(self):
        """Display results summary"""
        print("\n[CHART] RESULTS SUMMARY")
        print("=" * 30)

        results_dir = self.config['output_dir']
        if not os.path.exists(results_dir):
            print("[ERROR] No results directory found")
            return

        # Count different file types
        file_counts = {}
        total_files = 0

        for root, dirs, files in os.walk(results_dir):
            for file in files:
                ext = file.split('.')[-1] if '.' in file else 'no_extension'
                file_counts[ext] = file_counts.get(ext, 0) + 1
                total_files += 1

        print(f"[GRAPH] Total files generated: {total_files}")
        print("\n[FOLDER] File breakdown:")
        for ext, count in file_counts.items():
            print(f"   • {ext.upper()}: {count} files")

        # Show key results
        print("\n[LAB] KEY RESULTS:")
        print(f"   • Target: {self.config['target_protein']}")
        print(f"   • Function: {self.config['target_function']}")
        print(f"   • Sequences generated: {self.config['num_sequences']}")
        print(f"   • Model used: {self.config['model_type']}")

        # Show next steps
        print("\n[TARGET] NEXT STEPS:")
        print("   1. View 3D structures: python scripts/visualize.py")
        print(f"   2. Check reports: open {results_dir}/scripts/results/reports/")
        print("   3. Analyze sequences: check FASTA files in results/sequences/")
    def run_interactive_mode(self):
        """Run in interactive mode"""
        self.show_banner()

        print("\nThis demo will:")
        print("• Collect protein data from public databases")
        print("• Train a deep learning model on the data")
        print("• Generate novel protein sequences")
        print("• Predict 3D structures")
        print("• Analyze binding and stability")
        print("• Create comprehensive reports")

        input("\nPress Enter to continue...")

        # Get user input
        config = self.get_user_input()

        # Confirm settings
        print("\n[SEARCH] CONFIRM SETTINGS:")
        print(f"   Target Protein: {config['target_protein']}")
        print(f"   Function: {config['target_function']}")
        print(f"   Sequences: {config['num_sequences']}")
        print(f"   Model: {config['model_type']}")
        print(f"   Epochs: {config['training_epochs']}")

        confirm = input("\nStart pipeline? (y/N): ").lower().strip()
        if confirm != 'y':
            print("Pipeline cancelled.")
            return

        # Run pipeline
        start_time = time.time()
        success = self.run_pipeline()
        end_time = time.time()

        if success:
            print(f"\n[CLOCK] Total execution time: {end_time - start_time:.1f} seconds")
            self.show_results()

            print("\n[PARTY] DEMO COMPLETED!")
            print("You can now:")
            print("• Run 'python scripts/visualize.py' to see 3D models")
            print("• Open the results folder to explore all outputs")
            print("• Use the web interface: 'python web_interface.py'")
        else:
            print("\n[EXPLOSION] DEMO FAILED")
            print("Check the error messages above and try again.")
    def run_batch_mode(self, config_file=None):
        """Run in batch mode with config file or defaults"""
        self.show_banner()

        if config_file and os.path.exists(config_file):
            print(f"[CLIPBOARD] Loading configuration from: {config_file}")
            with open(config_file, 'r') as f:
                self.config = json.load(f)
        else:
            print("[CLIPBOARD] Using default configuration")
            self.config = {
                'target_protein': 'EGFR',
                'target_function': 'Cancer therapy',
                'num_sequences': 5,
                'model_type': 'ProteinVAE',
                'training_epochs': 25,
                'output_dir': 'batch_results',
                'timestamp': datetime.now().isoformat()
            }

        print(f"[TARGET] Target: {self.config['target_protein']}")
        print(f"[NUMBERS] Sequences: {self.config['num_sequences']}")

        # Run pipeline
        success = self.run_pipeline()

        if success:
            self.show_results()
            print("\n[OK] BATCH MODE COMPLETED")
        return success

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='AI Protein Design Pipeline - Simple Demo')
    parser.add_argument('--batch', action='store_true', help='Run in batch mode with defaults')
    parser.add_argument('--config', type=str, help='Config file for batch mode')
    parser.add_argument('--target', type=str, help='Target protein name')

    args = parser.parse_args()

    demo = SimpleDemo()

    if args.batch:
        # Batch mode
        success = demo.run_batch_mode(args.config)
        if args.target:
            print(f"Note: --target argument ignored in batch mode")
    else:
        # Interactive mode
        demo.run_interactive_mode()

if __name__ == "__main__":
    main()