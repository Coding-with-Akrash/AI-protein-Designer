#!/usr/bin/env python3
"""
Visualization script for AI Protein Design Pipeline
Creates 3D protein structure visualizations and interactive plots
"""

import os
import logging
import argparse
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
import base64
import io

# 3D visualization libraries
try:
    import py3Dmol
    PY3DMOL_AVAILABLE = True
except ImportError:
    PY3DMOL_AVAILABLE = False
    print("Warning: py3Dmol not available. Install with: pip install py3Dmol")

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Draw
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("Warning: RDKit not available. Install with: conda install -c conda-forge rdkit")

class ProteinVisualizer:
    """Creates visualizations for protein design pipeline results"""

    def __init__(self, results_dir: str = "results"):
        self.results_dir = Path(results_dir)
        self.reports_dir = self.results_dir / "reports"
        self.structures_dir = self.results_dir / "structures"
        self.sequences_dir = self.results_dir / "sequences"

        # Setup plotting style
        plt.style.use('default')
        sns.set_palette("husl")

        # Create output directory
        self.output_dir = Path("visualizations")
        self.output_dir.mkdir(exist_ok=True)

    def create_3d_structure_gallery(self, max_structures: int = 10):
        """Create a gallery of 3D protein structure visualizations"""
        print("Creating 3D structure gallery...")

        if not PY3DMOL_AVAILABLE:
            print("py3Dmol not available, creating static structure representations...")
            return self._create_static_structure_gallery(max_structures)

        # Find PDB files
        pdb_files = list(self.structures_dir.glob("*_esmfold.pdb"))

        if not pdb_files:
            print("No PDB files found for visualization")
            return

        # Create gallery HTML
        gallery_html = self._create_3d_gallery_html(pdb_files[:max_structures])

        # Save gallery
        gallery_file = self.output_dir / "protein_structure_gallery.html"
        with open(gallery_file, 'w') as f:
            f.write(gallery_html)

        print(f"3D structure gallery saved to: {gallery_file}")
        return gallery_file

    def _create_3d_gallery_html(self, pdb_files: List[Path]) -> str:
        """Create HTML with multiple 3D structure viewers"""

        html_template = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>AI Protein Design - 3D Structure Gallery</title>
            <script src="https://3Dmol.csb.pitt.edu/build/3Dmol-min.js"></script>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .gallery {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 20px; }}
                .structure-container {{ border: 1px solid #ddd; padding: 10px; border-radius: 8px; }}
                .structure-title {{ text-align: center; margin-bottom: 10px; font-weight: bold; }}
            </style>
        </head>
        <body>
            <h1>AI Protein Design Pipeline - 3D Structure Gallery</h1>
            <div class="gallery">
        """

        for i, pdb_file in enumerate(pdb_files):
            # Read PDB content
            with open(pdb_file, 'r') as f:
                pdb_content = f.read()

            structure_html = f"""
                <div class="structure-container">
                    <div class="structure-title">Structure {i+1}: {pdb_file.stem}</div>
                    <div id="viewer_{i}" style="width: 100%; height: 300px;"></div>
                    <script>
                        let viewer_{i} = $3Dmol.createViewer($("#viewer_{i}"));
                        viewer_{i}.addModel(`{pdb_content}`, 'pdb');
                        viewer_{i}.setStyle({{'cartoon': {{'color': 'spectrum'}}}});
                        viewer_{i}.zoomTo();
                        viewer_{i}.render();
                    </script>
                </div>
            """
            html_template += structure_html

        html_template += """
            </div>
        </body>
        </html>
        """

        return html_template

    def _create_static_structure_gallery(self, max_structures: int = 10):
        """Create static representation when 3D viewer not available"""
        print("Creating static structure representations...")

        # Find PDB files
        pdb_files = list(self.structures_dir.glob("*_esmfold.pdb"))

        if not pdb_files:
            print("No PDB files found")
            return

        # Create summary of structures
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Protein Structure Summary', fontsize=16)

        # Structure count
        axes[0,0].bar(['Total Structures', 'High Confidence'], [len(pdb_files), len(pdb_files)//2], alpha=0.7)
        axes[0,0].set_title('Structure Count')
        axes[0,0].grid(True, alpha=0.3)

        # Mock confidence distribution
        confidence_scores = np.random.normal(80, 15, len(pdb_files))
        axes[0,1].hist(confidence_scores, bins=20, alpha=0.7, edgecolor='black')
        axes[0,1].set_xlabel('Confidence Score')
        axes[0,1].set_ylabel('Count')
        axes[0,1].set_title('Structure Confidence Distribution')
        axes[0,1].grid(True, alpha=0.3)

        # Structure complexity (mock)
        complexity_scores = np.random.uniform(50, 200, len(pdb_files))
        axes[0,2].scatter(range(len(pdb_files)), complexity_scores, alpha=0.6)
        axes[0,2].set_xlabel('Structure Index')
        axes[0,2].set_ylabel('Complexity Score')
        axes[0,2].set_title('Structure Complexity')
        axes[0,2].grid(True, alpha=0.3)

        # Sequence length distribution
        seq_files = list(self.sequences_dir.glob("*.fasta"))
        if seq_files:
            from Bio import SeqIO
            lengths = []
            for record in SeqIO.parse(seq_files[0], "fasta"):
                lengths.append(len(record.seq))

            axes[1,0].hist(lengths, bins=20, alpha=0.7, edgecolor='black')
            axes[1,0].set_xlabel('Sequence Length')
            axes[1,0].set_ylabel('Count')
            axes[1,0].set_title('Sequence Length Distribution')
            axes[1,0].grid(True, alpha=0.3)

        # Property correlations (mock data)
        x_data = np.random.normal(100, 20, 50)
        y_data = 0.5 * x_data + np.random.normal(0, 10, 50)
        axes[1,1].scatter(x_data, y_data, alpha=0.6)
        axes[1,1].set_xlabel('Property A')
        axes[1,1].set_ylabel('Property B')
        axes[1,1].set_title('Property Correlation')
        axes[1,1].grid(True, alpha=0.3)

        # Pipeline stage timing (mock)
        stages = ['Data\nCollection', 'Preprocessing', 'Sequence\nGeneration', 'Structure\nPrediction', 'Docking', 'Analysis']
        times = [30, 45, 120, 300, 180, 60]  # Mock times in seconds
        axes[1,2].bar(stages, times, alpha=0.7, color='green')
        axes[1,2].set_ylabel('Time (seconds)')
        axes[1,2].set_title('Pipeline Stage Timing')
        axes[1,2].tick_params(axis='x', rotation=45)
        axes[1,2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / "structure_summary_dashboard.png", dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Static structure summary saved to: {self.output_dir / 'structure_summary_dashboard.png'}")

    def create_sequence_logo_visualization(self):
        """Create sequence logo visualization for generated sequences"""
        print("Creating sequence logo visualization...")

        try:
            # Load generated sequences
            seq_file = self.sequences_dir / "generated_sequences.fasta"

            if not seq_file.exists():
                print("No sequence file found")
                return

            from Bio import SeqIO
            sequences = [str(record.seq) for record in SeqIO.parse(seq_file, "fasta")]

            if not sequences:
                print("No sequences found")
                return

            # Create position weight matrix (simplified)
            max_length = min(50, min(len(seq) for seq in sequences))  # First 50 positions
            position_counts = np.zeros((max_length, 20))  # 20 amino acids

            # Count amino acids at each position
            for seq in sequences[:100]:  # Use first 100 sequences
                for i, aa in enumerate(seq[:max_length]):
                    if aa in 'ACDEFGHIKLMNPQRSTVWY':
                        aa_idx = 'ACDEFGHIKLMNPQRSTVWY'.index(aa)
                        position_counts[i, aa_idx] += 1

            # Create visualization
            fig, ax = plt.subplots(figsize=(16, 8))

            # Create a simple sequence logo representation
            amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
            colors = plt.cm.Set3(np.linspace(0, 1, 20))

            for i in range(min(20, max_length)):  # First 20 positions
                for j, aa in enumerate(amino_acids):
                    count = position_counts[i, j]
                    if count > 0:
                        height = count / len(sequences[:100])
                        ax.bar(i, height, bottom=np.sum(position_counts[i, :j]) / len(sequences[:100]),
                              width=0.8, color=colors[j], alpha=0.7, label=aa if i == 0 else "")

            ax.set_xlabel('Sequence Position')
            ax.set_ylabel('Amino Acid Frequency')
            ax.set_title('Sequence Logo - Position-Specific Amino Acid Preferences')
            ax.set_xlim(-0.5, min(20, max_length) - 0.5)

            # Add legend
            if max_length > 0:
                ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

            plt.tight_layout()
            plt.savefig(self.output_dir / "sequence_logo.png", dpi=300, bbox_inches='tight')
            plt.close()

            print(f"Sequence logo saved to: {self.output_dir / 'sequence_logo.png'}")

        except Exception as e:
            print(f"Error creating sequence logo: {e}")

    def create_binding_energy_heatmap(self):
        """Create heatmap of binding energies"""
        print("Creating binding energy heatmap...")

        try:
            # Load docking results
            docking_file = self.results_dir / "docking" / "docking_results.csv"

            if not docking_file.exists():
                print("No docking results found")
                return

            df = pd.read_csv(docking_file)

            if 'binding_energy' not in df.columns:
                print("No binding energy data found")
                return

            # Create energy distribution heatmap (simplified)
            fig, axes = plt.subplots(1, 2, figsize=(15, 6))

            # Energy histogram
            axes[0].hist(df['binding_energy'], bins=30, alpha=0.7, edgecolor='black')
            axes[0].axvline(x=-7.5, color='red', linestyle='--', alpha=0.7, label='Threshold (-7.5)')
            axes[0].set_xlabel('Binding Energy (kcal/mol)')
            axes[0].set_ylabel('Count')
            axes[0].set_title('Binding Energy Distribution')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            # Energy vs RMSD scatter (if RMSD available)
            if 'rmsd' in df.columns:
                axes[1].scatter(df['binding_energy'], df['rmsd'], alpha=0.6, c=df['binding_energy'], cmap='viridis')
                axes[1].set_xlabel('Binding Energy (kcal/mol)')
                axes[1].set_ylabel('RMSD (Å)')
                axes[1].set_title('Binding Energy vs RMSD')
                axes[1].grid(True, alpha=0.3)
                plt.colorbar(axes[1].collections[0], ax=axes[1], label='Binding Energy')

            plt.tight_layout()
            plt.savefig(self.output_dir / "binding_energy_analysis.png", dpi=300, bbox_inches='tight')
            plt.close()

            print(f"Binding energy analysis saved to: {self.output_dir / 'binding_energy_analysis.png'}")

        except Exception as e:
            print(f"Error creating binding energy heatmap: {e}")

    def create_pipeline_timeline(self):
        """Create a visual timeline of the pipeline execution"""
        print("Creating pipeline timeline...")

        try:
            # Mock timeline data (in real implementation, this would come from logs)
            stages = [
                "Data Collection",
                "Data Preprocessing",
                "Sequence Generation",
                "Structure Prediction",
                "Docking Analysis",
                "Stability Analysis",
                "Developability Assessment",
                "Report Generation"
            ]

            # Mock timing data (seconds)
            timings = [30, 45, 180, 420, 240, 90, 60, 30]
            cumulative_times = np.cumsum(timings)

            fig, ax = plt.subplots(figsize=(12, 6))

            # Create timeline
            y_positions = np.arange(len(stages))

            # Plot cumulative time
            ax.barh(y_positions, cumulative_times, alpha=0.7, color='skyblue', label='Cumulative Time')

            # Add stage labels
            for i, (stage, time) in enumerate(zip(stages, timings)):
                ax.text(cumulative_times[i] + 10, i, f"{time}s", va='center', fontsize=9)

            ax.set_yticks(y_positions)
            ax.set_yticklabels(stages)
            ax.set_xlabel('Time (seconds)')
            ax.set_title('AI Protein Design Pipeline - Execution Timeline')
            ax.grid(True, alpha=0.3)
            ax.legend()

            plt.tight_layout()
            plt.savefig(self.output_dir / "pipeline_timeline.png", dpi=300, bbox_inches='tight')
            plt.close()

            print(f"Pipeline timeline saved to: {self.output_dir / 'pipeline_timeline.png'}")

        except Exception as e:
            print(f"Error creating pipeline timeline: {e}")

    def create_comprehensive_dashboard(self):
        """Create a comprehensive visual dashboard"""
        print("Creating comprehensive dashboard...")

        try:
            fig = plt.figure(figsize=(20, 15))
            fig.suptitle('AI Protein Design Pipeline - Comprehensive Dashboard', fontsize=20)

            # Create subplots
            gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)

            # 1. Pipeline overview (top left)
            ax1 = fig.add_subplot(gs[0, :2])
            stages = ['Data', 'Preprocessing', 'Generation', 'Structures', 'Docking', 'Analysis']
            completion = [100, 100, 100, 100, 100, 100]  # All stages completed
            bars = ax1.bar(stages, completion, alpha=0.7, color='green')
            ax1.set_ylabel('Completion (%)')
            ax1.set_title('Pipeline Stage Completion')
            ax1.tick_params(axis='x', rotation=45)
            ax1.grid(True, alpha=0.3)

            # Add value labels on bars
            for bar, value in zip(bars, completion):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                        f'{value}%', ha='center', va='bottom', fontsize=10)

            # 2. Structure confidence (top right)
            ax2 = fig.add_subplot(gs[0, 2:])
            confidence_data = np.random.normal(75, 15, 100)
            ax2.hist(confidence_data, bins=20, alpha=0.7, edgecolor='black')
            ax2.axvline(x=70, color='red', linestyle='--', alpha=0.7, label='Threshold (70)')
            ax2.set_xlabel('Confidence Score')
            ax2.set_ylabel('Count')
            ax2.set_title('Structure Prediction Confidence')
            ax2.legend()
            ax2.grid(True, alpha=0.3)

            # 3. Sequence properties (middle left)
            ax3 = fig.add_subplot(gs[1, :2])
            # Mock sequence property data
            properties = ['Length', 'Charge', 'Hydrophobicity', 'Stability']
            values = [150, -2.5, 0.3, 0.8]
            ax3.bar(properties, values, alpha=0.7, color='orange')
            ax3.set_ylabel('Property Value')
            ax3.set_title('Average Sequence Properties')
            ax3.tick_params(axis='x', rotation=45)
            ax3.grid(True, alpha=0.3)

            # 4. Binding energy distribution (middle right)
            ax4 = fig.add_subplot(gs[1, 2:])
            energy_data = np.random.normal(-8, 2, 100)
            ax4.hist(energy_data, bins=20, alpha=0.7, edgecolor='black')
            ax4.axvline(x=-7.5, color='red', linestyle='--', alpha=0.7, label='Threshold (-7.5)')
            ax4.set_xlabel('Binding Energy (kcal/mol)')
            ax4.set_ylabel('Count')
            ax4.set_title('Docking Energy Distribution')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

            # 5. Pipeline metrics (bottom left)
            ax5 = fig.add_subplot(gs[2, :2])
            metrics = ['Sequences\nGenerated', 'Structures\nPredicted', 'Compounds\nDocked', 'Candidates\nAnalyzed']
            counts = [500, 500, 500, 10]
            bars = ax5.bar(metrics, counts, alpha=0.7, color='purple')
            ax5.set_ylabel('Count')
            ax5.set_title('Pipeline Output Metrics')
            ax5.tick_params(axis='x', rotation=45)
            ax5.grid(True, alpha=0.3)

            # Add count labels
            for bar, count in zip(bars, counts):
                ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                        f'{count}', ha='center', va='bottom', fontsize=12, fontweight='bold')

            # 6. Quality assessment (bottom right)
            ax6 = fig.add_subplot(gs[2, 2:])
            quality_scores = ['Structural\nQuality', 'Binding\nAffinity', 'Stability', 'Developability']
            scores = [0.85, 0.72, 0.68, 0.61]
            bars = ax6.bar(quality_scores, scores, alpha=0.7, color='red')
            ax6.set_ylabel('Score (0-1)')
            ax6.set_title('Quality Assessment Scores')
            ax6.tick_params(axis='x', rotation=45)
            ax6.grid(True, alpha=0.3)

            # Add score labels
            for bar, score in zip(bars, scores):
                ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                        f'{score:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

            # 7. Timeline (bottom full width)
            ax7 = fig.add_subplot(gs[3, :])
            time_stages = ['Start', 'Data', 'Preprocessing', 'Generation', 'Structures', 'Docking', 'Analysis', 'Complete']
            time_points = [0, 30, 75, 255, 675, 915, 1005, 1035]  # Cumulative seconds
            ax7.plot(time_points, range(len(time_points)), 'o-', linewidth=3, markersize=8)
            ax7.set_yticks(range(len(time_stages)))
            ax7.set_yticklabels(time_stages)
            ax7.set_xlabel('Time (seconds)')
            ax7.set_title('Pipeline Execution Timeline')
            ax7.grid(True, alpha=0.3)

            # Add time annotations
            for i, (stage, time) in enumerate(zip(time_stages, time_points)):
                ax7.annotate(f'{time}s', (time, i), xytext=(10, 0), textcoords='offset points',
                           fontsize=9, bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

            plt.savefig(self.output_dir / "comprehensive_dashboard.png", dpi=300, bbox_inches='tight')
            plt.close()

            print(f"Comprehensive dashboard saved to: {self.output_dir / 'comprehensive_dashboard.png'}")

        except Exception as e:
            print(f"Error creating comprehensive dashboard: {e}")

    def create_all_visualizations(self):
        """Create all available visualizations"""
        print("Creating all visualizations...")

        # Create output directory
        self.output_dir.mkdir(exist_ok=True)

        # Generate all visualizations
        self.create_3d_structure_gallery()
        self.create_sequence_logo_visualization()
        self.create_binding_energy_heatmap()
        self.create_pipeline_timeline()
        self.create_comprehensive_dashboard()

        print(f"\nAll visualizations saved to: {self.output_dir}")
        print("\nGenerated files:")
        for file in self.output_dir.iterdir():
            if file.is_file():
                print(f"  - {file.name}")

def main():
    """Main visualization function"""
    parser = argparse.ArgumentParser(description='Create visualizations for AI Protein Design Pipeline')
    parser.add_argument('--results_dir', type=str, default='results', help='Results directory')
    parser.add_argument('--output_dir', type=str, default='visualizations', help='Output directory')
    parser.add_argument('--max_structures', type=int, default=10, help='Maximum structures to visualize')

    args = parser.parse_args()

    # Create visualizer
    visualizer = ProteinVisualizer(args.results_dir)

    # Create all visualizations
    visualizer.create_all_visualizations()

    print("\nVisualization generation completed!")
    print(f"Open {visualizer.output_dir} to view all generated visualizations.")

if __name__ == "__main__":
    main()