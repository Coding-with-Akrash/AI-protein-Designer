#!/usr/bin/env python3
"""
Reporting Module - Stage 8
Generates comprehensive reports and visualizations of pipeline results
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import yaml
import base64
import io
import csv
from collections import defaultdict

class ReportGenerator:
    """Generates comprehensive reports and visualizations"""

    def __init__(self, config: Dict, target_spec: Dict):
        self.config = config
        self.target_spec = target_spec
        self.logger = logging.getLogger(__name__)

        # Setup paths
        self.reports_output_path = Path(config['paths']['results']['reports'])
        self.reports_output_path.mkdir(parents=True, exist_ok=True)

        # Visualization settings
        self.viz_config = config['visualization']
        plt.style.use(self.viz_config['style'])

        # Report results
        self.report_files = []
        self.report_summary = {}

    def load_pipeline_results(self, results: Dict) -> Dict:
        """Load results from all pipeline stages"""
        organized_results = {}

        # Organize results by stage
        for stage, stage_results in results.items():
            if stage != 'reporting':  # Avoid circular reference
                organized_results[stage] = stage_results

        return organized_results

    def create_summary_statistics(self, results: Dict) -> Dict:
        """Create summary statistics for the entire pipeline"""
        summary = {
            'pipeline_info': {
                'project_name': self.config['project']['name'],
                'target_protein': self.target_spec['target_protein']['name'],
                'run_timestamp': datetime.now().isoformat(),
                'design_goal': self.target_spec['design_goals']['type']
            },
            'stage_results': {}
        }

        # Collect statistics from each stage
        for stage, stage_results in results.items():
            if isinstance(stage_results, dict) and 'statistics' in stage_results:
                summary['stage_results'][stage] = stage_results['statistics']

        return summary

    def create_visualizations(self, results: Dict):
        """Create visualizations for pipeline results"""
        self.logger.info("Creating visualizations...")

        # Set up the plotting style
        fig_size = tuple(self.viz_config['figsize'])

        # 1. Pipeline overview flowchart (text-based for now)
        self._create_pipeline_overview()

        # 2. Sequence property distributions
        if 'sequence_generation' in results:
            self._plot_sequence_properties(results['sequence_generation'])

        # 3. Structure confidence scores
        if 'structure_prediction' in results:
            self._plot_structure_confidence(results['structure_prediction'])

        # 4. Docking results
        if 'docking_analysis' in results:
            self._plot_docking_results(results['docking_analysis'])

        # 5. Stability results
        if 'stability_analysis' in results:
            self._plot_stability_results(results['stability_analysis'])

        # 6. Developability assessment
        if 'developability_assessment' in results:
            self._plot_developability_results(results['developability_assessment'])

        # 7. 3D Structure visualizations
        self._create_3d_structure_visualizations()

        # 8. Interactive dashboard
        self._create_interactive_dashboard(results)

        # 9. Scientific validation visualizations
        if 'scientific_validation' in results:
            self._create_validation_visualizations(results['scientific_validation'])

        self.logger.info("Visualizations created")

    def _create_pipeline_overview(self):
        """Create pipeline overview visualization"""
        fig, ax = plt.subplots(figsize=(12, 8))

        # Simple text-based pipeline diagram
        stages = [
            "Data Collection",
            "Preprocessing",
            "Sequence Generation",
            "Structure Prediction",
            "Docking Analysis",
            "Stability Analysis",
            "Developability Assessment",
            "Reporting"
        ]

        y_positions = np.linspace(0.8, 0.1, len(stages))

        for i, (stage, y) in enumerate(zip(stages, y_positions)):
            ax.text(0.5, y, f"{i+1}. {stage}",
                   ha='center', va='center',
                   bbox=dict(boxstyle="round,pad=0.3",
                           facecolor="lightblue", alpha=0.7),
                   fontsize=10)

            # Draw arrows between stages
            if i < len(stages) - 1:
                ax.arrow(0.5, y - 0.05, 0, -0.1, head_width=0.02,
                        head_length=0.02, fc='black', ec='black')

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        ax.set_title("AI Protein Design Pipeline Overview", fontsize=14, pad=20)

        plt.tight_layout()
        plt.savefig(self.reports_output_path / "pipeline_overview.png",
                    dpi=self.viz_config['dpi'], bbox_inches='tight')
        plt.close()

    def _plot_sequence_properties(self, seq_results: Dict):
        """Plot sequence property distributions"""
        try:
            # Load sequence properties if available
            seq_path = Path(self.config['paths']['results']['sequences'])
            props_file = seq_path / "sequence_properties.csv"

            if props_file.exists():
                df = pd.read_csv(props_file)

                fig, axes = plt.subplots(2, 3, figsize=(15, 10))

                # Length distribution
                axes[0,0].hist(df['length'], bins=20, alpha=0.7, edgecolor='black')
                axes[0,0].set_xlabel('Sequence Length')
                axes[0,0].set_ylabel('Count')
                axes[0,0].set_title('Sequence Length Distribution')
                axes[0,0].grid(True, alpha=0.3)

                # Charge distribution
                axes[0,1].hist(df['charge'], bins=20, alpha=0.7, edgecolor='black')
                axes[0,1].set_xlabel('Net Charge')
                axes[0,1].set_ylabel('Count')
                axes[0,1].set_title('Net Charge Distribution')
                axes[0,1].grid(True, alpha=0.3)

                # Hydrophobicity distribution
                axes[0,2].hist(df['hydrophobicity'], bins=20, alpha=0.7, edgecolor='black')
                axes[0,2].set_xlabel('Hydrophobicity')
                axes[0,2].set_ylabel('Count')
                axes[0,2].set_title('Hydrophobicity Distribution')
                axes[0,2].grid(True, alpha=0.3)

                # Scatter plot: length vs hydrophobicity
                axes[1,0].scatter(df['length'], df['hydrophobicity'], alpha=0.6)
                axes[1,0].set_xlabel('Sequence Length')
                axes[1,0].set_ylabel('Hydrophobicity')
                axes[1,0].grid(True, alpha=0.3)

                # Scatter plot: charge vs hydrophobicity
                axes[1,1].scatter(df['charge'], df['hydrophobicity'], alpha=0.6)
                axes[1,1].set_xlabel('Net Charge')
                axes[1,1].set_ylabel('Hydrophobicity')
                axes[1,1].grid(True, alpha=0.3)

                # Molecular weight distribution (if available)
                if 'molecular_weight' in df.columns:
                    axes[1,2].hist(df['molecular_weight'], bins=20, alpha=0.7, edgecolor='black')
                    axes[1,2].set_xlabel('Molecular Weight (Da)')
                    axes[1,2].set_ylabel('Count')
                    axes[1,2].set_title('Molecular Weight Distribution')
                    axes[1,2].grid(True, alpha=0.3)

                plt.tight_layout()
                plt.savefig(self.reports_output_path / "sequence_properties.png",
                           dpi=self.viz_config['dpi'], bbox_inches='tight')
                plt.close()

        except Exception as e:
            self.logger.error(f"Error creating sequence properties plot: {e}")

    def _plot_structure_confidence(self, struct_results: Dict):
        """Plot structure prediction confidence scores"""
        try:
            # Load confidence scores if available
            struct_path = Path(self.config['paths']['results']['structures'])
            conf_file = struct_path / "structure_confidence_scores.csv"

            if conf_file.exists():
                df = pd.read_csv(conf_file)

                fig, ax = plt.subplots(figsize=(10, 6))

                # pLDDT distribution
                ax.hist(df['pLDDT'], bins=20, alpha=0.7, edgecolor='black')
                ax.axvline(x=75, color='red', linestyle='--', alpha=0.7,
                          label='Confidence Threshold (75)')
                ax.set_xlabel('pLDDT Score')
                ax.set_ylabel('Count')
                ax.set_title('Structure Prediction Confidence (pLDDT)')
                ax.legend()
                ax.grid(True, alpha=0.3)

                plt.tight_layout()
                plt.savefig(self.reports_output_path / "structure_confidence.png",
                           dpi=self.viz_config['dpi'], bbox_inches='tight')
                plt.close()

        except Exception as e:
            self.logger.error(f"Error creating structure confidence plot: {e}")

    def _plot_docking_results(self, docking_results: Dict):
        """Plot docking analysis results"""
        try:
            # Load docking results if available
            docking_path = Path(self.config['paths']['results']['docking'])
            docking_file = docking_path / "docking_results.csv"

            if docking_file.exists():
                df = pd.read_csv(docking_file)

                fig, axes = plt.subplots(1, 2, figsize=(14, 6))

                # Binding energy distribution
                axes[0].hist(df['binding_energy'], bins=20, alpha=0.7, edgecolor='black')
                axes[0].axvline(x=-7.5, color='red', linestyle='--', alpha=0.7,
                               label='Threshold (-7.5 kcal/mol)')
                axes[0].set_xlabel('Binding Energy (kcal/mol)')
                axes[0].set_ylabel('Count')
                axes[0].set_title('Docking Binding Energy Distribution')
                axes[0].legend()
                axes[0].grid(True, alpha=0.3)

                # RMSD distribution
                axes[1].hist(df['rmsd'], bins=20, alpha=0.7, edgecolor='black')
                axes[1].set_xlabel('RMSD (Å)')
                axes[1].set_ylabel('Count')
                axes[1].set_title('Docking Pose RMSD Distribution')
                axes[1].grid(True, alpha=0.3)

                plt.tight_layout()
                plt.savefig(self.reports_output_path / "docking_results.png",
                           dpi=self.viz_config['dpi'], bbox_inches='tight')
                plt.close()

        except Exception as e:
            self.logger.error(f"Error creating docking results plot: {e}")

    def _plot_stability_results(self, stability_results: Dict):
        """Plot stability analysis results"""
        try:
            # Load stability results if available
            stability_path = Path(self.config['paths']['results']['md'])
            stability_file = stability_path / "stability_results.csv"

            if stability_file.exists():
                df = pd.read_csv(stability_file)

                fig, axes = plt.subplots(1, 2, figsize=(14, 6))

                # RMSD distribution (if available)
                if 'average_rmsd' in df.columns:
                    axes[0].hist(df['average_rmsd'], bins=20, alpha=0.7, edgecolor='black')
                    axes[0].axvline(x=2.0, color='red', linestyle='--', alpha=0.7,
                                   label='Stability Threshold (2.0 Å)')
                    axes[0].set_xlabel('Average RMSD (Å)')
                    axes[0].set_ylabel('Count')
                    axes[0].set_title('Protein Stability (RMSD)')
                    axes[0].legend()
                    axes[0].grid(True, alpha=0.3)

                # ddG distribution (if available)
                if 'ddg' in df.columns:
                    axes[1].hist(df['ddg'], bins=20, alpha=0.7, edgecolor='black')
                    axes[1].axvline(x=2.0, color='red', linestyle='--', alpha=0.7,
                                   label='Stability Threshold (2.0)')
                    axes[1].axvline(x=-2.0, color='red', linestyle='--', alpha=0.7)
                    axes[1].set_xlabel('ΔΔG (kcal/mol)')
                    axes[1].set_ylabel('Count')
                    axes[1].set_title('Stability (ΔΔG)')
                    axes[1].legend()
                    axes[1].grid(True, alpha=0.3)

                plt.tight_layout()
                plt.savefig(self.reports_output_path / "stability_results.png",
                           dpi=self.viz_config['dpi'], bbox_inches='tight')
                plt.close()

        except Exception as e:
            self.logger.error(f"Error creating stability results plot: {e}")

    def _plot_developability_results(self, dev_results: Dict):
        """Plot developability assessment results"""
        try:
            # Load developability results if available
            dev_file = self.reports_output_path / "developability_assessment.csv"

            if dev_file.exists():
                df = pd.read_csv(dev_file)

                fig, axes = plt.subplots(2, 2, figsize=(12, 10))

                # Solubility scores
                axes[0,0].hist(df['solubility_score'], bins=20, alpha=0.7, edgecolor='black')
                axes[0,0].set_xlabel('Solubility Score')
                axes[0,0].set_ylabel('Count')
                axes[0,0].set_title('Solubility Distribution')
                axes[0,0].grid(True, alpha=0.3)

                # Aggregation scores
                axes[0,1].hist(df['aggregation_score'], bins=20, alpha=0.7, edgecolor='black')
                axes[0,1].set_xlabel('Aggregation Score')
                axes[0,1].set_ylabel('Count')
                axes[0,1].set_title('Aggregation Risk Distribution')
                axes[0,1].grid(True, alpha=0.3)

                # Immunogenicity scores
                axes[1,0].hist(df['immunogenicity_score'], bins=20, alpha=0.7, edgecolor='black')
                axes[1,0].set_xlabel('Immunogenicity Score')
                axes[1,0].set_ylabel('Count')
                axes[1,0].set_title('Immunogenicity Risk Distribution')
                axes[1,0].grid(True, alpha=0.3)

                # Manufacturability scores
                axes[1,1].hist(df['manufacturability_score'], bins=20, alpha=0.7, edgecolor='black')
                axes[1,1].set_xlabel('Manufacturability Score')
                axes[1,1].set_ylabel('Count')
                axes[1,1].set_title('Manufacturability Distribution')
                axes[1,1].grid(True, alpha=0.3)

                plt.tight_layout()
                plt.savefig(self.reports_output_path / "developability_results.png",
                           dpi=self.viz_config['dpi'], bbox_inches='tight')
                plt.close()

        except Exception as e:
            self.logger.error(f"Error creating developability results plot: {e}")

    def _create_3d_structure_visualizations(self):
        """Create 3D protein structure visualizations"""
        try:
            structures_path = Path(self.config['paths']['results']['structures'])

            # Find PDB files
            pdb_files = list(structures_path.glob("*_esmfold.pdb"))

            if not pdb_files:
                self.logger.warning("No PDB files found for 3D visualization")
                return

            # Create 3D visualization for top structures
            top_structures = pdb_files[:5]  # Visualize top 5 structures

            for i, pdb_file in enumerate(top_structures):
                try:
                    self._create_single_3d_visualization(pdb_file, f"structure_3d_{i+1}.html")
                except Exception as e:
                    self.logger.error(f"Error creating 3D visualization for {pdb_file}: {e}")

        except Exception as e:
            self.logger.error(f"Error in 3D structure visualization: {e}")

    def _create_single_3d_visualization(self, pdb_file: Path, output_name: str):
        """Create 3D visualization for a single PDB file"""
        try:
            try:
                import py3Dmol
                py3Dmol_available = True
            except ImportError:
                py3Dmol_available = False
                self.logger.warning("py3Dmol not available, creating text-based 3D description")
                
                # Create text-based description instead
                output_file = self.reports_output_path / output_name.replace('.html', '_description.txt')
                with open(output_file, 'w') as f:
                    f.write(f"3D Structure Description for {pdb_file.name}\n")
                    f.write("=" * 50 + "\n\n")
                    f.write("Note: Install py3Dmol for interactive 3D visualization\n\n")
                    f.write(f"PDB File: {pdb_file}\n")
                    f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write("\nTo view this structure:\n")
                    f.write("1. Install py3Dmol: pip install py3Dmol\n")
                    f.write("2. Use protein structure visualization tools like PyMOL or ChimeraX\n")
                    f.write("3. Open the PDB file directly in molecular visualization software\n")
                self.logger.info(f"Created text-based 3D structure description: {output_file}")
                return

            # Read PDB content
            with open(pdb_file, 'r') as f:
                pdb_content = f.read()

            # Create 3D viewer
            viewer = py3Dmol.view(width=400, height=300)

            # Add PDB model
            viewer.addModel(pdb_content, 'pdb')

            # Set visualization style
            viewer.setStyle({'cartoon': {'color': 'spectrum'}})

            # Add some visual enhancements
            viewer.zoomTo()
            viewer.setBackgroundColor('white')

            # Save as HTML
            output_file = self.reports_output_path / output_name
            viewer.write_html(str(output_file))

            self.logger.info(f"Created 3D visualization: {output_file}")

        except Exception as e:
            self.logger.error(f"Error creating single 3D visualization: {e}")

    def _create_interactive_dashboard(self, results: Dict):
        """Create interactive dashboard with key metrics"""
        try:
            # Create a summary dashboard
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('AI Protein Design Pipeline - Interactive Dashboard', fontsize=16)

            # Dashboard metrics
            metrics = self._extract_dashboard_metrics(results)

            # 1. Pipeline stage completion
            stages = list(metrics['stage_completion'].keys())
            completion = list(metrics['stage_completion'].values())

            axes[0,0].bar(range(len(stages)), completion, alpha=0.7)
            axes[0,0].set_xticks(range(len(stages)))
            axes[0,0].set_xticklabels([s.replace('_', '\n') for s in stages], rotation=45)
            axes[0,0].set_ylabel('Completion Status')
            axes[0,0].set_title('Pipeline Stage Completion')
            axes[0,0].grid(True, alpha=0.3)

            # 2. Sequence quality metrics
            if 'sequence_metrics' in metrics:
                seq_metrics = metrics['sequence_metrics']
                axes[0,1].bar(seq_metrics.keys(), seq_metrics.values(), alpha=0.7, color='green')
                axes[0,1].set_ylabel('Score')
                axes[0,1].set_title('Sequence Quality Metrics')
                axes[0,1].tick_params(axis='x', rotation=45)
                axes[0,1].grid(True, alpha=0.3)

            # 3. Structure confidence distribution
            if 'structure_confidence' in metrics:
                axes[0,2].hist(metrics['structure_confidence'], bins=20, alpha=0.7, edgecolor='black')
                axes[0,2].set_xlabel('Confidence Score')
                axes[0,2].set_ylabel('Count')
                axes[0,2].set_title('Structure Confidence Distribution')
                axes[0,2].grid(True, alpha=0.3)

            # 4. Docking energy distribution
            if 'docking_energies' in metrics:
                axes[1,0].hist(metrics['docking_energies'], bins=20, alpha=0.7, edgecolor='black')
                axes[1,0].set_xlabel('Binding Energy (kcal/mol)')
                axes[1,0].set_ylabel('Count')
                axes[1,0].set_title('Docking Energy Distribution')
                axes[1,0].grid(True, alpha=0.3)

            # 5. Stability scores
            if 'stability_scores' in metrics:
                stability_data = list(metrics['stability_scores'].values())
                axes[1,1].bar(range(len(stability_data)), stability_data, alpha=0.7, color='orange')
                axes[1,1].set_ylabel('Stability Score')
                axes[1,1].set_title('Protein Stability Assessment')
                axes[1,1].grid(True, alpha=0.3)

            # 6. Developability radar chart (simplified as bar chart)
            if 'developability_scores' in metrics:
                dev_scores = metrics['developability_scores']
                axes[1,2].bar(dev_scores.keys(), dev_scores.values(), alpha=0.7, color='purple')
                axes[1,2].set_ylabel('Score')
                axes[1,2].set_title('Developability Assessment')
                axes[1,2].tick_params(axis='x', rotation=45)
                axes[1,2].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(self.reports_output_path / "interactive_dashboard.png",
                       dpi=self.viz_config['dpi'], bbox_inches='tight')
            plt.close()

            self.logger.info("Created interactive dashboard")

        except Exception as e:
            self.logger.error(f"Error creating interactive dashboard: {e}")

    def _create_validation_visualizations(self, validation_results: Dict):
        """Create visualizations for scientific validation results"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('Scientific Validation Results', fontsize=16)

            # Baseline comparison
            if 'baseline_comparison' in validation_results:
                baseline_data = validation_results['baseline_comparison']
                models = list(baseline_data.keys())
                pipeline_means = [baseline_data[m]['comparison'].get('charge', {}).get('pipeline_mean', 0) for m in models]
                baseline_means = [baseline_data[m]['comparison'].get('charge', {}).get('baseline_mean', 0) for m in models]

                x = np.arange(len(models))
                width = 0.35

                axes[0,0].bar(x - width/2, pipeline_means, width, label='Pipeline', alpha=0.7)
                axes[0,0].bar(x + width/2, baseline_means, width, label='Baseline', alpha=0.7)
                axes[0,0].set_xlabel('Models')
                axes[0,0].set_ylabel('Net Charge')
                axes[0,0].set_title('Baseline Comparison - Net Charge')
                axes[0,0].set_xticks(x)
                axes[0,0].set_xticklabels(models, rotation=45)
                axes[0,0].legend()
                axes[0,0].grid(True, alpha=0.3)

            # Performance metrics
            if 'performance_metrics' in validation_results:
                perf_data = validation_results['performance_metrics']
                metrics = list(perf_data.keys())
                values = [list(perf_data[m].values())[0] if perf_data[m] else 0 for m in metrics]

                axes[0,1].bar(metrics, values, alpha=0.7, color='green')
                axes[0,1].set_ylabel('Score')
                axes[0,1].set_title('Performance Metrics')
                axes[0,1].tick_params(axis='x', rotation=45)
                axes[0,1].grid(True, alpha=0.3)

            # Statistical validation
            if 'statistical_validation' in validation_results:
                stat_data = validation_results['statistical_validation']
                if 'sequence_diversity' in stat_data:
                    diversity = stat_data['sequence_diversity']
                    labels = ['Mean Identity', 'Diversity Score']
                    values = [diversity.get('mean_identity', 0), diversity.get('diversity_score', 0)]

                    axes[1,0].bar(labels, values, alpha=0.7, color='blue')
                    axes[1,0].set_ylabel('Score')
                    axes[1,0].set_title('Sequence Diversity Metrics')
                    axes[1,0].grid(True, alpha=0.3)

            # Literature comparison
            if 'literature_comparison' in validation_results:
                lit_data = validation_results['literature_comparison']
                if 'performance_comparison' in lit_data:
                    perf_comp = lit_data['performance_comparison']
                    methods = list(perf_comp['sequence_generation'].keys())
                    diversity_scores = [perf_comp['sequence_generation'][m]['diversity'] for m in methods]

                    axes[1,1].bar(methods, diversity_scores, alpha=0.7, color='purple')
                    axes[1,1].set_ylabel('Diversity Score')
                    axes[1,1].set_title('Literature Comparison - Diversity')
                    axes[1,1].tick_params(axis='x', rotation=45)
                    axes[1,1].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(self.reports_output_path / "scientific_validation.png",
                       dpi=self.viz_config['dpi'], bbox_inches='tight')
            plt.close()

            self.logger.info("Created scientific validation visualizations")

        except Exception as e:
            self.logger.error(f"Error creating validation visualizations: {e}")

    def _extract_dashboard_metrics(self, results: Dict) -> Dict:
        """Extract key metrics for dashboard"""
        metrics = {
            'stage_completion': {},
            'sequence_metrics': {},
            'structure_confidence': [],
            'docking_energies': [],
            'stability_scores': {},
            'developability_scores': {}
        }

        # Stage completion
        for stage in ['data_collection', 'data_preprocessing', 'sequence_generation',
                     'structure_prediction', 'docking_analysis', 'stability_analysis',
                     'developability_assessment', 'reporting']:
            metrics['stage_completion'][stage] = 1 if stage in results else 0

        # Sequence metrics
        if 'sequence_generation' in results:
            seq_stats = results['sequence_generation'].get('statistics', {})
            metrics['sequence_metrics'] = {
                'Total Generated': seq_stats.get('total_generated', 0),
                'After Filtering': seq_stats.get('after_filtering', 0),
                'Diversity Score': seq_stats.get('diversity_score', 0),
                'Avg Length': seq_stats.get('average_length', 0)
            }

        # Structure confidence
        struct_path = Path(self.config['paths']['results']['structures'])
        conf_file = struct_path / "structure_confidence_scores.csv"
        if conf_file.exists():
            try:
                df = pd.read_csv(conf_file)
                if 'pLDDT' in df.columns:
                    metrics['structure_confidence'] = df['pLDDT'].tolist()
            except:
                pass

        # Docking energies
        docking_path = Path(self.config['paths']['results']['docking'])
        docking_file = docking_path / "docking_results.csv"
        if docking_file.exists():
            try:
                df = pd.read_csv(docking_file)
                if 'binding_energy' in df.columns:
                    metrics['docking_energies'] = df['binding_energy'].tolist()
            except:
                pass

        # Stability scores
        stability_path = Path(self.config['paths']['results']['md'])
        stability_file = stability_path / "stability_results.csv"
        if stability_file.exists():
            try:
                df = pd.read_csv(stability_file)
                if 'average_rmsd' in df.columns:
                    metrics['stability_scores'] = {
                        'Avg RMSD': df['average_rmsd'].mean(),
                        'Stability Score': min(10, 10 / df['average_rmsd'].mean()) if df['average_rmsd'].mean() > 0 else 0
                    }
            except:
                pass

        return metrics

    def generate_text_report(self, results: Dict, summary: Dict) -> str:
        """Generate comprehensive text report"""
        report_lines = []

        # Header
        report_lines.append("=" * 80)
        report_lines.append("AI PROTEIN DESIGN PIPELINE - FINAL REPORT")
        report_lines.append("=" * 80)
        report_lines.append("")

        # Project information
        info = summary['pipeline_info']
        report_lines.append(f"Project: {info['project_name']}")
        report_lines.append(f"Target Protein: {info['target_protein']}")
        report_lines.append(f"Design Goal: {info['design_goal']}")
        report_lines.append(f"Report Generated: {info['run_timestamp']}")
        report_lines.append("")

        # Stage-by-stage results
        for stage, stage_results in results.items():
            if isinstance(stage_results, dict) and 'statistics' in stage_results:
                report_lines.append(f"{'='*60}")
                report_lines.append(f"STAGE: {stage.replace('_', ' ').title()}")
                report_lines.append(f"{'='*60}")

                stats = stage_results['statistics']
                for key, value in stats.items():
                    if isinstance(value, float):
                        report_lines.append(f"{key.replace('_', ' ').title()}: {value:.3f}")
                    else:
                        report_lines.append(f"{key.replace('_', ' ').title()}: {value}")
                report_lines.append("")

        # Final recommendations
        report_lines.append(f"{'='*60}")
        report_lines.append("FINAL RECOMMENDATIONS")
        report_lines.append(f"{'='*60}")

        # Generate recommendations based on results
        recommendations = self._generate_recommendations(results)
        for rec in recommendations:
            report_lines.append(f"* {rec}")
        report_lines.append("")

        # Footer
        report_lines.append("=" * 80)
        report_lines.append("End of Report")
        report_lines.append("=" * 80)

        return "\n".join(report_lines)

    def _generate_recommendations(self, results: Dict) -> List[str]:
        """Generate recommendations based on pipeline results"""
        recommendations = []

        # Analyze each stage and provide recommendations
        if 'sequence_generation' in results:
            seq_stats = results['sequence_generation']['statistics']
            recommendations.append(f"Generated {seq_stats.get('after_filtering', 0)} high-quality sequences for further analysis")

        if 'structure_prediction' in results:
            struct_stats = results['structure_prediction']['statistics']
            success_rate = struct_stats.get('high_confidence', 0) / struct_stats.get('total_predictions', 1)
            recommendations.append(f"Structure prediction success rate: {success_rate:.1%} - {'Good' if success_rate > 0.7 else 'Needs improvement'}")

        if 'docking_analysis' in results:
            docking_stats = results['docking_analysis']['statistics']
            success_rate = docking_stats.get('success_rate', 0)
            recommendations.append(f"Docking success rate: {success_rate:.1%} - {'Promising candidates identified' if success_rate > 0.3 else 'Consider different target or approach'}")

        if 'developability_assessment' in results:
            dev_stats = results['developability_assessment']['statistics']
            success_rate = dev_stats.get('success_rate', 0)
            recommendations.append(f"Developability success rate: {success_rate:.1%} - {'Good drug-like properties' if success_rate > 0.5 else 'May need optimization'}")

        return recommendations

    def generate(self, results: Dict):
        """Main report generation method - now generates complete combined reports"""
        self.logger.info("Generating comprehensive pipeline report with complete combined reports...")

        # Load and organize results
        organized_results = self.load_pipeline_results(results)

        # Generate complete combined reports (new comprehensive method)
        success = self.generate_complete_reports(organized_results)

        # Also generate traditional summary for backward compatibility
        summary = self.create_summary_statistics(organized_results)
        summary_file = self.reports_output_path / "pipeline_summary.yaml"
        with open(summary_file, 'w', encoding='utf-8') as f:
            yaml.dump(summary, f, default_flow_style=False)

        # Update report files list to include both old and new reports
        self.report_files.extend([
            str(summary_file),
            str(self.reports_output_path / "pipeline_overview.png")
        ])

        # Add traditional visualization files
        viz_files = [
            "sequence_properties.png", "structure_confidence.png",
            "docking_results.png", "stability_results.png", "developability_results.png"
        ]

        for viz_file in viz_files:
            viz_path = self.reports_output_path / viz_file
            if viz_path.exists():
                self.report_files.append(str(viz_path))

        self.logger.info(f"Complete report generation finished. Files saved to: {self.reports_output_path}")

        return {
            'success': success,
            'report_files': self.report_files,
            'summary': self.report_summary,
            'combined_reports': True,
            'text_report': str(self.reports_output_path / "complete_combined_report.txt"),
            'csv_report': str(self.reports_output_path / "complete_combined_report.csv")
        }

    def get_results(self) -> Dict:
        """Get report generation results"""
        return {
            'report_files': self.report_files,
            'summary': self.report_summary,
            'output_path': str(self.reports_output_path)
        }

    def create_combined_reports(self, results: Dict):
        """Create comprehensive combined reports in TXT and CSV formats"""
        self.logger.info("Creating comprehensive combined reports...")

        # Generate combined text report
        text_report_content = self._generate_combined_text_report(results)
        text_file_path = self.reports_output_path / "complete_combined_report.txt"
        
        with open(text_file_path, 'w', encoding='utf-8') as f:
            f.write(text_report_content)

        # Generate combined CSV report
        csv_file_path = self.reports_output_path / "complete_combined_report.csv"
        self._generate_combined_csv_report(results, csv_file_path)

        # Add files to report list
        self.report_files.extend([str(text_file_path), str(csv_file_path)])

        self.logger.info(f"Combined reports generated: {text_file_path}, {csv_file_path}")

    def _generate_combined_text_report(self, results: Dict) -> str:
        """Generate comprehensive combined text report"""
        report_lines = []
        
        # Header
        report_lines.extend([
            "=" * 100,
            "AI PROTEIN DESIGN PIPELINE - COMPLETE COMBINED REPORT",
            "=" * 100,
            f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Project: {self.config['project']['name']} v{self.config['project']['version']}",
            f"Target: {self.target_spec['target_protein']['name']}",
            f"Design Goal: {self.target_spec['design_goals']['type']}",
            ""
        ])

        # Executive Summary
        report_lines.extend([
            "EXECUTIVE SUMMARY",
            "-" * 50,
            self._create_executive_summary(results),
            ""
        ])

        # Pipeline Overview
        report_lines.extend([
            "PIPELINE OVERVIEW",
            "-" * 50,
            self._create_pipeline_overview_text(results),
            ""
        ])

        # Detailed Results by Stage
        report_lines.extend([
            "DETAILED PIPELINE RESULTS",
            "-" * 50
        ])
        
        for stage_name, stage_results in results.items():
            if isinstance(stage_results, dict):
                report_lines.append(f"\n{stage_name.replace('_', ' ').upper()}")
                report_lines.append("=" * 40)
                self._add_stage_details_to_report(report_lines, stage_name, stage_results)
                report_lines.append("")

        # Protein Sequences Section
        if 'sequence_generation' in results:
            report_lines.extend([
                "GENERATED PROTEIN SEQUENCES",
                "-" * 50,
                self._format_protein_sequences(results['sequence_generation']),
                ""
            ])

        # Structure Analysis Section
        if 'structure_prediction' in results:
            report_lines.extend([
                "STRUCTURE PREDICTION RESULTS",
                "-" * 50,
                self._format_structure_analysis(results['structure_prediction']),
                ""
            ])

        # Docking Analysis Section
        if 'docking_analysis' in results:
            report_lines.extend([
                "DOCKING ANALYSIS RESULTS",
                "-" * 50,
                self._format_docking_analysis(results['docking_analysis']),
                ""
            ])

        # HER2 Comparison Analysis
        if 'her2_comparison_analysis' in results:
            report_lines.extend([
                "HER2 COMPARISON ANALYSIS",
                "-" * 50,
                self._format_her2_comparison(results['her2_comparison_analysis']),
                ""
            ])

        # Scientific Validation
        if 'scientific_validation' in results:
            report_lines.extend([
                "SCIENTIFIC VALIDATION RESULTS",
                "-" * 50,
                self._format_scientific_validation(results['scientific_validation']),
                ""
            ])

        # Final Recommendations
        report_lines.extend([
            "RECOMMENDATIONS AND CONCLUSIONS",
            "-" * 50,
            self._create_final_recommendations(results),
            ""
        ])

        # Footer
        report_lines.extend([
            "=" * 100,
            "END OF REPORT",
            "Generated by AI Protein Design Pipeline",
            "=" * 100
        ])

        return "\n".join(report_lines)

    def _generate_combined_csv_report(self, results: Dict, output_path: Path):
        """Generate comprehensive combined CSV report"""
        with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            
            # Write header
            writer.writerow([
                'Category', 'Stage', 'Metric', 'Value', 'Unit', 'Description',
                'Timestamp', 'Status', 'Notes'
            ])
            
            # Add pipeline metadata
            writer.writerow([
                'Metadata', 'Pipeline', 'Project Name', self.config['project']['name'],
                'N/A', 'Project name', datetime.now().isoformat(), 'Completed', ''
            ])
            writer.writerow([
                'Metadata', 'Pipeline', 'Version', self.config['project']['version'],
                'N/A', 'Pipeline version', datetime.now().isoformat(), 'Completed', ''
            ])
            writer.writerow([
                'Metadata', 'Pipeline', 'Target Protein', self.target_spec['target_protein']['name'],
                'N/A', 'Target protein name', datetime.now().isoformat(), 'Completed', ''
            ])
            writer.writerow([
                'Metadata', 'Pipeline', 'Design Goal', self.target_spec['design_goals']['type'],
                'N/A', 'Design objective', datetime.now().isoformat(), 'Completed', ''
            ])

            # Process each pipeline stage
            for stage_name, stage_results in results.items():
                if isinstance(stage_results, dict):
                    self._add_stage_to_csv(writer, stage_name, stage_results)

            # Add detailed sequence data if available
            if 'sequence_generation' in results:
                self._add_sequence_data_to_csv(writer, results['sequence_generation'])

            # Add structure data if available
            if 'structure_prediction' in results:
                self._add_structure_data_to_csv(writer, results['structure_prediction'])

            # Add docking data if available
            if 'docking_analysis' in results:
                self._add_docking_data_to_csv(writer, results['docking_analysis'])

    def _create_executive_summary(self, results: Dict) -> str:
        """Create executive summary of pipeline results"""
        summary_lines = []
        
        # Count completed stages
        completed_stages = len([stage for stage in results.keys() if isinstance(results[stage], dict)])
        total_stages = 9  # Total expected stages
        
        summary_lines.append(f"Pipeline Progress: {completed_stages}/{total_stages} stages completed")
        
        # Sequence generation summary
        if 'sequence_generation' in results:
            seq_stats = results['sequence_generation'].get('statistics', {})
            total_generated = seq_stats.get('total_generated', 0)
            after_filtering = seq_stats.get('after_filtering', 0)
            summary_lines.append(f"Protein Sequences: {total_generated} generated, {after_filtering} passed quality filters")
        
        # Structure prediction summary
        if 'structure_prediction' in results:
            struct_stats = results['structure_prediction'].get('statistics', {})
            total_predictions = struct_stats.get('total_predictions', 0)
            high_confidence = struct_stats.get('high_confidence', 0)
            summary_lines.append(f"Structure Predictions: {total_predictions} structures, {high_confidence} high-confidence")
        
        # Docking analysis summary
        if 'docking_analysis' in results:
            docking_stats = results['docking_analysis'].get('statistics', {})
            total_docked = docking_stats.get('total_docked', 0)
            success_rate = docking_stats.get('success_rate', 0)
            summary_lines.append(f"Docking Analysis: {total_docked} dockings performed, {success_rate:.1%} success rate")
        
        # HER2 comparison summary
        if 'her2_comparison_analysis' in results:
            her2_results = results['her2_comparison_analysis'].get('her2_results', {})
            pass_rate = her2_results.get('pass_rate', 0)
            summary_lines.append(f"HER2 Comparison: {pass_rate:.1%} sequences passed HER2 similarity criteria")
        
        # Scientific validation summary
        if 'scientific_validation' in results:
            val_results = results['scientific_validation'].get('performance_metrics', {})
            if val_results:
                summary_lines.append("Scientific validation completed with benchmarking against baseline methods")
        
        return "\n".join(summary_lines)

    def _create_pipeline_overview_text(self, results: Dict) -> str:
        """Create text-based pipeline overview"""
        overview_lines = []
        
        pipeline_stages = [
            ("Data Collection", "data_collection"),
            ("Data Preprocessing", "data_preprocessing"),
            ("Sequence Generation", "sequence_generation"),
            ("Structure Prediction", "structure_prediction"),
            ("Docking Analysis", "docking_analysis"),
            ("Stability Analysis", "stability_analysis"),
            ("Developability Assessment", "developability_assessment"),
            ("HER2 Comparison", "her2_comparison_analysis"),
            ("Scientific Validation", "scientific_validation"),
            ("Reporting", "reporting")
        ]
        
        for stage_name, stage_key in pipeline_stages:
            status = "COMPLETED" if stage_key in results else "NOT_RUN"
            symbol = "[OK]" if stage_key in results else "[PENDING]"
            overview_lines.append(f"{symbol} {stage_name}: {status}")
        
        return "\n".join(overview_lines)

    def _add_stage_details_to_report(self, report_lines: List[str], stage_name: str, stage_results: Dict):
        """Add detailed stage information to text report"""
        if 'statistics' in stage_results:
            report_lines.append("Statistics:")
            for key, value in stage_results['statistics'].items():
                if isinstance(value, float):
                    report_lines.append(f"  {key.replace('_', ' ').title()}: {value:.4f}")
                else:
                    report_lines.append(f"  {key.replace('_', ' ').title()}: {value}")
        
        if 'results' in stage_results:
            report_lines.append("Detailed Results:")
            if isinstance(stage_results['results'], list):
                for i, result in enumerate(stage_results['results'][:10]):  # Limit to first 10
                    report_lines.append(f"  Result {i+1}: {str(result)[:100]}...")
            elif isinstance(stage_results['results'], dict):
                for key, value in stage_results['results'].items():
                    report_lines.append(f"  {key}: {str(value)[:100]}...")

    def _format_protein_sequences(self, sequence_results: Dict) -> str:
        """Format protein sequences for text report"""
        lines = []
        
        if 'generated_sequences' in sequence_results:
            sequences = sequence_results['generated_sequences']
            lines.append(f"Total Generated Sequences: {len(sequences)}")
            lines.append("")
            
            # Show first few sequences with properties
            for i, seq_info in enumerate(sequences[:5]):
                if isinstance(seq_info, dict):
                    lines.append(f"Sequence {i+1}:")
                    lines.append(f"  ID: {seq_info.get('id', 'N/A')}")
                    lines.append(f"  Sequence: {seq_info.get('sequence', 'N/A')[:50]}...")
                    if 'properties' in seq_info:
                        props = seq_info['properties']
                        lines.append(f"  Length: {props.get('length', 'N/A')}")
                        lines.append(f"  Charge: {props.get('charge', 'N/A')}")
                        lines.append(f"  Hydrophobicity: {props.get('hydrophobicity', 'N/A')}")
                    lines.append("")
        
        # Add statistics
        if 'statistics' in sequence_results:
            stats = sequence_results['statistics']
            lines.append("Sequence Statistics:")
            for key, value in stats.items():
                lines.append(f"  {key.replace('_', ' ').title()}: {value}")
        
        return "\n".join(lines)

    def _format_structure_analysis(self, structure_results: Dict) -> str:
        """Format structure analysis results for text report"""
        lines = []
        
        if 'statistics' in structure_results:
            stats = structure_results['statistics']
            lines.append("Structure Prediction Statistics:")
            for key, value in stats.items():
                if isinstance(value, float):
                    lines.append(f"  {key.replace('_', ' ').title()}: {value:.4f}")
                else:
                    lines.append(f"  {key.replace('_', ' ').title()}: {value}")
            lines.append("")
        
        # List predicted structures
        if 'predicted_structures' in structure_results:
            structures = structure_results['predicted_structures']
            lines.append(f"Predicted Structures: {len(structures)}")
            for i, struct in enumerate(structures[:3]):  # Show first 3
                if isinstance(struct, dict):
                    lines.append(f"  Structure {i+1}: {struct.get('id', 'N/A')}")
                    lines.append(f"    File: {struct.get('file_path', 'N/A')}")
                    lines.append(f"    Confidence: {struct.get('confidence', 'N/A')}")
        
        return "\n".join(lines)

    def _format_docking_analysis(self, docking_results: Dict) -> str:
        """Format docking analysis results for text report"""
        lines = []
        
        if 'statistics' in docking_results:
            stats = docking_results['statistics']
            lines.append("Docking Analysis Statistics:")
            for key, value in stats.items():
                if isinstance(value, float):
                    lines.append(f"  {key.replace('_', ' ').title()}: {value:.4f}")
                else:
                    lines.append(f"  {key.replace('_', ' ').title()}: {value}")
            lines.append("")
        
        # List top docking results
        if 'docking_results' in docking_results:
            results = docking_results['docking_results']
            lines.append(f"Docking Results: {len(results)}")
            for i, result in enumerate(results[:3]):  # Show first 3
                if isinstance(result, dict):
                    lines.append(f"  Docking {i+1}: {result.get('protein_id', 'N/A')}")
                    lines.append(f"    Binding Energy: {result.get('binding_energy', 'N/A')} kcal/mol")
                    lines.append(f"    RMSD: {result.get('rmsd', 'N/A')} Å")
        
        return "\n".join(lines)

    def _format_her2_comparison(self, her2_results: Dict) -> str:
        """Format HER2 comparison results for text report"""
        lines = []
        
        if 'her2_results' in her2_results:
            results = her2_results['her2_results']
            lines.append("HER2 Comparison Results:")
            for key, value in results.items():
                if isinstance(value, float):
                    lines.append(f"  {key.replace('_', ' ').title()}: {value:.4f}")
                else:
                    lines.append(f"  {key.replace('_', ' ').title()}: {value}")
            lines.append("")
        
        if 'healthy_protein_results' in her2_results:
            healthy = her2_results['healthy_protein_results']
            lines.append("Healthy Protein Reaction Analysis:")
            for key, value in healthy.items():
                if isinstance(value, float):
                    lines.append(f"  {key.replace('_', ' ').title()}: {value:.4f}")
                else:
                    lines.append(f"  {key.replace('_', ' ').title()}: {value}")
        
        return "\n".join(lines)

    def _format_scientific_validation(self, validation_results: Dict) -> str:
        """Format scientific validation results for text report"""
        lines = []
        
        if 'performance_metrics' in validation_results:
            metrics = validation_results['performance_metrics']
            lines.append("Performance Metrics:")
            for category, values in metrics.items():
                lines.append(f"  {category.replace('_', ' ').title()}:")
                for metric, value in values.items():
                    if isinstance(value, float):
                        lines.append(f"    {metric.replace('_', ' ').title()}: {value:.4f}")
                    else:
                        lines.append(f"    {metric.replace('_', ' ').title()}: {value}")
            lines.append("")
        
        if 'baseline_comparison' in validation_results:
            baseline = validation_results['baseline_comparison']
            lines.append("Baseline Comparison:")
            for model, data in baseline.items():
                lines.append(f"  Model: {model}")
                if 'comparison' in data:
                    for metric, values in data['comparison'].items():
                        if isinstance(values, dict):
                            lines.append(f"    {metric}: Pipeline={values.get('pipeline_mean', 'N/A'):.3f}, Baseline={values.get('baseline_mean', 'N/A'):.3f}")
        
        return "\n".join(lines)

    def _create_final_recommendations(self, results: Dict) -> str:
        """Create final recommendations based on pipeline results"""
        recommendations = []
        
        # Sequence recommendations
        if 'sequence_generation' in results:
            seq_stats = results['sequence_generation'].get('statistics', {})
            total_generated = seq_stats.get('total_generated', 0)
            if total_generated < 100:
                recommendations.append("Consider generating more sequences for better coverage (current: <100)")
            else:
                recommendations.append("Good sequence generation coverage achieved")
        
        # Structure prediction recommendations
        if 'structure_prediction' in results:
            struct_stats = results['structure_prediction'].get('statistics', {})
            high_confidence = struct_stats.get('high_confidence', 0)
            total_predictions = struct_stats.get('total_predictions', 1)
            confidence_rate = high_confidence / total_predictions if total_predictions > 0 else 0
            
            if confidence_rate > 0.8:
                recommendations.append("High-confidence structure predictions obtained - good for downstream analysis")
            elif confidence_rate > 0.5:
                recommendations.append("Moderate structure confidence - consider optimizing sequence properties")
            else:
                recommendations.append("Low structure confidence - review sequence design and generation parameters")
        
        # Docking recommendations
        if 'docking_analysis' in results:
            docking_stats = results['docking_analysis'].get('statistics', {})
            success_rate = docking_stats.get('success_rate', 0)
            
            if success_rate > 0.3:
                recommendations.append("Promising docking results - sequences show good binding potential")
            else:
                recommendations.append("Low docking success rate - consider adjusting binding site or target")
        
        # HER2 comparison recommendations
        if 'her2_comparison_analysis' in results:
            her2_results = results['her2_comparison_analysis'].get('her2_results', {})
            pass_rate = her2_results.get('pass_rate', 0)
            
            if pass_rate > 0.5:
                recommendations.append("Good HER2 similarity achieved - sequences suitable for HER2-targeted design")
            else:
                recommendations.append("Low HER2 similarity - review design constraints or target requirements")
        
        # General recommendations
        recommendations.append("Validate top candidates experimentally before proceeding to development")
        recommendations.append("Consider computational mutagenesis for further optimization")
        recommendations.append("Document all findings for regulatory submission")

        return "\n".join([f"* {rec}" for rec in recommendations])

    def _add_stage_to_csv(self, writer, stage_name: str, stage_results: Dict):
        """Add stage results to CSV"""
        timestamp = datetime.now().isoformat()
        
        if 'statistics' in stage_results:
            for key, value in stage_results['statistics'].items():
                writer.writerow([
                    'Pipeline_Stage', stage_name, key, str(value), 'N/A',
                    f'Statistical metric from {stage_name}', timestamp, 'Completed', ''
                ])
        
        if 'results' in stage_results:
            if isinstance(stage_results['results'], list):
                for i, result in enumerate(stage_results['results'][:10]):  # Limit entries
                    writer.writerow([
                        'Pipeline_Stage', stage_name, f'result_{i+1}', str(result)[:200], 'N/A',
                        f'Individual result from {stage_name}', timestamp, 'Completed', ''
                    ])
            elif isinstance(stage_results['results'], dict):
                for key, value in stage_results['results'].items():
                    writer.writerow([
                        'Pipeline_Stage', stage_name, key, str(value)[:200], 'N/A',
                        f'Result metric from {stage_name}', timestamp, 'Completed', ''
                    ])

    def _add_sequence_data_to_csv(self, writer, sequence_results: Dict):
        """Add detailed sequence data to CSV"""
        timestamp = datetime.now().isoformat()
        
        if 'generated_sequences' in sequence_results:
            sequences = sequence_results['generated_sequences']
            for i, seq_info in enumerate(sequences):
                if isinstance(seq_info, dict):
                    writer.writerow([
                        'Sequence_Data', 'sequence_generation', f'sequence_{i+1}',
                        seq_info.get('sequence', 'N/A'), 'amino_acids',
                        f"Generated protein sequence {i+1}", timestamp, 'Generated',
                        f"ID: {seq_info.get('id', 'N/A')}"
                    ])
                    
                    if 'properties' in seq_info:
                        props = seq_info['properties']
                        for prop_name, prop_value in props.items():
                            writer.writerow([
                                'Sequence_Properties', 'sequence_generation', prop_name,
                                str(prop_value), 'various',
                                f"Sequence property {prop_name}", timestamp, 'Calculated',
                                f"Sequence ID: {seq_info.get('id', 'N/A')}"
                            ])

    def _add_structure_data_to_csv(self, writer, structure_results: Dict):
        """Add detailed structure data to CSV"""
        timestamp = datetime.now().isoformat()
        
        if 'predicted_structures' in structure_results:
            structures = structure_results['predicted_structures']
            for i, struct in enumerate(structures):
                if isinstance(struct, dict):
                    writer.writerow([
                        'Structure_Data', 'structure_prediction', f'structure_{i+1}',
                        struct.get('file_path', 'N/A'), 'PDB_file',
                        f"Predicted 3D structure {i+1}", timestamp, 'Predicted',
                        f"Confidence: {struct.get('confidence', 'N/A')}"
                    ])

    def _add_docking_data_to_csv(self, writer, docking_results: Dict):
        """Add detailed docking data to CSV"""
        timestamp = datetime.now().isoformat()
        
        if 'docking_results' in docking_results:
            results = docking_results['docking_results']
            for i, result in enumerate(results):
                if isinstance(result, dict):
                    writer.writerow([
                        'Docking_Data', 'docking_analysis', f'docking_{i+1}',
                        str(result.get('binding_energy', 'N/A')), 'kcal/mol',
                        f"Docking result {i+1}", timestamp, 'Completed',
                        f"RMSD: {result.get('rmsd', 'N/A')} Å"
                    ])

    def generate_complete_reports(self, results: Dict):
        """Main method to generate complete combined reports"""
        self.logger.info("Generating complete combined reports...")
        
        # Create visualizations
        self.create_visualizations(results)
        
        # Generate combined reports
        self.create_combined_reports(results)
        
        # Update report summary
        self.report_summary = {
            'combined_reports_generated': True,
            'text_report_path': str(self.reports_output_path / "complete_combined_report.txt"),
            'csv_report_path': str(self.reports_output_path / "complete_combined_report.csv"),
            'includes': [
                'pipeline_metadata',
                'sequence_data',
                'structure_predictions',
                'docking_analysis',
                'her2_comparison',
                'scientific_validation',
                'recommendations'
            ],
            'generation_timestamp': datetime.now().isoformat()
        }
        
        self.logger.info("Complete combined reports generation finished")
        return True