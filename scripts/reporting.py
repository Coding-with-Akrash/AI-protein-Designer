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
            if not PY3DMOL_AVAILABLE:
                self.logger.warning("py3Dmol not available, skipping 3D visualization")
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
            report_lines.append(f"• {rec}")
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
        """Main report generation method"""
        self.logger.info("Generating comprehensive pipeline report...")

        # Load and organize results
        organized_results = self.load_pipeline_results(results)

        # Create summary statistics
        summary = self.create_summary_statistics(organized_results)

        # Create visualizations
        self.create_visualizations(organized_results)

        # Generate text report
        text_report = self.generate_text_report(organized_results, summary)

        # Save text report
        report_file = self.reports_output_path / "pipeline_report.txt"
        with open(report_file, 'w') as f:
            f.write(text_report)

        # Save summary as JSON/YAML
        summary_file = self.reports_output_path / "pipeline_summary.yaml"
        with open(summary_file, 'w') as f:
            yaml.dump(summary, f, default_flow_style=False)

        # Update report files list
        self.report_files = [
            str(report_file),
            str(summary_file),
            str(self.reports_output_path / "pipeline_overview.png")
        ]

        # Additional visualization files
        viz_files = [
            "sequence_properties.png", "structure_confidence.png",
            "docking_results.png", "stability_results.png", "developability_results.png"
        ]

        for viz_file in viz_files:
            viz_path = self.reports_output_path / viz_file
            if viz_path.exists():
                self.report_files.append(str(viz_path))

        self.report_summary = summary

        self.logger.info(f"Report generation completed. Files saved to: {self.reports_output_path}")

        return {
            'success': True,
            'report_files': self.report_files,
            'summary': summary
        }

    def get_results(self) -> Dict:
        """Get report generation results"""
        return {
            'report_files': self.report_files,
            'summary': self.report_summary,
            'output_path': str(self.reports_output_path)
        }