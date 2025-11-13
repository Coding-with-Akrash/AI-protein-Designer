#!/usr/bin/env python3
"""
AI Protein Design Pipeline - Main Orchestrator
Coordinates all stages of the protein design pipeline
"""

import os
import sys
import yaml
import logging
import argparse
from pathlib import Path
from datetime import datetime

# Import pipeline modules
try:
    from .data_collection import DataCollector
    from .data_preprocessing import DataPreprocessor
    from .sequence_generation import SequenceGenerator
    from .structure_prediction import StructurePredictor
    from .docking import DockingAnalyzer
    from .stability_analysis import StabilityAnalyzer
    from .developability import DevelopabilityAssessor
    from .her2_comparison_analysis import HER2ComparisonAnalyzer
    from .reporting import ReportGenerator
    from .variant_annotation import VariantAnnotator
except ImportError:
    # Fallback for direct execution
    from data_collection import DataCollector
    from data_preprocessing import DataPreprocessor
    from sequence_generation import SequenceGenerator
    from structure_prediction import StructurePredictor
    from docking import DockingAnalyzer
    from stability_analysis import StabilityAnalyzer
    from developability import DevelopabilityAssessor
    from her2_comparison_analysis import HER2ComparisonAnalyzer
    from reporting import ReportGenerator
    from variant_annotation import VariantAnnotator

class ProteinDesignPipeline:
    """Main pipeline class that orchestrates the entire protein design workflow"""

    def __init__(self, config_path="config.yaml", target_spec_path="target_spec.yaml"):
        """Initialize the pipeline with configuration files"""
        self.config_path = config_path
        self.target_spec_path = target_spec_path
        self.config = self._load_config()
        self.target_spec = self._load_target_spec()
        self.setup_logging()

        # Initialize pipeline stages
        self.data_collector = None
        self.data_preprocessor = None
        self.sequence_generator = None
        self.structure_predictor = None
        self.docking_analyzer = None
        self.stability_analyzer = None
        self.developability_assessor = None
        self.her2_comparison_analyzer = None
        self.report_generator = None
        self.variant_annotator = None

        # Track pipeline progress
        self.results = {}
        self.start_time = None

    def _load_config(self):
        """Load main configuration file"""
        try:
            with open(self.config_path, 'r') as file:
                return yaml.safe_load(file)
        except Exception as e:
            print(f"Error loading config file: {e}")
            sys.exit(1)

    def _load_target_spec(self):
        """Load target specification file"""
        try:
            with open(self.target_spec_path, 'r') as file:
                return yaml.safe_load(file)
        except Exception as e:
            print(f"Error loading target spec file: {e}")
            sys.exit(1)

    def setup_logging(self):
        """Setup logging configuration"""
        log_config = self.config['logging']
        logging.basicConfig(
            level=getattr(logging, log_config['level']),
            format=log_config['format'],
            handlers=[
                logging.FileHandler(log_config['file']),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)

    def initialize_stages(self):
        """Initialize all pipeline stages"""
        self.logger.info("Initializing pipeline stages...")

        # Initialize each stage
        self.data_collector = DataCollector(self.config, self.target_spec)
        self.data_preprocessor = DataPreprocessor(self.config, self.target_spec)
        self.sequence_generator = SequenceGenerator(self.config, self.target_spec)
        self.structure_predictor = StructurePredictor(self.config, self.target_spec)
        self.docking_analyzer = DockingAnalyzer(self.config, self.target_spec)
        self.stability_analyzer = StabilityAnalyzer(self.config, self.target_spec)
        self.developability_assessor = DevelopabilityAssessor(self.config, self.target_spec)
        self.her2_comparison_analyzer = HER2ComparisonAnalyzer(self.config, self.target_spec)
        self.report_generator = ReportGenerator(self.config, self.target_spec)
        self.variant_annotator = VariantAnnotator(self.config, self.target_spec)

        self.logger.info("All pipeline stages initialized successfully")

    def run_data_collection(self):
        """Stage 1: Collect raw data"""
        self.logger.info("Starting data collection...")
        self.data_collector.collect()
        self.results['data_collection'] = self.data_collector.get_results()
        self.logger.info("Data collection completed")

    def run_data_preprocessing(self):
        """Stage 2: Preprocess and clean data"""
        self.logger.info("Starting data preprocessing...")
        self.data_preprocessor.preprocess()
        self.results['data_preprocessing'] = self.data_preprocessor.get_results()
        self.logger.info("Data preprocessing completed")

    def run_sequence_generation(self):
        """Stage 3: Generate new protein sequences"""
        self.logger.info("Starting sequence generation...")

        # Generate base sequences
        base_results = self.sequence_generator.generate()

        # Apply personalization if enabled
        if self.target_spec.get('personalization', {}).get('enabled', False):
            self.logger.info("Applying personalization constraints...")
            base_sequences = base_results['generated_sequences']
            personalized_sequences = self.variant_annotator.generate_personalized_sequences(base_sequences)

            # Update results with personalized sequences
            base_results['personalized_sequences'] = personalized_sequences
            base_results['personalization_applied'] = True

        self.results['sequence_generation'] = base_results
        self.logger.info("Sequence generation completed")

    def run_structure_prediction(self):
        """Stage 4: Predict 3D structures"""
        self.logger.info("Starting structure prediction...")
        self.structure_predictor.predict()
        self.results['structure_prediction'] = self.structure_predictor.get_results()
        self.logger.info("Structure prediction completed")

    def run_docking_analysis(self):
        """Stage 5: Analyze protein-target docking"""
        self.logger.info("Starting docking analysis...")
        self.docking_analyzer.analyze()
        self.results['docking_analysis'] = self.docking_analyzer.get_results()
        self.logger.info("Docking analysis completed")

    def run_stability_analysis(self):
        """Stage 6: Analyze protein stability"""
        self.logger.info("Starting stability analysis...")
        self.stability_analyzer.analyze()
        self.results['stability_analysis'] = self.stability_analyzer.get_results()
        self.logger.info("Stability analysis completed")

    def run_developability_assessment(self):
        """Stage 7: Assess developability"""
        self.logger.info("Starting developability assessment...")
        self.developability_assessor.assess()
        self.results['developability_assessment'] = self.developability_assessor.get_results()
        self.logger.info("Developability assessment completed")

    def run_her2_comparison_analysis(self):
        """Stage 8: Run HER2 comparison and healthy protein reaction analysis"""
        self.logger.info("Starting HER2 comparison and healthy protein reaction analysis...")
        
        # Get generated sequences from sequence generation stage
        if 'sequence_generation' in self.results:
            generated_sequences = self.results['sequence_generation'].get('generated_sequences', [])
            
            if generated_sequences:
                # Run HER2 comparison analysis
                her2_results = self.her2_comparison_analyzer.run_her2_comparison_analysis(generated_sequences)
                
                # Run healthy protein reaction analysis
                healthy_protein_results = self.her2_comparison_analyzer.run_healthy_protein_reaction_analysis(generated_sequences)
                
                # Generate summary report
                summary_report = self.her2_comparison_analyzer.generate_summary_report(her2_results, healthy_protein_results)
                
                # Store results
                self.results['her2_comparison_analysis'] = {
                    'her2_results': her2_results,
                    'healthy_protein_results': healthy_protein_results,
                    'summary_report': summary_report
                }
                
                self.logger.info("HER2 comparison and healthy protein reaction analysis completed")
            else:
                self.logger.warning("No generated sequences found for HER2 comparison analysis")
        else:
            self.logger.warning("Sequence generation results not found for HER2 comparison analysis")

    def run_reporting(self):
        """Stage 9: Generate final reports"""
        self.logger.info("Starting report generation...")
        self.report_generator.generate(self.results)
        self.results['reporting'] = self.report_generator.get_results()
        self.logger.info("Report generation completed")

    def run_scientific_validation(self):
        """Run scientific validation and benchmarking"""
        self.logger.info("Running scientific validation...")

        # Import validation module
        try:
            from .scientific_validation import ScientificValidator
        except ImportError:
            from scientific_validation import ScientificValidator

        validator = ScientificValidator(self.config, self.target_spec)
        validation_results = validator.run_validation(self.results)

        self.results['scientific_validation'] = validation_results
        self.logger.info("Scientific validation completed")

    def run_full_pipeline(self):
        """Run the complete pipeline from start to finish"""
        self.start_time = datetime.now()
        self.logger.info("Starting full AI Protein Design Pipeline...")

        try:
            # Run all stages in sequence
            self.run_data_collection()
            self.run_data_preprocessing()
            self.run_sequence_generation()
            self.run_structure_prediction()
            self.run_docking_analysis()
            self.run_stability_analysis()
            self.run_developability_assessment()
            self.run_her2_comparison_analysis()  # HER2 comparison and healthy protein analysis
            self.run_scientific_validation()  # Scientific validation with benchmarking
            self.run_reporting()

            # Calculate total runtime
            end_time = datetime.now()
            runtime = end_time - self.start_time

            self.logger.info(f"Pipeline completed successfully in {runtime}")
            self.logger.info(f"Results saved to: {self.config['paths']['results']['reports']}")

            # Generate final summary report
            self._generate_final_summary(runtime)

            return True

        except Exception as e:
            self.logger.error(f"Pipeline failed with error: {e}")
            return False

    def _generate_final_summary(self, runtime):
        """Generate final pipeline summary"""
        summary_path = Path(self.config['paths']['results']['reports']) / "pipeline_final_summary.yaml"

        summary = {
            'pipeline_execution': {
                'start_time': self.start_time.isoformat(),
                'runtime_seconds': runtime.total_seconds(),
                'success': True
            },
            'configuration': {
                'target_protein': self.target_spec['target_protein']['name'],
                'pipeline_version': self.config['project']['version'],
                'models_used': {
                    'sequence_generator': self.config['models']['sequence_generator']['name'],
                    'structure_predictor': self.config['models']['structure_predictor']['name']
                }
            },
            'results_summary': {
                'sequences_generated': len(self.results.get('sequence_generation', {}).get('generated_sequences', [])),
                'structures_predicted': self.results.get('structure_prediction', {}).get('statistics', {}).get('total_predictions', 0),
                'docking_runs': self.results.get('docking_analysis', {}).get('statistics', {}).get('total_docked', 0),
                'her2_comparison_completed': 'her2_comparison_analysis' in self.results,
                'validation_completed': 'scientific_validation' in self.results
            },
            'quality_metrics': {
                'avg_plddt': self.results.get('structure_prediction', {}).get('statistics', {}).get('average_pLDDT', 0),
                'best_binding_energy': self.results.get('docking_analysis', {}).get('statistics', {}).get('best_energy', 0),
                'validation_score': self.results.get('scientific_validation', {}).get('performance_metrics', {}).get('structure_quality', {}).get('confidence_success_rate', 0),
                'her2_pass_rate': self.results.get('her2_comparison_analysis', {}).get('her2_results', {}).get('pass_rate', 0),
                'healthy_protein_safety_rate': self.results.get('her2_comparison_analysis', {}).get('healthy_protein_results', {}).get('safety_rate', 0)
            },
            'data_provenance': self.config['data_provenance'],
            'ethical_compliance': self.config['data_provenance']['ethical_compliance']
        }

        with open(summary_path, 'w') as f:
            yaml.dump(summary, f, default_flow_style=False)

        self.logger.info(f"Final summary saved to: {summary_path}")

    def run_partial_pipeline(self, start_stage=None, end_stage=None):
        """Run a subset of the pipeline stages"""
        stage_map = {
            'data_collection': self.run_data_collection,
            'data_preprocessing': self.run_data_preprocessing,
            'sequence_generation': self.run_sequence_generation,
            'structure_prediction': self.run_structure_prediction,
            'docking_analysis': self.run_docking_analysis,
            'stability_analysis': self.run_stability_analysis,
            'developability_assessment': self.run_developability_assessment,
            'her2_comparison_analysis': self.run_her2_comparison_analysis,
            'scientific_validation': self.run_scientific_validation,
            'reporting': self.run_reporting
        }

        stages = list(stage_map.keys())
        if start_stage:
            start_idx = stages.index(start_stage)
            stages = stages[start_idx:]

        if end_stage:
            end_idx = stages.index(end_stage) + 1
            stages = stages[:end_idx]

        self.logger.info(f"Running partial pipeline: {stages}")

        for stage in stages:
            stage_map[stage]()

    def get_pipeline_status(self):
        """Get current pipeline status and results"""
        return {
            'config': self.config,
            'target_spec': self.target_spec,
            'results': self.results,
            'start_time': self.start_time,
            'status': 'running' if self.start_time else 'not_started'
        }

def main():
    """Main function to run the pipeline"""
    parser = argparse.ArgumentParser(description='AI Protein Design Pipeline')
    parser.add_argument('--config', default='config.yaml',
                        help='Path to configuration file')
    parser.add_argument('--target-spec', default='target_spec.yaml',
                        help='Path to target specification file')
    parser.add_argument('--start-stage',
                         choices=['data_collection', 'data_preprocessing', 'sequence_generation',
                                 'structure_prediction', 'docking_analysis', 'stability_analysis',
                                 'developability_assessment', 'her2_comparison_analysis', 'scientific_validation', 'reporting'],
                         help='Start from specific stage')
    parser.add_argument('--end-stage',
                         choices=['data_collection', 'data_preprocessing', 'sequence_generation',
                                 'structure_prediction', 'docking_analysis', 'stability_analysis',
                                 'developability_assessment', 'her2_comparison_analysis', 'scientific_validation', 'reporting'],
                         help='End at specific stage')
    parser.add_argument('--status', action='store_true',
                        help='Show pipeline status')

    args = parser.parse_args()

    # Create pipeline instance
    pipeline = ProteinDesignPipeline(args.config, args.target_spec)

    if args.status:
        status = pipeline.get_pipeline_status()
        print("Pipeline Status:")
        print(f"Configuration: {status['config']['project']['name']}")
        print(f"Target: {status['target_spec']['target_protein']['name']}")
        print(f"Status: {status['status']}")
        if status['results']:
            print(f"Completed stages: {list(status['results'].keys())}")
        return

    # Initialize pipeline stages
    pipeline.initialize_stages()

    # Run pipeline
    if args.start_stage or args.end_stage:
        pipeline.run_partial_pipeline(args.start_stage, args.end_stage)
    else:
        success = pipeline.run_full_pipeline()
        sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()