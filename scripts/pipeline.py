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
from .data_collection import DataCollector
from .data_preprocessing import DataPreprocessor
from .sequence_generation import SequenceGenerator
from .structure_prediction import StructurePredictor
from .docking import DockingAnalyzer
from .stability_analysis import StabilityAnalyzer
from .developability import DevelopabilityAssessor
from .reporting import ReportGenerator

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
        self.report_generator = None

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
        self.report_generator = ReportGenerator(self.config, self.target_spec)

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
        self.sequence_generator.generate()
        self.results['sequence_generation'] = self.sequence_generator.get_results()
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

    def run_reporting(self):
        """Stage 8: Generate final reports"""
        self.logger.info("Starting report generation...")
        self.report_generator.generate(self.results)
        self.results['reporting'] = self.report_generator.get_results()
        self.logger.info("Report generation completed")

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
            self.run_reporting()

            # Calculate total runtime
            end_time = datetime.now()
            runtime = end_time - self.start_time

            self.logger.info(f"Pipeline completed successfully in {runtime}")
            self.logger.info(f"Results saved to: {self.config['paths']['results']['reports']}")

            return True

        except Exception as e:
            self.logger.error(f"Pipeline failed with error: {e}")
            return False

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
                                'developability_assessment', 'reporting'],
                        help='Start from specific stage')
    parser.add_argument('--end-stage',
                        choices=['data_collection', 'data_preprocessing', 'sequence_generation',
                                'structure_prediction', 'docking_analysis', 'stability_analysis',
                                'developability_assessment', 'reporting'],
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