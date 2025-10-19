#!/usr/bin/env python3
"""
Developability Assessment Module - Stage 7
Assesses drug-like properties and developability of protein candidates
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import yaml

class DevelopabilityAssessor:
    """Assesses developability and drug-like properties of protein candidates"""

    def __init__(self, config: Dict, target_spec: Dict):
        self.config = config
        self.target_spec = target_spec
        self.logger = logging.getLogger(__name__)

        # Setup paths
        self.stability_path = Path(config['paths']['results']['md'])
        self.developability_output_path = Path(config['paths']['results']['reports'])
        self.developability_output_path.mkdir(parents=True, exist_ok=True)

        # Developability criteria
        self.developability_criteria = target_spec['success_criteria']['developability']

        # Assessment results
        self.developability_results = []
        self.developability_stats = {}

    def load_stable_candidates(self) -> List[Dict]:
        """Load stable candidates for developability assessment"""
        stable_file = self.stability_path / "stable_candidates.csv"

        if not stable_file.exists():
            self.logger.warning("No stable candidates file found")
            return []

        try:
            df = pd.read_csv(stable_file)
            candidates = df.to_dict('records')
            self.logger.info(f"Loaded {len(candidates)} stable candidates for developability assessment")
            return candidates
        except Exception as e:
            self.logger.error(f"Error loading stable candidates: {e}")
            return []

    def assess_solubility(self, sequence: str) -> Dict:
        """Assess protein solubility"""
        try:
            # Mock solubility assessment
            # In practice, this would use tools like CamSol, Protein-Sol, etc.

            # Simple heuristic based on sequence composition
            hydrophilic_aa = 'DENQKRHST'  # Hydrophilic amino acids
            hydrophobic_aa = 'AILMFWV'    # Hydrophobic amino acids

            hydrophilic_count = sum(1 for aa in sequence if aa in hydrophilic_aa)
            hydrophobic_count = sum(1 for aa in sequence if aa in hydrophobic_aa)

            # Calculate solubility score (0-1, higher is better)
            total_aa = len(sequence)
            if total_aa == 0:
                solubility_score = 0.0
            else:
                # Higher hydrophilic ratio = higher solubility
                hydrophilic_ratio = hydrophilic_count / total_aa
                solubility_score = min(1.0, hydrophilic_ratio + 0.2)  # Add base solubility

            # Mock confidence
            confidence = np.random.uniform(0.7, 0.95)

            return {
                'solubility_score': solubility_score,
                'confidence': confidence,
                'hydrophilic_ratio': hydrophilic_count / total_aa,
                'assessment': 'pass' if solubility_score >= 0.6 else 'fail'
            }

        except Exception as e:
            self.logger.error(f"Error assessing solubility: {e}")
            return {'solubility_score': 0.0, 'confidence': 0.0, 'assessment': 'fail'}

    def assess_aggregation(self, sequence: str) -> Dict:
        """Assess aggregation propensity"""
        try:
            # Mock aggregation assessment
            # In practice, this would use tools like Aggrescan, PASTA, etc.

            # Simple heuristic based on hydrophobic patches
            hydrophobic_aa = 'AILMFWV'
            hydrophobic_count = sum(1 for aa in sequence if aa in hydrophobic_aa)

            # Calculate aggregation risk (0-1, lower is better)
            hydrophobic_ratio = hydrophobic_count / len(sequence)
            aggregation_score = min(1.0, hydrophobic_ratio * 1.5)

            # Mock confidence
            confidence = np.random.uniform(0.7, 0.95)

            return {
                'aggregation_score': aggregation_score,
                'confidence': confidence,
                'hydrophobic_ratio': hydrophobic_ratio,
                'assessment': 'pass' if aggregation_score <= 0.4 else 'fail'
            }

        except Exception as e:
            self.logger.error(f"Error assessing aggregation: {e}")
            return {'aggregation_score': 1.0, 'confidence': 0.0, 'assessment': 'fail'}

    def assess_immunogenicity(self, sequence: str) -> Dict:
        """Assess immunogenicity risk"""
        try:
            # Mock immunogenicity assessment
            # In practice, this would use tools like IEDB, NetMHC, etc.

            # Simple heuristic based on epitope-like patterns
            # Look for patterns that might trigger immune response
            immunogenic_patterns = ['WWWW', 'FFFF', 'RRRR', 'KKKK', 'EEEE', 'DDDD']

            pattern_matches = 0
            for pattern in immunogenic_patterns:
                pattern_matches += sequence.count(pattern)

            # Calculate immunogenicity score (0-1, lower is better)
            sequence_length = len(sequence)
            if sequence_length == 0:
                immuno_score = 0.0
            else:
                # Higher pattern matches = higher immunogenicity risk
                immuno_score = min(1.0, pattern_matches / (sequence_length / 10))

            # Mock confidence
            confidence = np.random.uniform(0.6, 0.9)

            return {
                'immunogenicity_score': immuno_score,
                'confidence': confidence,
                'pattern_matches': pattern_matches,
                'assessment': 'pass' if immuno_score <= 0.3 else 'fail'
            }

        except Exception as e:
            self.logger.error(f"Error assessing immunogenicity: {e}")
            return {'immunogenicity_score': 1.0, 'confidence': 0.0, 'assessment': 'fail'}

    def assess_manufacturability(self, sequence: str) -> Dict:
        """Assess manufacturing feasibility"""
        try:
            # Mock manufacturability assessment
            # In practice, this would consider expression levels, purification, etc.

            # Simple heuristics
            length = len(sequence)
            cysteine_count = sequence.count('C')
            proline_count = sequence.count('P')

            # Optimal length for expression
            length_score = 1.0 if 100 <= length <= 300 else 0.5

            # Cysteine content (important for disulfide bonds but can complicate expression)
            cysteine_score = 1.0 if cysteine_count <= 4 else 0.7

            # Proline content (can affect expression)
            proline_ratio = proline_count / length
            proline_score = 1.0 if proline_ratio <= 0.1 else 0.6

            # Overall manufacturability score
            manufacturability_score = (length_score + cysteine_score + proline_score) / 3.0

            return {
                'manufacturability_score': manufacturability_score,
                'length_score': length_score,
                'cysteine_score': cysteine_score,
                'proline_score': proline_score,
                'assessment': 'pass' if manufacturability_score >= 0.7 else 'fail'
            }

        except Exception as e:
            self.logger.error(f"Error assessing manufacturability: {e}")
            return {'manufacturability_score': 0.0, 'assessment': 'fail'}

    def assess_overall_developability(self, assessments: Dict) -> str:
        """Make overall developability assessment"""
        scores = []

        # Collect all scores
        if 'solubility_score' in assessments:
            scores.append(assessments['solubility_score'])
        if 'aggregation_score' in assessments:
            scores.append(1.0 - assessments['aggregation_score'])  # Invert (lower aggregation is better)
        if 'immunogenicity_score' in assessments:
            scores.append(1.0 - assessments['immunogenicity_score'])  # Invert (lower immuno is better)
        if 'manufacturability_score' in assessments:
            scores.append(assessments['manufacturability_score'])

        if not scores:
            return 'fail'

        # Calculate overall score
        overall_score = np.mean(scores)

        # Make assessment
        if overall_score >= 0.7:
            return 'excellent'
        elif overall_score >= 0.6:
            return 'good'
        elif overall_score >= 0.5:
            return 'moderate'
        else:
            return 'poor'

    def assess_candidate(self, candidate: Dict) -> Dict:
        """Assess developability of a single candidate"""
        sequence = candidate.get('sequence', '')

        # Run all assessments
        solubility = self.assess_solubility(sequence)
        aggregation = self.assess_aggregation(sequence)
        immunogenicity = self.assess_immunogenicity(sequence)
        manufacturability = self.assess_manufacturability(sequence)

        # Combine assessments
        all_assessments = {
            'solubility': solubility,
            'aggregation': aggregation,
            'immunogenicity': immunogenicity,
            'manufacturability': manufacturability
        }

        # Overall assessment
        overall = self.assess_overall_developability(all_assessments)

        # Create result record
        result = {
            'candidate_id': candidate.get('ligand_id', 'unknown'),
            'overall_developability': overall,
            'assessments': all_assessments,
            'success': overall in ['excellent', 'good']
        }

        return result

    def assess(self) -> Dict:
        """Main developability assessment method"""
        self.logger.info("Starting developability assessment...")

        # Load stable candidates
        stable_candidates = self.load_stable_candidates()

        if not stable_candidates:
            self.logger.warning("No stable candidates found for developability assessment")
            # For demo, create mock candidates
            stable_candidates = [
                {'ligand_id': 'DEMO_001', 'sequence': 'ACDEFGHIKLMNPQRSTVWY' * 5},
                {'ligand_id': 'DEMO_002', 'sequence': 'ACDEFGHIKLMNPQRSTVWY' * 4}
            ]

        # Assess each candidate
        developability_results = []

        for candidate in stable_candidates:
            result = self.assess_candidate(candidate)
            developability_results.append(result)

            self.logger.info(f"Assessed {candidate.get('ligand_id', 'unknown')}: {result['overall_developability']}")

        # Analyze results
        if developability_results:
            # Count by overall assessment
            assessment_counts = {}
            for result in developability_results:
                assessment = result['overall_developability']
                assessment_counts[assessment] = assessment_counts.get(assessment, 0) + 1

            self.developability_stats = {
                'total_assessed': len(developability_results),
                'excellent_count': assessment_counts.get('excellent', 0),
                'good_count': assessment_counts.get('good', 0),
                'moderate_count': assessment_counts.get('moderate', 0),
                'poor_count': assessment_counts.get('poor', 0),
                'success_rate': sum(1 for r in developability_results if r['success']) / len(developability_results)
            }

            # Save detailed results
            detailed_results = []
            for result in developability_results:
                detailed_result = {
                    'candidate_id': result['candidate_id'],
                    'overall_developability': result['overall_developability'],
                    'solubility_score': result['assessments']['solubility']['solubility_score'],
                    'aggregation_score': result['assessments']['aggregation']['aggregation_score'],
                    'immunogenicity_score': result['assessments']['immunogenicity']['immunogenicity_score'],
                    'manufacturability_score': result['assessments']['manufacturability']['manufacturability_score'],
                    'success': result['success']
                }
                detailed_results.append(detailed_result)

            results_df = pd.DataFrame(detailed_results)
            results_csv = self.developability_output_path / "developability_assessment.csv"
            results_df.to_csv(results_csv, index=False)

        self.developability_results = developability_results

        self.logger.info(f"Developability assessment completed. {len(developability_results)} candidates assessed.")

        return {
            'success': True,
            'developability_results': developability_results,
            'statistics': self.developability_stats
        }

    def get_results(self) -> Dict:
        """Get developability assessment results"""
        return {
            'developability_results': self.developability_results,
            'statistics': self.developability_stats,
            'output_path': str(self.developability_output_path)
        }