#!/usr/bin/env python3
"""
Stability Analysis Module - Stage 6
Analyzes protein stability using molecular dynamics or proxy methods
"""

import os
import logging
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import yaml

class StabilityAnalyzer:
    """Analyzes protein stability and dynamics"""

    def __init__(self, config: Dict, target_spec: Dict):
        self.config = config
        self.target_spec = target_spec
        self.logger = logging.getLogger(__name__)

        # Setup paths
        self.docking_path = Path(config['paths']['results']['docking'])
        self.stability_output_path = Path(config['paths']['results']['md'])
        self.stability_output_path.mkdir(parents=True, exist_ok=True)

        # Stability configuration
        self.stability_params = target_spec['pipeline_parameters']['molecular_dynamics']
        self.stability_criteria = target_spec['success_criteria']['stability']

        # Stability results
        self.stability_results = []
        self.stability_stats = {}

    def load_top_binders(self) -> List[Dict]:
        """Load top binding candidates for stability analysis"""
        top_binders_file = self.docking_path / "top_binders.csv"

        if not top_binders_file.exists():
            self.logger.warning("No top binders file found")
            return []

        try:
            df = pd.read_csv(top_binders_file)
            # Convert to list of dicts for easier processing
            binders = df.to_dict('records')
            self.logger.info(f"Loaded {len(binders)} top binders for stability analysis")
            return binders
        except Exception as e:
            self.logger.error(f"Error loading top binders: {e}")
            return []

    def run_md_simulation(self, ligand_id: str, pdb_file: str) -> Optional[Dict]:
        """Run molecular dynamics simulation (mock implementation)"""
        try:
            self.logger.info(f"Running MD simulation for {ligand_id}")

            # Mock MD simulation - in practice this would use GROMACS, OpenMM, etc.
            # For demonstration, we'll simulate some results

            # Simulate RMSD over time (should stabilize for stable proteins)
            simulation_time = self.stability_params['simulation_time']
            time_points = np.linspace(0, simulation_time, 100)

            # Mock RMSD trajectory - starts high, stabilizes
            initial_rmsd = np.random.uniform(3.0, 6.0)
            final_rmsd = np.random.uniform(1.0, 3.0)

            rmsd_trajectory = initial_rmsd * np.exp(-time_points/2) + final_rmsd

            # Calculate stability metrics
            average_rmsd = np.mean(rmsd_trajectory)
            rmsd_std = np.std(rmsd_trajectory)
            final_rmsd_value = rmsd_trajectory[-1]

            # Mock radius of gyration
            radius_gyration = np.random.uniform(15.0, 25.0)

            # Mock hydrogen bond count
            h_bonds = np.random.randint(50, 150)

            # Save mock trajectory data
            trajectory_data = pd.DataFrame({
                'time': time_points,
                'rmsd': rmsd_trajectory,
                'radius_gyration': [radius_gyration] * len(time_points),
                'h_bonds': [h_bonds] * len(time_points)
            })

            trajectory_file = self.stability_output_path / f"{ligand_id}_trajectory.csv"
            trajectory_data.to_csv(trajectory_file, index=False)

            result = {
                'ligand_id': ligand_id,
                'average_rmsd': average_rmsd,
                'rmsd_std': rmsd_std,
                'final_rmsd': final_rmsd_value,
                'radius_gyration': radius_gyration,
                'h_bonds': h_bonds,
                'simulation_time': simulation_time,
                'temperature': self.stability_params['temperature'],
                'trajectory_file': str(trajectory_file),
                'success': True
            }

            self.logger.info(f"MD simulation completed for {ligand_id}: RMSD = {average_rmsd:.2f} Å")
            return result

        except Exception as e:
            self.logger.error(f"Error in MD simulation for {ligand_id}: {e}")
            return None

    def run_stability_proxy(self, ligand_id: str, sequence: str) -> Optional[Dict]:
        """Run fast stability assessment using proxy methods"""
        try:
            self.logger.info(f"Running stability proxy analysis for {ligand_id}")

            # Mock proxy calculations that would normally use tools like FoldX, Rosetta, etc.

            # Mock ddG calculation (change in free energy)
            ddg_wildtype = 0.0  # Reference
            ddg_mutant = np.random.normal(0.5, 2.0)  # Mock mutant stability

            # Mock thermal stability
            melting_temp = np.random.uniform(45, 75)  # °C

            # Mock aggregation propensity
            aggregation_score = np.random.uniform(0, 1)  # 0 = low, 1 = high

            # Mock flexibility index
            flexibility_index = np.random.uniform(0.2, 0.8)

            result = {
                'ligand_id': ligand_id,
                'ddg': ddg_mutant,
                'melting_temperature': melting_temp,
                'aggregation_score': aggregation_score,
                'flexibility_index': flexibility_index,
                'method': 'proxy',
                'success': True
            }

            self.logger.info(f"Stability proxy analysis completed for {ligand_id}")
            return result

        except Exception as e:
            self.logger.error(f"Error in stability proxy analysis for {ligand_id}: {e}")
            return None

    def analyze_stability_results(self, results: List[Dict]) -> Dict:
        """Analyze stability results and filter by criteria"""
        if not results:
            return {}

        # Convert to DataFrame for analysis
        df = pd.DataFrame(results)

        # Filter by RMSD threshold (if available)
        stable_proteins = []
        for result in results:
            if 'average_rmsd' in result:
                if result['average_rmsd'] <= self.stability_criteria['rmsd_threshold']:
                    stable_proteins.append(result)
            else:
                # For proxy methods, use ddG as stability indicator
                if abs(result.get('ddg', 10)) <= 2.0:  # Reasonable stability threshold
                    stable_proteins.append(result)

        # Calculate statistics
        stats = {
            'total_analyzed': len(results),
            'stable_count': len(stable_proteins),
            'unstable_count': len(results) - len(stable_proteins),
            'stability_rate': len(stable_proteins) / len(results) if results else 0
        }

        # Add method-specific statistics
        if 'average_rmsd' in df.columns:
            stats.update({
                'avg_rmsd': df['average_rmsd'].mean(),
                'best_rmsd': df['average_rmsd'].min(),
                'worst_rmsd': df['average_rmsd'].max()
            })

        if 'ddg' in df.columns:
            stats.update({
                'avg_ddg': df['ddg'].mean(),
                'best_ddg': df['ddg'].min(),
                'worst_ddg': df['ddg'].max()
            })

        return stats

    def analyze(self) -> Dict:
        """Main stability analysis method"""
        self.logger.info("Starting stability analysis...")

        # Load top binders
        top_binders = self.load_top_binders()

        if not top_binders:
            self.logger.warning("No top binders found for stability analysis")
            # For demo purposes, create some mock candidates
            top_binders = [
                {'ligand_id': 'DEMO_001', 'sequence': 'ACDEFGHIKLMNPQRSTVWY' * 5},
                {'ligand_id': 'DEMO_002', 'sequence': 'ACDEFGHIKLMNPQRSTVWY' * 4},
                {'ligand_id': 'DEMO_003', 'sequence': 'ACDEFGHIKLMNPQRSTVWY' * 6}
            ]

        # Run stability analysis for each candidate
        stability_results = []

        for binder in top_binders[:5]:  # Limit for demo
            ligand_id = binder['ligand_id']

            # Choose method based on availability and time constraints
            # For demo, we'll use proxy method (faster)
            if self.stability_params['simulation_time'] > 10:
                # Use full MD simulation for longer runs
                result = self.run_md_simulation(ligand_id, f"{ligand_id}.pdb")
            else:
                # Use proxy method for quick assessment
                result = self.run_stability_proxy(ligand_id, binder.get('sequence', ''))

            if result:
                stability_results.append(result)

        # Analyze results
        if stability_results:
            self.stability_stats = self.analyze_stability_results(stability_results)

            # Save results to CSV
            results_df = pd.DataFrame(stability_results)
            results_csv = self.stability_output_path / "stability_results.csv"
            results_df.to_csv(results_csv, index=False)

            # Save stable candidates
            stable_candidates = []
            for result in stability_results:
                if result.get('average_rmsd', 10) <= self.stability_criteria['rmsd_threshold']:
                    stable_candidates.append(result)
                elif abs(result.get('ddg', 10)) <= 2.0:
                    stable_candidates.append(result)

            if stable_candidates:
                stable_df = pd.DataFrame(stable_candidates)
                stable_csv = self.stability_output_path / "stable_candidates.csv"
                stable_df.to_csv(stable_csv, index=False)

        self.stability_results = stability_results

        self.logger.info(f"Stability analysis completed. {len(stability_results)} structures analyzed.")

        return {
            'success': True,
            'stability_results': stability_results,
            'statistics': self.stability_stats,
            'stable_candidates': stable_candidates if 'stable_candidates' in locals() else []
        }

    def get_results(self) -> Dict:
        """Get stability analysis results"""
        return {
            'stability_results': self.stability_results,
            'statistics': self.stability_stats,
            'output_path': str(self.stability_output_path)
        }