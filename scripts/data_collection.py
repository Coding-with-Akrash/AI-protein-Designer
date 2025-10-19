#!/usr/bin/env python3
"""
Data Collection Module - Stage 1
Collects raw protein data from various sources (UniProt, PDB, AlphaFold DB)
"""

import os
import requests
import logging
from pathlib import Path
from typing import Dict, List, Optional
from Bio import SeqIO, Entrez
import yaml

class DataCollector:
    """Handles data collection from various biological databases"""

    def __init__(self, config: Dict, target_spec: Dict):
        self.config = config
        self.target_spec = target_spec
        self.logger = logging.getLogger(__name__)

        # Setup paths
        self.raw_data_path = Path(config['paths']['data']['raw'])
        self.raw_data_path.mkdir(parents=True, exist_ok=True)

        # Data source configurations
        self.data_sources = config['data_sources']

        # Target information
        self.target = target_spec['target_protein']
        self.design_goals = target_spec['design_goals']

        # Collection results
        self.collected_files = []
        self.collection_stats = {}

    def collect_uniprot_sequences(self) -> List[str]:
        """Collect protein sequences from UniProt"""
        self.logger.info(f"Collecting sequences for target: {self.target['name']}")

        collected_files = []

        try:
            # Build UniProt query URL
            base_url = self.data_sources['uniprot']['base_url']
            query_url = f"{base_url}{self.target['uniprot_id']}.{self.data_sources['uniprot']['format']}"

            # Download sequence
            response = requests.get(query_url)
            response.raise_for_status()

            # Save to file
            output_file = self.raw_data_path / f"{self.target['name']}_uniprot.fasta"
            with open(output_file, 'w') as f:
                f.write(response.text)

            collected_files.append(str(output_file))
            self.logger.info(f"Downloaded UniProt sequence: {output_file}")

        except Exception as e:
            self.logger.error(f"Error collecting UniProt data: {e}")

        return collected_files

    def collect_pdb_structure(self) -> List[str]:
        """Collect PDB structure files"""
        self.logger.info(f"Collecting PDB structure: {self.target['pdb_id']}")

        collected_files = []

        try:
            if self.target['pdb_id']:
                # Build PDB download URL
                base_url = self.data_sources['pdb']['base_url']
                pdb_url = f"{base_url}{self.target['pdb_id']}.pdb"

                # Download PDB file
                response = requests.get(pdb_url)
                response.raise_for_status()

                # Save to file
                output_file = self.raw_data_path / f"{self.target['pdb_id']}.pdb"
                with open(output_file, 'w') as f:
                    f.write(response.text)

                collected_files.append(str(output_file))
                self.logger.info(f"Downloaded PDB structure: {output_file}")

        except Exception as e:
            self.logger.error(f"Error collecting PDB data: {e}")

        return collected_files

    def collect_alphafold_structure(self) -> List[str]:
        """Collect AlphaFold predicted structure"""
        self.logger.info(f"Collecting AlphaFold structure: {self.target['alphafold_id']}")

        collected_files = []

        try:
            if self.target['alphafold_id']:
                # Build AlphaFold download URL
                base_url = self.data_sources['alphafold']['base_url']
                af_url = f"{base_url}AF-{self.target['alphafold_id']}-F1-model_v4.pdb"

                # Download AlphaFold PDB file
                response = requests.get(af_url)
                if response.status_code == 200:
                    # Save to file
                    output_file = self.raw_data_path / f"AF_{self.target['alphafold_id']}.pdb"
                    with open(output_file, 'w') as f:
                        f.write(response.text)

                    collected_files.append(str(output_file))
                    self.logger.info(f"Downloaded AlphaFold structure: {output_file}")
                else:
                    self.logger.warning(f"AlphaFold structure not found: {af_url}")

        except Exception as e:
            self.logger.error(f"Error collecting AlphaFold data: {e}")

        return collected_files

    def collect_related_sequences(self) -> List[str]:
        """Collect related protein sequences for training/guidance"""
        self.logger.info("Collecting related sequences for reference...")

        collected_files = []

        try:
            # This would typically involve searching UniProt for similar proteins
            # For now, we'll create a placeholder for related sequences
            related_file = self.raw_data_path / "related_sequences.fasta"

            # Example: Create a simple FASTA file with some reference sequences
            # In a real implementation, this would query UniProt API
            example_sequences = """>REF_HER2_ECD
VLTLRGNSFEVRVDARDGGSFTLSVSRPEGLVAVRVPDGGSLLLDRLLQLPAGSLGTSVLTLRGNSFEVRVDARDGGSFTLSVSRPEGLVAVRVPDGGSLLLDRLLQLPAGSLGTSVLTLRGNSFEVRVDARDGGSFTLSVSRPEGLVAVRVPDGGSLLLDRLLQLPAGSLGTS
>REF_EGFR_ECD
VLTSLGRNSFEVRVDARDGGSFTLSVSRPEGLVAVRVPDGGSLLLDRLLQLPAGSLGTSVLTSLGRNSFEVRVDARDGGSFTLSVSRPEGLVAVRVPDGGSLLLDRLLQLPAGSLGTSVLTSLGRNSFEVRVDARDGGSFTLSVSRPEGLVAVRVPDGGSLLLDRLLQLPAGSLGTS
>REF_BINDING_MOTIF
RGNSFEVRVDARDGGSFTLSVSRPEGLVARGNSFEVRVDARDGGSFTLSVSRPEGLVARGNSFEVRVDARDGGSFTLSVSRPEGLVARGNSFEVRVDARDGGSFTLSVSRPEGLVA
"""

            with open(related_file, 'w') as f:
                f.write(example_sequences)

            collected_files.append(str(related_file))
            self.logger.info(f"Created related sequences file: {related_file}")

        except Exception as e:
            self.logger.error(f"Error collecting related sequences: {e}")

        return collected_files

    def collect(self) -> Dict:
        """Main collection method - orchestrates all data collection"""
        self.logger.info("Starting data collection process...")

        all_collected_files = []

        # Collect from different sources
        uniprot_files = self.collect_uniprot_sequences()
        pdb_files = self.collect_pdb_structure()
        alphafold_files = self.collect_alphafold_structure()
        related_files = self.collect_related_sequences()

        # Combine all files
        all_collected_files.extend(uniprot_files)
        all_collected_files.extend(pdb_files)
        all_collected_files.extend(alphafold_files)
        all_collected_files.extend(related_files)

        # Update collection statistics
        self.collection_stats = {
            'total_files': len(all_collected_files),
            'uniprot_files': len(uniprot_files),
            'pdb_files': len(pdb_files),
            'alphafold_files': len(alphafold_files),
            'related_files': len(related_files),
            'collection_timestamp': str(Path().resolve())
        }

        self.collected_files = all_collected_files

        self.logger.info(f"Data collection completed. Collected {len(all_collected_files)} files.")

        return {
            'success': True,
            'collected_files': all_collected_files,
            'statistics': self.collection_stats
        }

    def get_results(self) -> Dict:
        """Get collection results and statistics"""
        return {
            'collected_files': self.collected_files,
            'statistics': self.collection_stats,
            'raw_data_path': str(self.raw_data_path)
        }

    def verify_collection(self) -> bool:
        """Verify that all expected files were collected successfully"""
        required_files = [
            f"{self.target['name']}_uniprot.fasta",
            f"{self.target['pdb_id']}.pdb"
        ]

        missing_files = []
        for required_file in required_files:
            file_path = self.raw_data_path / required_file
            if not file_path.exists():
                missing_files.append(required_file)

        if missing_files:
            self.logger.warning(f"Missing required files: {missing_files}")
            return False

        self.logger.info("All required files collected successfully")
        return True