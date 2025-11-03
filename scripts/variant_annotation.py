#!/usr/bin/env python3
"""
Variant Annotation Module - Maps genomic variants to amino acid changes
Part of the personalization pipeline for patient-specific protein design
"""

import os
import logging
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import yaml
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

class VariantAnnotator:
    """Annotates genomic variants and maps them to protein sequence changes"""

    def __init__(self, config: Dict, target_spec: Dict):
        self.config = config
        self.target_spec = target_spec
        self.logger = logging.getLogger(__name__)

        # Setup paths
        self.variant_output_path = Path(config['paths']['results']['sequences']) / "variants"
        self.variant_output_path.mkdir(parents=True, exist_ok=True)

        # Personalization settings
        self.personalization = target_spec.get('personalization', {})
        self.variant_data_path = self.personalization.get('snp_data', '')

        # Results storage
        self.variant_annotations = []
        self.amino_acid_changes = {}

    def load_genomic_variants(self) -> Optional[pd.DataFrame]:
        """Load genomic variant data from VCF or CSV file"""
        if not self.variant_data_path:
            self.logger.warning("No variant data path specified")
            return None

        variant_file = Path(self.variant_data_path)
        if not variant_file.exists():
            self.logger.warning(f"Variant file not found: {variant_file}")
            return None

        try:
            if variant_file.suffix.lower() == '.vcf':
                # Parse VCF file
                variants = self._parse_vcf_file(variant_file)
            elif variant_file.suffix.lower() == '.csv':
                # Parse CSV file
                variants = pd.read_csv(variant_file)
            else:
                self.logger.error(f"Unsupported variant file format: {variant_file.suffix}")
                return None

            self.logger.info(f"Loaded {len(variants)} genomic variants")
            return variants

        except Exception as e:
            self.logger.error(f"Error loading variant data: {e}")
            return None

    def _parse_vcf_file(self, vcf_file: Path) -> pd.DataFrame:
        """Parse VCF file format"""
        variants = []

        with open(vcf_file, 'r') as f:
            for line in f:
                if line.startswith('#'):
                    continue

                fields = line.strip().split('\t')
                if len(fields) >= 8:
                    variant = {
                        'chrom': fields[0],
                        'pos': int(fields[1]),
                        'id': fields[2],
                        'ref': fields[3],
                        'alt': fields[4],
                        'qual': fields[5],
                        'filter': fields[6],
                        'info': fields[7]
                    }
                    variants.append(variant)

        return pd.DataFrame(variants)

    def map_variants_to_protein(self, variants_df: pd.DataFrame, protein_sequence: str,
                               gene_info: Dict) -> Dict:
        """Map genomic variants to protein sequence changes"""
        protein_changes = []

        # Get gene coordinates and CDS information
        gene_start = gene_info.get('start', 0)
        gene_end = gene_info.get('end', 0)
        cds_start = gene_info.get('cds_start', gene_start)
        strand = gene_info.get('strand', '+')

        for _, variant in variants_df.iterrows():
            # Check if variant is within gene boundaries
            if gene_start <= variant['pos'] <= gene_end:
                # Calculate position within CDS
                if strand == '+':
                    cds_pos = variant['pos'] - cds_start
                else:
                    cds_pos = gene_end - variant['pos']

                if cds_pos >= 0:
                    # Convert to amino acid position
                    aa_pos = cds_pos // 3 + 1  # 1-based amino acid position

                    if aa_pos <= len(protein_sequence):
                        # Get reference and alternate amino acids
                        ref_aa = protein_sequence[aa_pos - 1]  # 0-based indexing

                        # Determine alternate amino acid (simplified)
                        alt_aa = self._predict_aa_change(variant, ref_aa)

                        if alt_aa != ref_aa:
                            change = {
                                'genomic_position': variant['pos'],
                                'cds_position': cds_pos,
                                'amino_acid_position': aa_pos,
                                'reference_aa': ref_aa,
                                'alternate_aa': alt_aa,
                                'variant_type': 'missense',
                                'clinical_significance': self._assess_clinical_significance(variant)
                            }
                            protein_changes.append(change)

        return {
            'protein_id': gene_info.get('protein_id', ''),
            'total_variants': len(variants_df),
            'coding_variants': len(protein_changes),
            'amino_acid_changes': protein_changes
        }

    def _predict_aa_change(self, variant: pd.Series, ref_aa: str) -> str:
        """Predict amino acid change from genomic variant (simplified)"""
        # This is a simplified implementation
        # In practice, would use codon table and proper translation

        # Mock prediction based on variant type
        alt_base = variant['alt']
        if alt_base in ['A', 'T', 'C', 'G']:
            # Single nucleotide change - predict different amino acid
            aa_options = 'ACDEFGHIKLMNPQRSTVWY'
            return np.random.choice([aa for aa in aa_options if aa != ref_aa])

        return ref_aa  # No change for complex variants

    def _assess_clinical_significance(self, variant: pd.Series) -> str:
        """Assess clinical significance of variant"""
        # Mock assessment - in practice would use ClinVar, dbSNP, etc.
        significance_options = ['benign', 'likely_benign', 'uncertain', 'likely_pathogenic', 'pathogenic']
        return np.random.choice(significance_options, p=[0.4, 0.3, 0.2, 0.08, 0.02])

    def apply_variant_constraints(self, base_sequence: str, variant_changes: List[Dict]) -> str:
        """Apply variant constraints to generate personalized sequence"""
        modified_sequence = list(base_sequence)

        for change in variant_changes:
            aa_pos = change['amino_acid_position'] - 1  # 0-based
            if aa_pos < len(modified_sequence):
                # Check if this change should be applied based on clinical significance
                if change['clinical_significance'] in ['likely_pathogenic', 'pathogenic']:
                    modified_sequence[aa_pos] = change['alternate_aa']
                elif change['clinical_significance'] == 'uncertain':
                    # Apply with lower probability
                    if np.random.random() < 0.5:
                        modified_sequence[aa_pos] = change['alternate_aa']

        return ''.join(modified_sequence)

    def generate_personalized_sequences(self, base_sequences: List[str]) -> List[str]:
        """Generate personalized protein sequences based on genomic variants"""
        self.logger.info("Generating personalized sequences...")

        # Load variant data
        variants_df = self.load_genomic_variants()
        if variants_df is None:
            self.logger.warning("No variant data available, returning base sequences")
            return base_sequences

        # Get gene information (mock data - would come from target_spec or database)
        gene_info = {
            'protein_id': self.target_spec['target_protein']['uniprot_id'],
            'start': 1000000,  # Mock genomic coordinates
            'end': 1100000,
            'cds_start': 1000100,
            'strand': '+'
        }

        # Map variants to protein changes
        variant_mapping = self.map_variants_to_protein(variants_df, base_sequences[0], gene_info)
        self.variant_annotations.append(variant_mapping)

        # Apply constraints to generate personalized sequences
        personalized_sequences = []
        for base_seq in base_sequences:
            personalized_seq = self.apply_variant_constraints(base_seq, variant_mapping['amino_acid_changes'])
            personalized_sequences.append(personalized_seq)

        # Save variant annotations
        self._save_variant_annotations()

        self.logger.info(f"Generated {len(personalized_sequences)} personalized sequences")
        return personalized_sequences

    def _save_variant_annotations(self):
        """Save variant annotations to file"""
        if self.variant_annotations:
            output_file = self.variant_output_path / "variant_annotations.yaml"
            with open(output_file, 'w') as f:
                yaml.dump(self.variant_annotations, f, default_flow_style=False)

            self.logger.info(f"Saved variant annotations to {output_file}")

    def get_results(self) -> Dict:
        """Get variant annotation results"""
        return {
            'variant_annotations': self.variant_annotations,
            'amino_acid_changes': self.amino_acid_changes,
            'output_path': str(self.variant_output_path)
        }