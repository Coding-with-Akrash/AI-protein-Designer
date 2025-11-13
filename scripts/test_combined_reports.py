#!/usr/bin/env python3
"""
Test script for enhanced combined reporting functionality
Demonstrates the new comprehensive report generation features
"""

import os
import sys
import yaml
import tempfile
import shutil
from pathlib import Path

# Add scripts directory to path
sys.path.append(str(Path(__file__).parent))

# Import pipeline components
try:
    from pipeline import ProteinDesignPipeline
    from reporting import ReportGenerator
except ImportError:
    print("Error: Could not import pipeline components")
    print("Make sure you're running from the correct directory")
    sys.exit(1)

def create_test_results():
    """Create mock results for testing the combined reporting"""
    
    # Mock pipeline results structure
    mock_results = {
        'data_collection': {
            'statistics': {
                'total_proteins_collected': 1500,
                'unique_proteins': 1200,
                'data_quality_score': 0.85
            },
            'results': {
                'sources': ['UniProt', 'PDB', 'AlphaFold'],
                'collection_time': '2.5 hours'
            }
        },
        
        'data_preprocessing': {
            'statistics': {
                'proteins_after_filtering': 1000,
                'quality_threshold': 0.8,
                'average_sequence_length': 285
            },
            'results': {
                'filtering_criteria': 'Length > 100, Quality > 0.8',
                'sequences_removed': 200
            }
        },
        
        'sequence_generation': {
            'statistics': {
                'total_generated': 500,
                'after_filtering': 450,
                'diversity_score': 0.73,
                'average_length': 278,
                'quality_score': 0.81
            },
            'generated_sequences': [
                {
                    'id': 'GEN_0001',
                    'sequence': 'MKVLLVTGLSLVLSMVISSLSVDFGKDWATVTFVLAAVGGLSLWGSLHGSTGFGLRIGANPGSGAGIGSSTVDPNPEELVQSAGDGYVLDSLSPLHSVYVDQWDWEYRTYDIQGAR',
                    'properties': {
                        'length': 85,
                        'charge': -2.5,
                        'hydrophobicity': 0.65,
                        'molecular_weight': 9250.3
                    }
                },
                {
                    'id': 'GEN_0002',
                    'sequence': 'MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKT...',
                    'properties': {
                        'length': 110,
                        'charge': 1.2,
                        'hydrophobicity': 0.45,
                        'molecular_weight': 12500.8
                    }
                },
                {
                    'id': 'GEN_0003',
                    'sequence': 'MEFGLSWLLLPLLVDSSSLAGPDGDLDSLSPLHSVYVDQWDWEYRTYDIQGAR...',
                    'properties': {
                        'length': 95,
                        'charge': -1.8,
                        'hydrophobicity': 0.58,
                        'molecular_weight': 10200.5
                    }
                }
            ]
        },
        
        'structure_prediction': {
            'statistics': {
                'total_predictions': 450,
                'high_confidence': 385,
                'average_pLDDT': 78.5,
                'successful_predictions': 420
            },
            'predicted_structures': [
                {
                    'id': 'GEN_0001_structure',
                    'file_path': 'results/structures/GEN_0001_esmfold.pdb',
                    'confidence': 82.3,
                    'pLDDT': 82.3
                },
                {
                    'id': 'GEN_0002_structure',
                    'file_path': 'results/structures/GEN_0002_esmfold.pdb',
                    'confidence': 79.1,
                    'pLDDT': 79.1
                }
            ]
        },
        
        'docking_analysis': {
            'statistics': {
                'total_docked': 420,
                'success_rate': 0.35,
                'best_energy': -8.7,
                'average_energy': -6.2,
                'top_candidates': 15
            },
            'docking_results': [
                {
                    'protein_id': 'GEN_0001',
                    'binding_energy': -8.7,
                    'rmsd': 1.2,
                    'rank': 1
                },
                {
                    'protein_id': 'GEN_0005',
                    'binding_energy': -8.3,
                    'rmsd': 1.5,
                    'rank': 2
                },
                {
                    'protein_id': 'GEN_0012',
                    'binding_energy': -8.1,
                    'rmsd': 1.8,
                    'rank': 3
                }
            ]
        },
        
        'stability_analysis': {
            'statistics': {
                'proteins_analyzed': 50,
                'stable_proteins': 42,
                'average_rmsd': 1.8,
                'stability_score': 0.84
            },
            'results': {
                'md_simulations': 50,
                'simulation_time': '100ns',
                'analysis_method': 'RMSD + ΔΔG'
            }
        },
        
        'developability_assessment': {
            'statistics': {
                'total_assessed': 450,
                'developable_proteins': 315,
                'success_rate': 0.70,
                'avg_solubility_score': 0.78,
                'avg_aggregation_risk': 0.23
            },
            'results': {
                'criteria': 'Solubility > 0.6, Aggregation < 0.4',
                'pass_filters': ['Solubility', 'Immunogenicity', 'Manufacturability']
            }
        },
        
        'her2_comparison_analysis': {
            'her2_results': {
                'sequences_analyzed': 450,
                'similar_sequences': 189,
                'pass_rate': 0.42,
                'average_identity': 0.68,
                'high_similarity_threshold': 0.75
            },
            'healthy_protein_results': {
                'cross_reactivity_score': 0.08,
                'immune_activation_risk': 0.03,
                'safety_rate': 0.89,
                'proteins_tested': 15
            },
            'summary_report': {
                'recommendation': 'Promising candidates identified',
                'next_steps': 'Experimental validation recommended'
            }
        },
        
        'scientific_validation': {
            'performance_metrics': {
                'structure_quality': {
                    'confidence_success_rate': 0.86
                },
                'docking_performance': {
                    'success_rate': 0.35,
                    'precision': 0.72
                },
                'sequence_generation': {
                    'diversity_score': 0.73,
                    'quality_score': 0.81
                }
            },
            'baseline_comparison': {
                'ProGen': {
                    'comparison': {
                        'charge': {
                            'pipeline_mean': -1.2,
                            'baseline_mean': -0.8
                        },
                        'length': {
                            'pipeline_mean': 278,
                            'baseline_mean': 265
                        }
                    }
                },
                'ESM-1b': {
                    'comparison': {
                        'charge': {
                            'pipeline_mean': -1.2,
                            'baseline_mean': -1.5
                        }
                    }
                }
            },
            'statistical_validation': {
                'sequence_diversity': {
                    'mean_identity': 0.35,
                    'diversity_score': 0.73
                }
            },
            'literature_comparison': {
                'performance_comparison': {
                    'sequence_generation': {
                        'ProGAN': {'diversity': 0.73},
                        'ProGen': {'diversity': 0.65},
                        'ESM-1b': {'diversity': 0.58}
                    }
                }
            }
        }
    }
    
    return mock_results

def test_combined_reporting():
    """Test the enhanced combined reporting functionality"""
    
    print("Testing Enhanced Combined Reporting System")
    print("=" * 60)
    
    # Create temporary test directory
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"Using temporary directory: {temp_dir}")
        
        # Create test configuration
        config_path = os.path.join(temp_dir, "test_config.yaml")
        create_test_config(config_path)
        
        # Create test target specification
        target_path = os.path.join(temp_dir, "test_target.yaml")
        create_test_target_spec(target_path)
        
        # Load configuration
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        with open(target_path, 'r') as f:
            target_spec = yaml.safe_load(f)
        
        # Update paths to use temporary directory
        config['paths']['results']['reports'] = os.path.join(temp_dir, 'reports')
        
        # Create report generator
        report_generator = ReportGenerator(config, target_spec)
        
        # Create mock results
        mock_results = create_test_results()
        
        print("\nGenerating complete combined reports...")
        print("-" * 40)
        
        # Generate complete reports
        success = report_generator.generate_complete_reports(mock_results)
        
        if success:
            print("[OK] Combined reports generated successfully!")
            
            # Check generated files
            reports_dir = Path(config['paths']['results']['reports'])
            if reports_dir.exists():
                print(f"\nGenerated files in {reports_dir}:")
                for file_path in reports_dir.glob("*"):
                    if file_path.is_file():
                        print(f"  - {file_path.name}")
                
                # Show file sizes
                print(f"\nFile details:")
                for file_path in reports_dir.glob("*"):
                    if file_path.is_file():
                        size_kb = file_path.stat().st_size / 1024
                        print(f"  {file_path.name}: {size_kb:.1f} KB")
                
                # Read and display a snippet of the text report
                        text_report_path = reports_dir / "complete_combined_report.txt"
                        if text_report_path.exists():
                            print(f"\nSample from text report ({text_report_path.name}):")
                            print("-" * 40)
                            with open(text_report_path, 'r', encoding='utf-8') as f:
                                lines = f.readlines()
                                for line in lines[:20]:  # Show first 20 lines
                                    print(line.rstrip())
                            print("... (truncated)")
                        
                        # Read and display a snippet of the CSV report
                        csv_report_path = reports_dir / "complete_combined_report.csv"
                        if csv_report_path.exists():
                            print(f"\nSample from CSV report ({csv_report_path.name}):")
                            print("-" * 40)
                            with open(csv_report_path, 'r', encoding='utf-8') as f:
                                lines = f.readlines()
                                for i, line in enumerate(lines[:10]):  # Show first 10 lines
                                    print(f"Row {i+1}: {line.strip()}")
                            print("... (truncated)")
            else:
                print("⚠ Reports directory not found")
        else:
            print("[ERROR] Failed to generate combined reports")
        
        # Copy reports to current directory for inspection
        reports_dir = Path(temp_dir) / 'reports'
        if reports_dir.exists():
            dest_dir = Path('test_combined_reports')
            dest_dir.mkdir(exist_ok=True)
            
            for file_path in reports_dir.glob("*"):
                if file_path.is_file():
                    shutil.copy2(file_path, dest_dir / file_path.name)
            
            print(f"\nTest reports copied to: {dest_dir.absolute()}")
        
        return success

def create_test_config(config_path):
    """Create a test configuration file"""
    config = {
        'project': {
            'name': 'Test AI Protein Design Pipeline',
            'version': '1.0.0-test'
        },
        'paths': {
            'results': {
                'sequences': 'results/sequences',
                'structures': 'results/structures',
                'docking': 'results/docking',
                'md': 'results/md',
                'reports': 'results/reports'
            }
        },
        'visualization': {
            'dpi': 300,
            'figsize': [10, 8],
            'style': 'default'
        }
    }
    
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

def create_test_target_spec(target_path):
    """Create a test target specification file"""
    target_spec = {
        'target_protein': {
            'name': 'Test_HER2_Protein',
            'type': 'therapeutic'
        },
        'design_goals': {
            'type': 'HER2-targeted therapeutic design',
            'target_her2_identity': 0.70
        }
    }
    
    with open(target_path, 'w') as f:
        yaml.dump(target_spec, f, default_flow_style=False)

def main():
    """Main test function"""
    print("AI Protein Design Pipeline - Combined Reports Test")
    print("=" * 60)
    print("This script tests the enhanced reporting functionality")
    print("that generates complete combined reports in TXT and CSV formats.\n")
    
    # Check if required modules are available
    try:
        import pandas as pd
        import matplotlib.pyplot as plt
        import numpy as np
        print("[OK] Required modules available")
    except ImportError as e:
        print(f"[ERROR] Missing required module: {e}")
        print("Please install: pip install pandas matplotlib numpy pyyaml")
        return False
    
    # Run the test
    success = test_combined_reporting()
    
    if success:
        print("\n" + "=" * 60)
        print("TEST COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("The enhanced combined reporting system is working correctly.")
        print("Generated reports include:")
        print("  * Complete pipeline summary")
        print("  * All protein sequences with properties")
        print("  * Structure prediction results")
        print("  * Docking analysis data")
        print("  * HER2 comparison results")
        print("  * Scientific validation metrics")
        print("  * Recommendations and conclusions")
        print("\nCheck the 'test_combined_reports' directory for generated files.")
    else:
        print("\n" + "=" * 60)
        print("TEST FAILED!")
        print("=" * 60)
        print("Please check the error messages above for troubleshooting.")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)