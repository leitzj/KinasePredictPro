#!/usr/bin/env python3
"""
Parse BindingDB to calculate kinase selectivity

Supports two modes:
1. Specific kinase (e.g., CAMK2D)
2. Kinase family (e.g., all CAMK family members)

Usage:
  # For specific kinase
  python parse_bindingdb_selectivity.py \
    --bindingdb BindingDB_All.tsv \
    --target-kinase CAMK2D \
    --target-uniprot Q13554 \
    --output camk2d_empirical.csv \
    --min-kinases 10

  # For kinase family
  python parse_bindingdb_selectivity.py \
    --bindingdb BindingDB_All.tsv \
    --target-family CAMK \
    --family-mapping kinase_family.tsv \
    --output camk_family_empirical.csv \
    --min-kinases 10
"""

import pandas as pd
import numpy as np
import argparse
from tqdm import tqdm

def parse_bindingdb(bindingdb_file):
    """Load BindingDB with relevant columns"""
    print(f"Loading BindingDB from {bindingdb_file}...")
    
    usecols = [
        'Ligand SMILES',
        'BindingDB MonomerID',
        'UniProt (SwissProt) Primary ID of Target Chain',
        'Target Name Assigned by Curator or DataSource',
        'IC50 (nM)',
        'Ki (nM)',
        'Kd (nM)',
        'Target Source Organism According to Curator or DataSource'
    ]
    
    df = pd.read_csv(bindingdb_file, sep='\t', usecols=usecols, low_memory=False)
    print(f"Loaded {len(df):,} measurements")
    
    # Human only
    df = df[df['Target Source Organism According to Curator or DataSource'].str.contains(
        'Homo sapiens', na=False, case=False)]
    print(f"Human targets: {len(df):,} measurements")
    
    return df

def extract_affinity(df):
    """Extract best affinity value (IC50, Ki, or Kd) and convert to pAffinity"""
    def get_best_affinity(row):
        values = []
        for col in ['IC50 (nM)', 'Ki (nM)', 'Kd (nM)']:
            if pd.notna(row[col]):
                try:
                    val_str = str(row[col]).replace('>', '').replace('<', '')
                    val = float(val_str)
                    if val > 0:
                        values.append(val)
                except:
                    pass
        return min(values) if values else np.nan
    
    print("Extracting affinity values...")
    df['affinity_nM'] = df.apply(get_best_affinity, axis=1)
    df = df[df['affinity_nM'].notna()].copy()
    df['pAffinity'] = -np.log10(df['affinity_nM'] * 1e-9)
    print(f"Valid affinity values: {len(df):,}")
    
    return df

def load_family_mapping(mapping_file):
    """Load kinase family mapping"""
    print(f"Loading family mapping from {mapping_file}...")
    df = pd.read_csv(mapping_file, sep='\t')
    
    mapping = {}
    for _, row in df.iterrows():
        mapping[row['Entry']] = row['Family']
    
    print(f"Loaded {len(mapping)} kinase family mappings")
    return mapping

def calculate_selectivity_specific_kinase(df, target_uniprot, min_kinases):
    """Calculate selectivity for a specific kinase"""
    print(f"\nCalculating selectivity for kinase {target_uniprot}...")
    
    # Get compounds with target data
    target_compounds = df[
        df['UniProt (SwissProt) Primary ID of Target Chain'] == target_uniprot
    ]['BindingDB MonomerID'].unique()
    
    print(f"Compounds with target data: {len(target_compounds):,}")
    
    results = []
    
    for monomer_id in tqdm(target_compounds, desc="Processing compounds"):
        compound_data = df[df['BindingDB MonomerID'] == monomer_id].copy()
        
        # Check minimum kinases tested
        num_kinases = compound_data['UniProt (SwissProt) Primary ID of Target Chain'].nunique()
        if num_kinases < min_kinases:
            continue
        
        # Get SMILES
        smiles = compound_data['Ligand SMILES'].iloc[0]
        if pd.isna(smiles):
            continue
        
        # Target affinity
        target_data = compound_data[
            compound_data['UniProt (SwissProt) Primary ID of Target Chain'] == target_uniprot
        ]
        
        if target_data.empty:
            continue
        
        target_pAffinity = target_data['pAffinity'].max()
        target_affinity_nM = target_data['affinity_nM'].min()
        
        # Offtarget data
        offtarget_data = compound_data[
            compound_data['UniProt (SwissProt) Primary ID of Target Chain'] != target_uniprot
        ]
        
        if len(offtarget_data) == 0:
            continue
        
        # Selectivity metrics
        median_offtarget_pAffinity = offtarget_data['pAffinity'].median()
        median_offtarget_nM = offtarget_data['affinity_nM'].median()
        
        selectivity_score = median_offtarget_nM / target_affinity_nM
        selectivity_window = target_pAffinity - median_offtarget_pAffinity
        rank = (compound_data['pAffinity'] >= target_pAffinity).sum()
        
        results.append({
            'compound_id': monomer_id,
            'smiles': smiles,
            'target_pAffinity': target_pAffinity,
            'target_affinity_nM': target_affinity_nM,
            'median_offtarget_pAffinity': median_offtarget_pAffinity,
            'median_offtarget_nM': median_offtarget_nM,
            'selectivity_score': selectivity_score,
            'selectivity_window': selectivity_window,
            'rank': rank,
            'num_kinases_tested': num_kinases
        })
    
    df_result = pd.DataFrame(results)
    print(f"✓ Calculated selectivity for {len(df_result)} compounds")
    
    return df_result

def calculate_selectivity_family(df, target_family, family_mapping, min_kinases):
    """Calculate selectivity for a kinase family"""
    print(f"\nCalculating selectivity for family {target_family}...")
    
    # Add family annotation
    df['family'] = df['UniProt (SwissProt) Primary ID of Target Chain'].map(family_mapping)
    
    # Get compounds with any target family member
    target_compounds = df[df['family'] == target_family]['BindingDB MonomerID'].unique()
    
    print(f"Compounds with {target_family} family data: {len(target_compounds):,}")
    
    results = []
    
    for monomer_id in tqdm(target_compounds, desc="Processing compounds"):
        compound_data = df[df['BindingDB MonomerID'] == monomer_id].copy()
        
        # Check minimum kinases tested
        num_kinases = compound_data['UniProt (SwissProt) Primary ID of Target Chain'].nunique()
        if num_kinases < min_kinases:
            continue
        
        # Get SMILES
        smiles = compound_data['Ligand SMILES'].iloc[0]
        if pd.isna(smiles):
            continue
        
        # Target family data (best member)
        target_data = compound_data[compound_data['family'] == target_family]
        
        if target_data.empty:
            continue
        
        # Use best (most potent) member
        target_pAffinity = target_data['pAffinity'].max()
        target_affinity_nM = target_data['affinity_nM'].min()
        
        # Offtarget data (other families)
        offtarget_data = compound_data[compound_data['family'] != target_family]
        
        if len(offtarget_data) == 0:
            continue
        
        # Selectivity metrics
        median_offtarget_pAffinity = offtarget_data['pAffinity'].median()
        median_offtarget_nM = offtarget_data['affinity_nM'].median()
        
        selectivity_score = median_offtarget_nM / target_affinity_nM
        selectivity_window = target_pAffinity - median_offtarget_pAffinity
        
        # Rank among all kinases
        rank = (compound_data['pAffinity'] >= target_pAffinity).sum()
        
        results.append({
            'compound_id': monomer_id,
            'smiles': smiles,
            'target_pAffinity': target_pAffinity,
            'target_affinity_nM': target_affinity_nM,
            'median_offtarget_pAffinity': median_offtarget_pAffinity,
            'median_offtarget_nM': median_offtarget_nM,
            'selectivity_score': selectivity_score,
            'selectivity_window': selectivity_window,
            'rank': rank,
            'num_kinases_tested': num_kinases
        })
    
    df_result = pd.DataFrame(results)
    print(f"✓ Calculated selectivity for {len(df_result)} compounds")
    
    return df_result

def main():
    parser = argparse.ArgumentParser(
        description='Calculate kinase selectivity from BindingDB'
    )
    parser.add_argument('--bindingdb', required=True,
                       help='Path to BindingDB_All.tsv')
    parser.add_argument('--output', required=True,
                       help='Output CSV file')
    parser.add_argument('--min-kinases', type=int, default=10,
                       help='Minimum kinases tested (default: 10)')
    
    # Mode selection
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--target-kinase',
                     help='Specific kinase gene name (e.g., CAMK2D)')
    mode.add_argument('--target-family',
                     help='Kinase family name (e.g., CAMK)')
    
    # Additional arguments
    parser.add_argument('--target-uniprot',
                       help='UniProt ID for specific kinase (required with --target-kinase)')
    parser.add_argument('--family-mapping',
                       help='TSV file with family mapping (required with --target-family)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.target_kinase and not args.target_uniprot:
        parser.error("--target-uniprot is required when using --target-kinase")
    
    if args.target_family and not args.family_mapping:
        parser.error("--family-mapping is required when using --target-family")
    
    print("="*70)
    print("BindingDB Selectivity Parser")
    print("="*70)
    
    # Load and process BindingDB
    df = parse_bindingdb(args.bindingdb)
    df = extract_affinity(df)
    
    # Calculate selectivity based on mode
    if args.target_kinase:
        print(f"\nMode: Specific kinase ({args.target_kinase} / {args.target_uniprot})")
        df_selectivity = calculate_selectivity_specific_kinase(
            df, args.target_uniprot, args.min_kinases
        )
    else:
        print(f"\nMode: Kinase family ({args.target_family})")
        family_mapping = load_family_mapping(args.family_mapping)
        df_selectivity = calculate_selectivity_family(
            df, args.target_family, family_mapping, args.min_kinases
        )
    
    # Save results
    df_selectivity.to_csv(args.output, index=False)
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Output file: {args.output}")
    print(f"Total compounds: {len(df_selectivity)}")
    print(f"Selectivity score range: {df_selectivity['selectivity_score'].min():.1f}x - {df_selectivity['selectivity_score'].max():.0f}x")
    print(f"Median selectivity: {df_selectivity['selectivity_score'].median():.1f}x")
    print("\n✓ Complete!")

if __name__ == '__main__':
    main()
