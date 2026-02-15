#!/usr/bin/env python3
"""
KIPP Results Analyzer
Parses KIPP JSON outputs, converts UniProt IDs to gene names,
classifies kinases by family, and calculates odds ratios.

Usage: python analyze_kipp_results.py <results_directory> <output_prefix> [--threshold 0.5]
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
import argparse
import requests
from collections import defaultdict
import time
import sys
from scipy.stats import fisher_exact

# UniProt API endpoint
UNIPROT_API = "https://rest.uniprot.org/uniprotkb/search"

def fetch_uniprot_annotations(uniprot_ids, batch_size=500):
    """
    Fetch gene names and kinase family information from UniProt API
    
    Args:
        uniprot_ids: List of UniProt IDs
        batch_size: Number of IDs to query at once
    
    Returns:
        Dictionary mapping UniProt ID to {gene_name, protein_name, family}
    """
    print(f"Fetching annotations for {len(uniprot_ids)} UniProt IDs...")
    annotations = {}
    
    # Process in batches
    for i in range(0, len(uniprot_ids), batch_size):
        batch = uniprot_ids[i:i+batch_size]
        query = " OR ".join([f"accession:{uid}" for uid in batch])
        
        params = {
            'query': query,
            'format': 'json',
            'fields': 'accession,gene_names,protein_name,cc_function,xref_pfam',
            'size': batch_size
        }
        
        try:
            response = requests.get(UNIPROT_API, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            for entry in data.get('results', []):
                uniprot_id = entry.get('primaryAccession')
                
                # Get gene name (primary)
                gene_names = entry.get('genes', [])
                gene_name = gene_names[0].get('geneName', {}).get('value', uniprot_id) if gene_names else uniprot_id
                
                # Get protein name
                protein_name = entry.get('proteinDescription', {}).get('recommendedName', {}).get('fullName', {}).get('value', 'Unknown')
                
                # Try to extract kinase family from protein name or function
                family = classify_kinase_family(protein_name, entry)
                
                annotations[uniprot_id] = {
                    'gene_name': gene_name,
                    'protein_name': protein_name,
                    'family': family
                }
            
            print(f"  Processed {min(i+batch_size, len(uniprot_ids))}/{len(uniprot_ids)}")
            time.sleep(0.5)  # Rate limiting
            
        except Exception as e:
            print(f"  Warning: Error fetching batch {i//batch_size + 1}: {e}")
            # Fill with placeholders for failed IDs
            for uid in batch:
                if uid not in annotations:
                    annotations[uid] = {
                        'gene_name': uid,
                        'protein_name': 'Unknown',
                        'family': 'Unknown'
                    }
    
    return annotations

def classify_kinase_family(protein_name, entry):
    """
    Classify kinase into major families based on naming conventions
    
    Major kinase groups:
    - TK: Tyrosine kinases
    - TKL: Tyrosine kinase-like
    - STE: Homologs of yeast Sterile 7, Sterile 11, Sterile 20 kinases
    - CK1: Casein kinase 1
    - AGC: PKA, PKG, PKC families
    - CAMK: Calcium/calmodulin-dependent kinases
    - CMGC: CDK, MAPK, GSK3, CLK families
    - Other: Atypical or other kinases
    """
    name_lower = protein_name.lower()
    
    # Tyrosine kinases
    if any(x in name_lower for x in ['tyrosine-protein kinase', 'tyrosine kinase', 'receptor tyrosine kinase', 'src', 'abl']):
        return 'TK'
    
    # CAMK family
    if any(x in name_lower for x in ['calcium/calmodulin', 'camk', 'cam kinase', 'calmodulin-dependent']):
        return 'CAMK'
    
    # CMGC family
    if any(x in name_lower for x in ['cyclin-dependent kinase', 'cdk', 'mapk', 'map kinase', 'erk', 'gsk', 'clk']):
        return 'CMGC'
    
    # AGC family
    if any(x in name_lower for x in ['protein kinase c', 'pkc', 'protein kinase a', 'pka', 'protein kinase g', 'akt', 'rsk']):
        return 'AGC'
    
    # CK1 family
    if 'casein kinase' in name_lower:
        return 'CK1'
    
    # STE family
    if any(x in name_lower for x in ['ste', 'map kinase kinase', 'mapkk', 'mek', 'map3k']):
        return 'STE'
    
    # TKL family
    if any(x in name_lower for x in ['serine/threonine-protein kinase', 'receptor serine/threonine', 'raf', 'irak']):
        # Check if it's more specific to TKL or could be other families
        if not any(x in name_lower for x in ['camk', 'mapk', 'cdk']):
            return 'TKL'
    
    # Atypical kinases
    if any(x in name_lower for x in ['atypical', 'pi3k', 'mtor', 'dnapk']):
        return 'Atypical'
    
    return 'Other'

def parse_kipp_results(results_dir):
    """
    Parse all KIPP JSON result files
    
    Returns:
        DataFrame with columns: compound_id, uniprot_id, method, probability
    """
    results_path = Path(results_dir)
    json_files = list(results_path.glob("*_KIPP_Results.json"))
    
    print(f"Found {len(json_files)} KIPP result files")
    
    data = []
    for json_file in json_files:
        compound_id = json_file.stem.replace('_KIPP_Results', '')
        
        try:
            with open(json_file, 'r') as f:
                predictions = json.load(f)
            
            for uniprot_id, (method, probability) in predictions.items():
                data.append({
                    'compound_id': compound_id,
                    'uniprot_id': uniprot_id,
                    'method': method,
                    'probability': probability
                })
        except Exception as e:
            print(f"Warning: Could not parse {json_file}: {e}")
    
    df = pd.DataFrame(data)
    print(f"Parsed {len(df)} predictions for {df['compound_id'].nunique()} compounds and {df['uniprot_id'].nunique()} kinases")
    
    return df

def calculate_odds_ratios(df, threshold=0.5):
    """
    Calculate odds ratios for kinase families
    
    For each family pair, calculates:
    - Odds of hitting family A vs family B
    - Fisher's exact test p-value
    
    Args:
        df: DataFrame with columns including 'family', 'probability'
        threshold: Probability threshold for "hit" classification
    
    Returns:
        DataFrame with odds ratios and statistics
    """
    # Create binary hit classification
    df['is_hit'] = df['probability'] >= threshold
    
    # Get hit rates by family
    family_stats = df.groupby('family').agg({
        'is_hit': ['sum', 'count', 'mean']
    }).reset_index()
    family_stats.columns = ['family', 'hits', 'total', 'hit_rate']
    family_stats['non_hits'] = family_stats['total'] - family_stats['hits']
    
    print(f"\nKinase Family Hit Rates (threshold={threshold}):")
    print(family_stats.to_string(index=False))
    
    # Calculate pairwise odds ratios
    families = family_stats['family'].tolist()
    odds_ratios = []
    
    for i, fam1 in enumerate(families):
        for fam2 in families[i+1:]:
            # Get contingency table
            fam1_data = family_stats[family_stats['family'] == fam1].iloc[0]
            fam2_data = family_stats[family_stats['family'] == fam2].iloc[0]
            
            # 2x2 contingency table:
            #           Family1  Family2
            # Hits         a        b
            # Non-hits     c        d
            a = fam1_data['hits']
            b = fam2_data['hits']
            c = fam1_data['non_hits']
            d = fam2_data['non_hits']
            
            # Calculate odds ratio
            # OR = (a/c) / (b/d) = (a*d) / (b*c)
            if b > 0 and c > 0:
                odds_ratio = (a * d) / (b * c)
            else:
                odds_ratio = float('inf') if b == 0 else 0
            
            # Fisher's exact test
            try:
                _, p_value = fisher_exact([[a, b], [c, d]])
            except:
                p_value = 1.0
            
            odds_ratios.append({
                'family_1': fam1,
                'family_2': fam2,
                'odds_ratio': odds_ratio,
                'log2_OR': np.log2(odds_ratio) if odds_ratio > 0 and odds_ratio != float('inf') else np.nan,
                'p_value': p_value,
                'family_1_hits': a,
                'family_1_total': a + c,
                'family_1_rate': fam1_data['hit_rate'],
                'family_2_hits': b,
                'family_2_total': b + d,
                'family_2_rate': fam2_data['hit_rate']
            })
    
    or_df = pd.DataFrame(odds_ratios)
    
    # Sort by odds ratio
    or_df = or_df.sort_values('odds_ratio', ascending=False)
    
    return or_df, family_stats

def main():
    parser = argparse.ArgumentParser(description='Analyze KIPP kinase prediction results')
    parser.add_argument('results_dir', help='Directory containing KIPP JSON result files')
    parser.add_argument('output_prefix', help='Prefix for output CSV files')
    parser.add_argument('--threshold', type=float, default=0.5, 
                       help='Probability threshold for hit classification (default: 0.5)')
    parser.add_argument('--skip-uniprot', action='store_true',
                       help='Skip UniProt API calls and use cached data if available')
    
    args = parser.parse_args()
    
    # Parse KIPP results
    print("="*60)
    print("Step 1: Parsing KIPP results")
    print("="*60)
    df = parse_kipp_results(args.results_dir)
    
    if df.empty:
        print("Error: No data found!")
        sys.exit(1)
    
    # Get unique UniProt IDs
    uniprot_ids = df['uniprot_id'].unique().tolist()
    
    # Fetch annotations from UniProt
    print("\n" + "="*60)
    print("Step 2: Fetching UniProt annotations")
    print("="*60)
    
    cache_file = f"{args.output_prefix}_uniprot_cache.json"
    
    if args.skip_uniprot and Path(cache_file).exists():
        print(f"Loading cached annotations from {cache_file}")
        with open(cache_file, 'r') as f:
            annotations = json.load(f)
    else:
        annotations = fetch_uniprot_annotations(uniprot_ids)
        # Save cache
        with open(cache_file, 'w') as f:
            json.dump(annotations, f, indent=2)
        print(f"Saved annotations cache to {cache_file}")
    
    # Add annotations to dataframe
    df['gene_name'] = df['uniprot_id'].map(lambda x: annotations.get(x, {}).get('gene_name', x))
    df['protein_name'] = df['uniprot_id'].map(lambda x: annotations.get(x, {}).get('protein_name', 'Unknown'))
    df['family'] = df['uniprot_id'].map(lambda x: annotations.get(x, {}).get('family', 'Unknown'))
    
    # Save full results
    print("\n" + "="*60)
    print("Step 3: Saving summary table")
    print("="*60)
    
    output_file = f"{args.output_prefix}_all_predictions.csv"
    df_sorted = df.sort_values(['compound_id', 'probability'], ascending=[True, False])
    df_sorted.to_csv(output_file, index=False)
    print(f"Saved full predictions to: {output_file}")
    
    # Calculate odds ratios
    print("\n" + "="*60)
    print("Step 4: Calculating kinase family odds ratios")
    print("="*60)
    
    or_df, family_stats = calculate_odds_ratios(df, threshold=args.threshold)
    
    # Save odds ratios
    or_file = f"{args.output_prefix}_odds_ratios.csv"
    or_df.to_csv(or_file, index=False)
    print(f"\nSaved odds ratios to: {or_file}")
    
    # Save family statistics
    stats_file = f"{args.output_prefix}_family_stats.csv"
    family_stats.to_csv(stats_file, index=False)
    print(f"Saved family statistics to: {stats_file}")
    
    # Create pivot table for easy viewing
    print("\n" + "="*60)
    print("Step 5: Creating pivot tables")
    print("="*60)
    
    pivot_df = df.pivot_table(
        index=['compound_id'],
        columns=['gene_name'],
        values='probability',
        aggfunc='first'
    )
    pivot_file = f"{args.output_prefix}_pivot_table.csv"
    pivot_df.to_csv(pivot_file)
    print(f"Saved pivot table (compounds x kinases) to: {pivot_file}")
    
    # Summary statistics
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    print(f"Total compounds: {df['compound_id'].nunique()}")
    print(f"Total kinases: {df['uniprot_id'].nunique()}")
    print(f"Total predictions: {len(df)}")
    print(f"\nProbability distribution:")
    print(df['probability'].describe())
    
    print(f"\nTop 10 most frequently hit kinases (probability > {args.threshold}):")
    hits = df[df['probability'] > args.threshold].groupby('gene_name').size().sort_values(ascending=False)
    print(hits.head(10))
    
    print("\n" + "="*60)
    print("Analysis complete!")
    print("="*60)
    print(f"\nOutput files:")
    print(f"  - {output_file}")
    print(f"  - {or_file}")
    print(f"  - {stats_file}")
    print(f"  - {pivot_file}")
    print(f"  - {cache_file}")

if __name__ == '__main__':
    main()
