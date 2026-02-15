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

def load_kinase_family_mapping(mapping_file):
    """
    Load kinase family mapping from TSV file
    
    Args:
        mapping_file: Path to TSV file with columns: Entry, Gene Names (primary), Protein names, Family
    
    Returns:
        Dictionary mapping UniProt ID to {gene_name, protein_name, family}
    """
    print(f"Loading kinase family mapping from {mapping_file}...")
    
    try:
        df = pd.read_csv(mapping_file, sep='\t')
        
        # Check required columns
        required_cols = ['Entry', 'Gene Names (primary)', 'Family']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"ERROR: Missing required columns: {missing_cols}")
            print(f"Available columns: {list(df.columns)}")
            sys.exit(1)
        
        annotations = {}
        for _, row in df.iterrows():
            uniprot_id = row['Entry']
            annotations[uniprot_id] = {
                'gene_name': row['Gene Names (primary)'],
                'protein_name': row.get('Protein names', 'Unknown'),
                'family': row['Family']
            }
        
        print(f"Loaded {len(annotations)} kinase annotations")
        return annotations
        
    except Exception as e:
        print(f"ERROR: Could not load mapping file: {e}")
        sys.exit(1)

def calculate_target_kinase_selectivity(df, target_uniprot, threshold=0.5):
    """
    Calculate selectivity for a specific kinase vs all others

    Args:
        df: DataFrame with predictions
        target_uniprot: UniProt ID of specific kinase (e.g., 'Q13554')
        threshold: Probability threshold for hits

    Returns:
        DataFrame with compounds ranked by kinase selectivity
    """
    df['is_hit'] = df['probability'] >= threshold

    results = []

    for compound_id in df['compound_id'].unique():
        compound_df = df[df['compound_id'] == compound_id]

        # Target kinase stats
        target_df = compound_df[compound_df['uniprot_id'] == target_uniprot]

        if target_df.empty:
            continue

        target_score = target_df.iloc[0]['probability']
        target_is_hit = target_score >= threshold

        # All other kinases
        other_df = compound_df[compound_df['uniprot_id'] != target_uniprot]

        if len(other_df) == 0:
            continue

        median_other = other_df['probability'].median()
        other_hits = other_df['is_hit'].sum()

        # Selectivity metrics
        selectivity_score = target_score / median_other if median_other > 0 else 0
        selectivity_window = target_score - median_other
        rank = (compound_df['probability'] >= target_score).sum()

        # Odds ratio
        target_hits = 1 if target_is_hit else 0
        target_non_hits = 1 - target_hits
        other_non_hits = len(other_df) - other_hits

        if other_hits > 0 and target_non_hits > 0:
            odds_ratio = (target_hits * other_non_hits) / (other_hits * target_non_hits)
        else:
            odds_ratio = float('inf') if other_hits == 0 else 0

        # Fisher's exact test
        from scipy.stats import fisher_exact
        try:
            _, p_value = fisher_exact([[target_hits, other_hits],
                                      [target_non_hits, other_non_hits]])
        except:
            p_value = 1.0

        results.append({
            'compound_id': compound_id,
            'target_uniprot': target_uniprot,
            'target_score': target_score,
            'median_other': median_other,
            'selectivity_score': selectivity_score,
            'selectivity_window': selectivity_window,
            'rank': rank,
            'odds_ratio': odds_ratio,
            'log2_OR': np.log2(odds_ratio) if odds_ratio > 0 and odds_ratio != float('inf') else np.nan,
            'p_value': p_value,
            'target_is_hit': target_is_hit,
            'other_hits': other_hits,
            'other_total': len(other_df)
        })

    result_df = pd.DataFrame(results)
    result_df = result_df.sort_values('selectivity_score', ascending=False)

    return result_df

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
    
    # Get list of families
    families = family_stats['family'].tolist()

    # Check if we have enough families for pairwise comparison
    if len(families) < 2:
        print(f"\nWARNING: Only {len(families)} kinase family detected.")
        print("Cannot calculate pairwise odds ratios with fewer than 2 families.")
        print("This likely means UniProt annotations failed.")
        print("\nReturning empty odds ratios dataframe.")
        
        or_df = pd.DataFrame(columns=[
            'family_1', 'family_2', 'odds_ratio', 'log2_OR', 'p_value',
            'family_1_hits', 'family_1_total', 'family_1_rate',
            'family_2_hits', 'family_2_total', 'family_2_rate'
        ])
        return or_df, family_stats
    
# Calculate pairwise odds ratios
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

def calculate_per_compound_odds_ratios(df, threshold=0.5):
    """
    Calculate odds ratios for each individual compound
    Shows which compounds are most selective for specific kinase families
    """
    # Create binary hit classification
    df['is_hit'] = df['probability'] >= threshold

    results = []

    # Process each compound
    for compound_id in df['compound_id'].unique():
        compound_df = df[df['compound_id'] == compound_id]

        # Get hit rates by family for this compound
        family_stats = compound_df.groupby('family').agg({
            'is_hit': ['sum', 'count']
        }).reset_index()
        family_stats.columns = ['family', 'hits', 'total']
        family_stats['non_hits'] = family_stats['total'] - family_stats['hits']

        families = family_stats['family'].tolist()

        # Calculate pairwise odds ratios
        for i, fam1 in enumerate(families):
            for fam2 in families[i+1:]:
                fam1_data = family_stats[family_stats['family'] == fam1].iloc[0]
                fam2_data = family_stats[family_stats['family'] == fam2].iloc[0]

                a = fam1_data['hits']
                b = fam2_data['hits']
                c = fam1_data['non_hits']
                d = fam2_data['non_hits']

                # Calculate odds ratio
                if b > 0 and c > 0:
                    odds_ratio = (a * d) / (b * c)
                else:
                    odds_ratio = float('inf') if b == 0 else 0

                # Fisher's exact test
                try:
                    _, p_value = fisher_exact([[a, b], [c, d]])
                except:
                    p_value = 1.0

                results.append({
                    'compound_id': compound_id,
                    'family_1': fam1,
                    'family_2': fam2,
                    'odds_ratio': odds_ratio,
                    'log2_OR': np.log2(odds_ratio) if odds_ratio > 0 and odds_ratio != float('inf') else np.nan,
                    'p_value': p_value,
                    'family_1_hits': a,
                    'family_1_total': a + c,
                    'family_2_hits': b,
                    'family_2_total': b + d
                })

    return pd.DataFrame(results)

def calculate_target_family_selectivity(df, target_family='CAMK', threshold=0.5):
    """
    Calculate selectivity for a target family vs all other families combined
    Returns compounds ranked by their selectivity for the target family

    Args:
        df: DataFrame with predictions
        target_family: Family to calculate selectivity for (default: CAMK)
        threshold: Probability threshold for hits

    Returns:
        DataFrame with compounds ranked by target family selectivity
    """
    df['is_hit'] = df['probability'] >= threshold

    results = []

    for compound_id in df['compound_id'].unique():
        compound_df = df[df['compound_id'] == compound_id]

        # Target family stats
        target_df = compound_df[compound_df['family'] == target_family]
        target_hits = target_df['is_hit'].sum()
        target_total = len(target_df)
        target_non_hits = target_total - target_hits

        # All other families combined
        other_df = compound_df[compound_df['family'] != target_family]
        other_hits = other_df['is_hit'].sum()
        other_total = len(other_df)
        other_non_hits = other_total - other_hits

        # Calculate odds ratio: CAMK vs Others
        if other_hits > 0 and target_non_hits > 0:
            odds_ratio = (target_hits * other_non_hits) / (other_hits * target_non_hits)
        else:
            odds_ratio = float('inf') if other_hits == 0 else 0

        # Fisher's exact test
        try:
            _, p_value = fisher_exact([[target_hits, other_hits],
                                      [target_non_hits, other_non_hits]])
        except:
            p_value = 1.0

        # Selectivity metrics
        target_hit_rate = target_hits / target_total if target_total > 0 else 0
        other_hit_rate = other_hits / other_total if other_total > 0 else 0
        selectivity_index = target_hit_rate - other_hit_rate

        results.append({
            'compound_id': compound_id,
            'target_family': target_family,
            'odds_ratio': odds_ratio,
            'log2_OR': np.log2(odds_ratio) if odds_ratio > 0 and odds_ratio != float('inf') else np.nan,
            'p_value': p_value,
            'target_hits': target_hits,
            'target_total': target_total,
            'target_hit_rate': target_hit_rate,
            'other_hits': other_hits,
            'other_total': other_total,
            'other_hit_rate': other_hit_rate,
            'selectivity_index': selectivity_index
        })

    result_df = pd.DataFrame(results)
    result_df = result_df.sort_values('odds_ratio', ascending=False)

    return result_df
#########################################################
#########################################################

def main():
    parser = argparse.ArgumentParser(description='Analyze KIPP kinase prediction results')
    parser.add_argument("-i", '--results_dir', help='Directory containing KIPP JSON result files')
    parser.add_argument("-o", '--output_prefix', help='Prefix for output CSV files')
    parser.add_argument('--mapping_file', dest='mapping_file', default=None, help='TSV file with UniProt ID to kinase family mapping')
    parser.add_argument('--threshold', type=float, default=0.5, 
                       help='Probability threshold for hit classification (default: 0.5)')
    parser.add_argument('--target-family', dest='target_family', default=None, help='Kinase family to calculate selectivity for (e.g. CAMK)')
    parser.add_argument('--target-kinase', dest='target_kinase', default=None, help='Specific kinase UniProt ID (e.g., Q13554 for CAMK2D).')

    args = parser.parse_args()
    
    #If no mapping file provided, use default in same directory
    if args.mapping_file is None:
        script_dir = Path(__file__).parent
        args.mapping_file = script_dir / "kinase_family.tsv"
        print(f"Using default mapping file: {args.mapping_file}")

    # Parse KIPP results
    print("="*60)
    print("Step 1: Parsing KIPP results")
    print("="*60)
    
    df = parse_kipp_results(args.results_dir)
    
    if df.empty:
        print("Error: No data found!")
        sys.exit(1)
    
    # Load annotations from mapping file
    print("\n" + "="*60)
    print("Step 2: Loading kinase family mapping")
    print("="*60)
    
    annotations = load_kinase_family_mapping(args.mapping_file)
    
    # Add annotations to dataframe
    df['gene_name'] = df['uniprot_id'].map(lambda x: annotations.get(x, {}).get('gene_name', x))
    df['family'] = df['uniprot_id'].map(lambda x: annotations.get(x, {}).get('family', 'Unknown'))
    
    # Save full results
    print("\n" + "="*60)
    print("Step 3: Saving summary table")
    print("="*60)
   
   #COMMENTED OUT FOR LARGE FILES 
   # output_file = f"{args.output_prefix}_all_predictions.csv"
   # df_sorted = df.sort_values(['compound_id', 'probability'], ascending=[True, False])
   # df_sorted.to_csv(output_file, index=False)
   # print(f"Saved full predictions to: {output_file}")
    
    # Calculate odds ratios
    print("\n" + "="*60)
    print("Step 4: Calculating kinase family odds ratios")
    print("="*60)
    
    or_df, family_stats = calculate_odds_ratios(df, threshold=args.threshold)
    
    print("\n" + "="*60)
    print("Step 5: Calculating per-compound odds ratio")
    print("="*60)
    #COMMENTED OUT FOR LARGE DATASET
    #per_compound_or = calculate_per_compound_odds_ratios(df, threshold=args.threshold)

    #if not per_compound_or.empty:
        # Save per-compound odds ratio
    #    per_compound_file = f"{args.output_prefix}_per_compound_odds_ratios.csv"
    #    per_compound_or_sorted = per_compound_or.sort_values(['family_1', 'family_2', 'odds_ratio'], ascending=[True, True, False])
    #    per_compound_or_sorted.to_csv(per_compound_file, index=False)
    #    print(f"Saved per-compound odds ratio to :{per_compound_file}")

        # Print top compoudns for each family
     #   print("\nTop selective compounds (OR > 3, p < 0.05):")
     #   significant = per_compound_or[(per_compound_or['odds_ratio'] > 3) & (per_compound_or['p_value'] < 0.05)]
     #   if not significant.empty:
     #       for (fam1, fam2), group in significant.groupby(['family_1', 'family_2']):
     #           top = group.nlargest(3, 'odds_ratio')
     #           print(f"\n{fam1} vs {fam2}:")
     #           for _, row in top.iterrows():
     #               print(f"   {row['compound_id']}: OR={row['odds_ratio']:.2f}, p={row['p_value']:.4f}")

    # Save odds ratios only if we have results
   # if not or_df.empty:
   #     or_file = f"{args.output_prefix}_odds_ratios.csv"
   #     or_df.to_csv(or_file, index=False)
   #     print(f"\nSaved odds ratios to: {or_file}")
   # else:
   #     print(f"\nNo odds ratios to save (need at least 2 kinase families)")
    
    # Save family statistics
   # stats_file = f"{args.output_prefix}_family_stats.csv"
   # family_stats.to_csv(stats_file, index=False)
   # print(f"Saved family statistics to: {stats_file}")
    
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
    

    # Calculate target selectivity
    print("\n" + "="*70)
    print("Step 6: Calculating selectivity")
    print("="*70)

    output_files = []

    # Check if at least one target is specified
    if not args.target_family and not args.target_kinase:
        print("WARNING: No target specified. Use --target-family and/or --target-kinase")
        print("Skipping selectivity analysis.")
    else:
        # Family-level selectivity
        if args.target_family:
            print(f"\n>>> Calculating {args.target_family} family selectivity...")

            # Check if family exists
            available_families = df['family'].unique()
            if args.target_family not in available_families:
                print(f"WARNING: Family '{args.target_family}' not found!")
                print(f"Available families: {', '.join(sorted(available_families))}")
            else:
                family_selectivity = calculate_target_family_selectivity(
                    df,
                    target_family=args.target_family,
                    threshold=args.threshold
                )

                if not family_selectivity.empty:
                    family_file = f"{args.output_prefix}_{args.target_family}_family_selectivity.csv"
                    family_selectivity.to_csv(family_file, index=False)
                    output_files.append(family_file)
                    print(f"✓ Saved {args.target_family} family selectivity: {family_file}")

                    # Print top 10
                    print(f"\nTop 10 most {args.target_family}-selective compounds:")
                    top10 = family_selectivity.head(10)
                    for idx, row in top10.iterrows():
                        print(f"  {idx+1:2d}. {row['compound_id']:20s} "
                            f"score={row['selectivity_score']:6.2f}, "
                            f"window={row['selectivity_window']:5.2f}")

        # Kinase-specific selectivity
        if args.target_kinase:
            print(f"\n>>> Calculating {args.target_kinase} kinase-specific selectivity...")

            # Check if kinase exists in data
            if args.target_kinase not in df['uniprot_id'].values:
                print(f"WARNING: Kinase '{args.target_kinase}' not found in predictions!")
                print(f"Available kinases: {df['uniprot_id'].nunique()} total")
            else:
                kinase_selectivity = calculate_target_kinase_selectivity(
                    df,
                    target_uniprot=args.target_kinase,
                    threshold=args.threshold
                )

                if not kinase_selectivity.empty:
                    kinase_file = f"{args.output_prefix}_{args.target_kinase}_kinase_selectivity.csv"
                    kinase_selectivity.to_csv(kinase_file, index=False)
                    output_files.append(kinase_file)
                    print(f"✓ Saved {args.target_kinase} kinase selectivity: {kinase_file}")

                    # Print top 10
                    print(f"\nTop 10 most {args.target_kinase}-selective compounds:")
                    top10 = kinase_selectivity.head(10)
                    for idx, row in top10.iterrows():
                        print(f"  {idx+1:2d}. {row['compound_id']:20s} "
                            f"score={row['selectivity_score']:6.2f}, "
                            f"window={row['selectivity_window']:5.2f}, "
                            f"rank={row['rank']:3d}")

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
    print(f"   - {pivot_file}")
    for sel_file in output_files:
        print(f"  - {sel_file}")


if __name__ == '__main__':
    main()

