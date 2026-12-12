#!/usr/bin/env python3
"""
KIPP Results Analyzer
Parses KIPP JSON outputs, converts UniProt IDs to gene names,
classifies kinases by family, and calculates selectivity.

Usage:
  python analyze_kipp_results.py -i <results_dir> -o <output_prefix> [options]

Options:
  --mapping_file   TSV file with UniProt ID to kinase family mapping
  --threshold      Probability threshold for family-level odds ratios (default: 0.7)
  --p-value        p-value cutoff for Mann-Whitney selectivity filter (default: 0.05)
  --target-family  Kinase family to calculate selectivity for (e.g. CAMK)
  --target-kinase  Specific kinase UniProt ID (e.g., Q13554 for CAMK2D)

Notes:
  --target-family and --target-kinase can be used together or separately.

  Selectivity is calculated using Mann-Whitney U test on raw continuous
  probabilities (no threshold). This means a compound with CAMK2D=0.85
  and all other kinases near 0.0 scores highly even without a cutoff,
  because those zeros ARE meaningful signal.

  To compare two specific kinases (e.g. CAMK2D vs CAMK2A), run the script
  twice with each UniProt ID and compare the resulting selectivity CSVs,
  or inspect the pivot table directly.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
import argparse
import sys
from scipy.stats import fisher_exact, mannwhitneyu


# =============================================================================
# Data loading
# =============================================================================

def load_kinase_family_mapping(mapping_file):
    """
    Load kinase family mapping from TSV file.

    Args:
        mapping_file: Path to TSV file with columns:
                      Entry, Gene Names (primary), Protein names, Family

    Returns:
        Dictionary mapping UniProt ID to {gene_name, protein_name, family}
    """
    print(f"Loading kinase family mapping from {mapping_file}...")

    try:
        df = pd.read_csv(mapping_file, sep='\t')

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


def parse_kipp_results(results_dir):
    """
    Parse all KIPP JSON result files.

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
    print(f"Parsed {len(df)} predictions for "
          f"{df['compound_id'].nunique()} compounds and "
          f"{df['uniprot_id'].nunique()} kinases")

    return df


# =============================================================================
# Family classification (fallback only — mapping file takes precedence)
# =============================================================================

def classify_kinase_family(protein_name, entry):
    """
    Classify kinase into major families based on naming conventions.
    Only used if family is not already in the mapping file.
    """
    name_lower = protein_name.lower()

    if any(x in name_lower for x in ['tyrosine-protein kinase', 'tyrosine kinase',
                                       'receptor tyrosine kinase', 'src', 'abl']):
        return 'TK'
    if any(x in name_lower for x in ['calcium/calmodulin', 'camk', 'cam kinase',
                                       'calmodulin-dependent']):
        return 'CAMK'
    if any(x in name_lower for x in ['cyclin-dependent kinase', 'cdk', 'mapk',
                                       'map kinase', 'erk', 'gsk', 'clk']):
        return 'CMGC'
    if any(x in name_lower for x in ['protein kinase c', 'pkc', 'protein kinase a',
                                       'pka', 'protein kinase g', 'akt', 'rsk']):
        return 'AGC'
    if 'casein kinase' in name_lower:
        return 'CK1'
    if any(x in name_lower for x in ['ste', 'map kinase kinase', 'mapkk', 'mek', 'map3k']):
        return 'STE'
    if any(x in name_lower for x in ['serine/threonine-protein kinase',
                                       'receptor serine/threonine', 'raf', 'irak']):
        if not any(x in name_lower for x in ['camk', 'mapk', 'cdk']):
            return 'TKL'
    if any(x in name_lower for x in ['atypical', 'pi3k', 'mtor', 'dnapk']):
        return 'Atypical'

    return 'Other'


# =============================================================================
# Odds ratios (family-level overview, threshold-based)
# =============================================================================

def calculate_odds_ratios(df, threshold=0.7):
    """
    Calculate pairwise odds ratios between kinase families across all compounds.
    Uses a probability threshold to classify hits (appropriate for this overview).

    Args:
        df: DataFrame with columns including 'family', 'probability'
        threshold: Probability threshold for hit classification (default: 0.7)

    Returns:
        (or_df, family_stats) tuple
    """
    df = df.copy()
    df['is_hit'] = df['probability'] >= threshold

    family_stats = df.groupby('family').agg(
        hits=('is_hit', 'sum'),
        total=('is_hit', 'count'),
        hit_rate=('is_hit', 'mean')
    ).reset_index()
    family_stats['non_hits'] = family_stats['total'] - family_stats['hits']

    print(f"\nKinase Family Hit Rates (threshold={threshold}):")
    print(family_stats.to_string(index=False))

    families = family_stats['family'].tolist()

    if len(families) < 2:
        print(f"\nWARNING: Only {len(families)} kinase family detected. "
              "Cannot calculate pairwise odds ratios.")
        return pd.DataFrame(), family_stats

    odds_ratios = []
    for i, fam1 in enumerate(families):
        for fam2 in families[i+1:]:
            fam1_data = family_stats[family_stats['family'] == fam1].iloc[0]
            fam2_data = family_stats[family_stats['family'] == fam2].iloc[0]

            a = fam1_data['hits']
            b = fam2_data['hits']
            c = fam1_data['non_hits']
            d = fam2_data['non_hits']

            if b > 0 and c > 0:
                odds_ratio = (a * d) / (b * c)
            else:
                odds_ratio = float('inf') if b == 0 else 0

            try:
                _, p_value = fisher_exact([[a, b], [c, d]])
            except Exception:
                p_value = 1.0

            odds_ratios.append({
                'family_1': fam1,
                'family_2': fam2,
                'odds_ratio': odds_ratio,
                'log2_OR': np.log2(odds_ratio) if 0 < odds_ratio < float('inf') else np.nan,
                'p_value': p_value,
                'family_1_hits': a,
                'family_1_total': a + c,
                'family_1_rate': fam1_data['hit_rate'],
                'family_2_hits': b,
                'family_2_total': b + d,
                'family_2_rate': fam2_data['hit_rate']
            })

    or_df = pd.DataFrame(odds_ratios).sort_values('odds_ratio', ascending=False)
    return or_df, family_stats


# =============================================================================
# Selectivity: family vs all others (Mann-Whitney, continuous probabilities)
# =============================================================================

def calculate_target_family_selectivity(df, target_family='CAMK', p_value_cutoff=0.05):
    """
    Calculate selectivity for a target kinase family vs all other families combined.

    Uses raw continuous probabilities — no threshold. Zeros from non-target
    kinases are treated as meaningful signal (no inhibition), not missing data.
    Mann-Whitney U test assesses whether the target family distribution is
    significantly higher than the background distribution per compound.

    Args:
        df: DataFrame with predictions
        target_family: Kinase family to test (e.g. 'CAMK')
        p_value_cutoff: p-value cutoff for flagging significant hits (default: 0.05)

    Returns:
        DataFrame with compounds ranked by selectivity score
    """
    results = []

    for compound_id in df['compound_id'].unique():
        compound_df = df[df['compound_id'] == compound_id]

        target_scores = compound_df[compound_df['family'] == target_family]['probability'].values
        other_scores  = compound_df[compound_df['family'] != target_family]['probability'].values

        if len(target_scores) == 0 or len(other_scores) == 0:
            continue

        target_mean   = np.mean(target_scores)
        target_median = np.median(target_scores)
        other_mean    = np.mean(other_scores)
        other_median  = np.median(other_scores)

        selectivity_score  = target_mean / other_mean if other_mean > 0 else target_mean * 100
        selectivity_window = target_mean - other_mean

        try:
            stat, p_value = mannwhitneyu(target_scores, other_scores, alternative='greater')
        except Exception:
            stat, p_value = np.nan, 1.0

        results.append({
            'compound_id':        compound_id,
            'target_family':      target_family,
            'target_mean_prob':   target_mean,
            'target_median_prob': target_median,
            'other_mean_prob':    other_mean,
            'other_median_prob':  other_median,
            'selectivity_score':  selectivity_score,
            'selectivity_window': selectivity_window,
            'mw_statistic':       stat,
            'p_value':            p_value,
            'significant':        p_value < p_value_cutoff,
            'target_n_kinases':   len(target_scores),
            'other_n_kinases':    len(other_scores)
        })

    result_df = pd.DataFrame(results).sort_values('selectivity_score', ascending=False)

    n_sig = result_df['significant'].sum()
    print(f"  {n_sig}/{len(result_df)} compounds show significant {target_family} "
          f"selectivity (p < {p_value_cutoff})")

    return result_df


# =============================================================================
# Selectivity: specific kinase vs all others (Mann-Whitney, continuous)
# =============================================================================

def calculate_target_kinase_selectivity(df, target_uniprot, p_value_cutoff=0.05):
    """
    Calculate selectivity for a specific kinase vs all other kinases.

    Uses raw continuous probabilities — no threshold. The target kinase's
    score is compared against the full distribution of all other kinase scores
    per compound using Mann-Whitney U test.

    To compare two specific kinases (e.g. CAMK2D vs CAMK2A), run the script
    twice with each UniProt ID. The resulting selectivity scores and p-values
    directly reflect how selective each compound is for that kinase vs the
    kinome background. You can then filter for compounds that are significant
    for one but not the other.

    Args:
        df: DataFrame with predictions
        target_uniprot: UniProt ID of the target kinase (e.g., 'Q13554' for CAMK2D)
        p_value_cutoff: p-value cutoff for flagging significant hits (default: 0.05)

    Returns:
        DataFrame with compounds ranked by selectivity score
    """
    results = []

    for compound_id in df['compound_id'].unique():
        compound_df = df[df['compound_id'] == compound_id]

        target_df = compound_df[compound_df['uniprot_id'] == target_uniprot]
        if target_df.empty:
            continue

        target_score = target_df.iloc[0]['probability']
        other_scores = compound_df[compound_df['uniprot_id'] != target_uniprot]['probability'].values

        if len(other_scores) == 0:
            continue

        median_other = np.median(other_scores)
        mean_other   = np.mean(other_scores)

        # Rank: how many kinases score >= target (1 = most selective)
        rank = int((compound_df['probability'] >= target_score).sum())

        selectivity_score  = target_score / median_other if median_other > 0 else target_score * 100
        selectivity_window = target_score - median_other

        try:
            stat, p_value = mannwhitneyu([target_score], other_scores, alternative='greater')
        except Exception:
            stat, p_value = np.nan, 1.0

        results.append({
            'compound_id':        compound_id,
            'target_uniprot':     target_uniprot,
            'target_score':       target_score,
            'median_other':       median_other,
            'mean_other':         mean_other,
            'selectivity_score':  selectivity_score,
            'selectivity_window': selectivity_window,
            'rank':               rank,
            'mw_statistic':       stat,
            'p_value':            p_value,
            'significant':        p_value < p_value_cutoff,
            'other_total':        len(other_scores)
        })

    result_df = pd.DataFrame(results).sort_values('selectivity_score', ascending=False)

    n_sig = result_df['significant'].sum()
    print(f"  {n_sig}/{len(result_df)} compounds show significant selectivity "
          f"for {target_uniprot} (p < {p_value_cutoff})")

    return result_df


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Analyze KIPP kinase prediction results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Family-level selectivity only
  python analyze_kipp_results.py -i results/ -o output/camk --target-family CAMK

  # Kinase-specific selectivity only (e.g. CAMK2D)
  python analyze_kipp_results.py -i results/ -o output/camk2d --target-kinase Q13554

  # Both together
  python analyze_kipp_results.py -i results/ -o output/both \\
      --target-family CAMK --target-kinase Q13554

  # Compare CAMK2D vs CAMK2A: run twice, then compare the output CSVs
  python analyze_kipp_results.py -i results/ -o output/camk2d --target-kinase Q13554
  python analyze_kipp_results.py -i results/ -o output/camk2a --target-kinase Q9UQM7
        """
    )
    parser.add_argument("-i", '--results_dir',
                        required=True,
                        help='Directory containing KIPP JSON result files')
    parser.add_argument("-o", '--output_prefix',
                        required=True,
                        help='Prefix for output CSV files')
    parser.add_argument('--mapping_file',
                        default=None,
                        help='TSV file with UniProt ID to kinase family mapping '
                             '(default: kinase_family.tsv in script directory)')
    parser.add_argument('--threshold',
                        type=float, default=0.7,
                        help='Probability threshold used ONLY for the family-level '
                             'odds ratio overview (default: 0.7). Does NOT affect '
                             'selectivity calculations.')
    parser.add_argument('--p-value', dest='p_value_cutoff',
                        type=float, default=0.05,
                        help='Mann-Whitney p-value cutoff for selectivity analysis '
                             '(default: 0.05)')
    parser.add_argument('--target-family', dest='target_family',
                        default=None,
                        help='Kinase family to calculate selectivity for (e.g. CAMK)')
    parser.add_argument('--target-kinase', dest='target_kinase',
                        default=None,
                        help='Specific kinase UniProt ID (e.g., Q13554 for CAMK2D). '
                             'Run twice with different IDs to compare two kinases.')

    args = parser.parse_args()

    # Default mapping file
    if args.mapping_file is None:
        script_dir = Path(__file__).parent
        args.mapping_file = script_dir / "kinase_family.tsv"
        print(f"Using default mapping file: {args.mapping_file}")

    # ------------------------------------------------------------------
    # Step 1: Parse KIPP results
    # ------------------------------------------------------------------
    print("=" * 60)
    print("Step 1: Parsing KIPP results")
    print("=" * 60)

    df = parse_kipp_results(args.results_dir)

    if df.empty:
        print("Error: No data found!")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Step 2: Load kinase family annotations
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Step 2: Loading kinase family mapping")
    print("=" * 60)

    annotations = load_kinase_family_mapping(args.mapping_file)

    df['gene_name'] = df['uniprot_id'].map(
        lambda x: annotations.get(x, {}).get('gene_name', x))
    df['family'] = df['uniprot_id'].map(
        lambda x: annotations.get(x, {}).get('family', 'Unknown'))

    # ------------------------------------------------------------------
    # Step 3: Family-level odds ratios (threshold-based overview)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Step 3: Calculating kinase family odds ratios")
    print(f"        (threshold={args.threshold} for hit classification)")
    print("=" * 60)

    or_df, family_stats = calculate_odds_ratios(df, threshold=args.threshold)

    # ------------------------------------------------------------------
    # Step 4: Pivot table (compound x kinase probability matrix)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Step 4: Creating pivot table")
    print("=" * 60)

    pivot_df = df.pivot_table(
        index='compound_id',
        columns='gene_name',
        values='probability',
        aggfunc='first'
    )
    pivot_file = f"{args.output_prefix}_pivot_table.csv"
    pivot_df.to_csv(pivot_file)
    print(f"Saved pivot table (compounds x kinases) to: {pivot_file}")

    # ------------------------------------------------------------------
    # Step 5: Selectivity analysis (Mann-Whitney, continuous probabilities)
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Step 5: Calculating selectivity")
    print("        (Mann-Whitney U test on raw probabilities — no threshold)")
    print(f"        p-value cutoff: {args.p_value_cutoff}")
    print("=" * 70)

    output_files = [pivot_file]

    if not args.target_family and not args.target_kinase:
        print("WARNING: No target specified.")
        print("  Use --target-family (e.g. CAMK) and/or --target-kinase (e.g. Q13554)")
        print("  Skipping selectivity analysis.")
    else:
        # --- Family-level selectivity ---
        if args.target_family:
            print(f"\n>>> {args.target_family} family selectivity vs all other families...")

            available_families = df['family'].unique()
            if args.target_family not in available_families:
                print(f"WARNING: Family '{args.target_family}' not found!")
                print(f"Available families: {', '.join(sorted(available_families))}")
            else:
                family_sel = calculate_target_family_selectivity(
                    df,
                    target_family=args.target_family,
                    p_value_cutoff=args.p_value_cutoff
                )

                if not family_sel.empty:
                    family_file = f"{args.output_prefix}_{args.target_family}_family_selectivity.csv"
                    family_sel.to_csv(family_file, index=False)
                    output_files.append(family_file)
                    print(f"✓ Saved: {family_file}")

                    sig = family_sel[family_sel['significant']]
                    print(f"\nTop 10 most {args.target_family}-selective compounds "
                          f"(p < {args.p_value_cutoff}):")
                    for i, (_, row) in enumerate(sig.head(10).iterrows(), 1):
                        print(f"  {i:2d}. {row['compound_id']:20s}  "
                              f"score={row['selectivity_score']:6.2f}  "
                              f"window={row['selectivity_window']:+.3f}  "
                              f"p={row['p_value']:.4f}")

        # --- Kinase-specific selectivity ---
        if args.target_kinase:
            gene_label = annotations.get(args.target_kinase, {}).get(
                'gene_name', args.target_kinase)
            print(f"\n>>> {gene_label} ({args.target_kinase}) selectivity vs all other kinases...")

            if args.target_kinase not in df['uniprot_id'].values:
                print(f"WARNING: Kinase '{args.target_kinase}' not found in predictions!")
                print(f"  Total kinases in data: {df['uniprot_id'].nunique()}")
            else:
                kinase_sel = calculate_target_kinase_selectivity(
                    df,
                    target_uniprot=args.target_kinase,
                    p_value_cutoff=args.p_value_cutoff
                )

                if not kinase_sel.empty:
                    kinase_file = f"{args.output_prefix}_{args.target_kinase}_kinase_selectivity.csv"
                    kinase_sel.to_csv(kinase_file, index=False)
                    output_files.append(kinase_file)
                    print(f"✓ Saved: {kinase_file}")

                    sig = kinase_sel[kinase_sel['significant']]
                    print(f"\nTop 10 most {gene_label}-selective compounds "
                          f"(p < {args.p_value_cutoff}):")
                    for i, (_, row) in enumerate(sig.head(10).iterrows(), 1):
                        print(f"  {i:2d}. {row['compound_id']:20s}  "
                              f"score={row['selectivity_score']:6.2f}  "
                              f"window={row['selectivity_window']:+.3f}  "
                              f"rank={row['rank']:3d}  "
                              f"p={row['p_value']:.4f}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)
    print(f"Total compounds:   {df['compound_id'].nunique()}")
    print(f"Total kinases:     {df['uniprot_id'].nunique()}")
    print(f"Total predictions: {len(df)}")
    print(f"\nProbability distribution:")
    print(df['probability'].describe())

    print(f"\nTop 10 most frequently hit kinases (probability > {args.threshold}):")
    hits = (df[df['probability'] > args.threshold]
            .groupby('gene_name').size()
            .sort_values(ascending=False))
    print(hits.head(10))

    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)
    print("\nOutput files:")
    for f in output_files:
        print(f"  - {f}")


if __name__ == '__main__':
    main()
