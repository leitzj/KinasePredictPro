import pandas as pd
import json
import glob
from pathlib import Path
import argparse

# Aurora kinases (from Other family typically)
AURORA_KINASES = ['O14965', 'O95677', 'Q9UQB9']  # AURKA, AURKB, AURKC

# JAK kinases (TK family)
JAK_KINASES = ['P23458', 'O60674', 'P52333', 'P52332']  # JAK1, JAK2, JAK3, TYK2

# CAMK2D
CAMK2D = 'Q13557'
CAMK2A = 'Q9UQM7'
#CAMK2B = 'Q13554'
CAMK2G = 'Q13555'

# Other CAMK2 isoforms (we don't penalize these)
CAMK2_ISOFORMS = ['Q9UQM7', 'Q13554', 'Q13555']  # CAMK2A, CAMK2B, CAMK2G

def analyze_camk2d_selectivity(results_dir, output_file, camk2d_threshold=0.9):
    """
    Find compounds highly selective for CAMK2D
    """
    
    results = []
    json_files = glob.glob(f"{results_dir}/*_KIPP_Results.json")
    
    for json_file in json_files:
        compound_id = Path(json_file).stem.replace('_KIPP_Results', '')
        
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        # Extract scores
        scores = {kinase: pred[1] for kinase, pred in data.items()}
        
        #Get all CAMK2 scores
        camk2a_score = scores.get(CAMK2A, None)
        camk2g_score = scores.get(CAMK2G, None)

        # Check CAMK2D score
        if CAMK2D not in scores or scores[CAMK2D] < camk2d_threshold:
            continue
        
        camk2d_score = scores[CAMK2D]
        #Calculate CAMK2 family metric
        camk2_scores = [s for s in [camk2d_score, camk2a_score, camk2g_score] if s is not None]
        camk2_max = max(camk2_scores) if camk2_scores else 0
        camk2_mean = sum(camk2_scores) / len(camk2_scores) if camk2_scores else 0
        camk2_min = min(camk2_scores) if camk2_scores else 0
        camk2_range = camk2_max - camk2_min

        # Sort all kinases by score
        sorted_kinases = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        # Find CAMK2D rank
        camk2d_rank = next(i for i, (k, v) in enumerate(sorted_kinases, 1) if k == CAMK2D)
        
        # Get non-CAMK2 kinases (exclude all CAMK2 isoforms)
        non_camk2_kinases = {k: v for k, v in scores.items() 
                            if k not in [CAMK2D] + CAMK2_ISOFORMS}
        
        if non_camk2_kinases:
            max_non_camk2 = max(non_camk2_kinases.values())
            max_non_camk2_kinase = max(non_camk2_kinases, key=non_camk2_kinases.get)
            
            #Selectivity margins using different metics
            selectivity_margin_camk2d = camk2d_score - max_non_camk2
            selectivity_margin_camk2_max = camk2_max - max_non_camk2
            selectivity_margin_camk2_mean = camk2_mean - max_non_camk2
            
        else:
            max_non_camk2 = 0
            max_non_camk2_kinase = None
            selectivity_margin_camk2d = camk2d_score
            selectivity_margin_camk2_max = camk2_max
            selectivity_margin_camk2_mean = camk2_mean
            dominance_score = float('inf')
        
        # Check Aurora kinases
        aurora_hits = {k: scores[k] for k in AURORA_KINASES if k in scores and scores[k] > 0.8}
        aurora_max = max(aurora_hits.values()) if aurora_hits else 0
        
        # Check JAK kinases
        jak_hits = {k: scores[k] for k in JAK_KINASES if k in scores and scores[k] > 0.8}
        jak_max = max(jak_hits.values()) if jak_hits else 0
        
        # Count off-targets above threshold (excluding CAMK2 isoforms)
        off_targets = sum(1 for k, v in non_camk2_kinases.items() if v > 0.8)
        
        results.append({
            'Compound_ID': compound_id,
            'CAMK2D_Score': camk2d_score,
            'CAMK2A_Score': camk2a_score,
            'CAMK2G_Score': camk2g_score,
            'CAMK2_Max': camk2_max,
            'CAMK2_Mean': camk2_mean,
            'CAMK2_Range': camk2_range,
            'Selectivity_Margin_CAMK2D': selectivity_margin_camk2d,
            'Selectivity_Margin_CAMK2_Max': selectivity_margin_camk2_max,
            'Selectivity_Margin_CAMK2_Mean': selectivity_margin_camk2_mean,
            'Max_NonCAMK2_Score': max_non_camk2,
            'Max_NonCAMK2_Kinase': max_non_camk2_kinase,
            'Aurora_Max_Score': aurora_max,
            'JAK_Max_Score': jak_max,
            'OffTargets_Above_0.8': off_targets,
            'Aurora_Hit': 'Yes' if aurora_max > 0.8 else 'No',
            'JAK_Hit': 'Yes' if jak_max > 0.8 else 'No',
            'CAMK2_Divergent': 'Yes' if camk2_range > 0.3 else 'No'
        })
    
    # Create DataFrame and sort
    df = pd.DataFrame(results)
    if len(df) == 0:
        print(f"\nNo compounds found meeting the criteria (CAMK2D score > {camk2d_threshold})")
        #create empty dataframe with columns so you don't get an error
        df = pd.DataFrame(columns=[
            'Compound_ID', 'CAMK2D_Score', 'CAMK2A_Score', 'CAMK2G_Score',
            'CAMK2_Max', 'CAMK2_Mean', 'CAMK2_Range',
            'Selectivity_Margin_CAMK2D', 'Selectivity_Margin_CAMK2_Max', 
            'Selectivity_Margin_CAMK2_Mean', 'Max_NonCAMK2_Score', 'Max_NonCAMK2_Kinase',
            'Aurora_Max_Score', 'JAK_Max_Score', 'OffTargets_Above_0.8',
            'Aurora_Hit', 'JAK_Hit', 'CAMK2_Divergent'
        ])
        df .to_csv(output_file, index=False)
        return df

    # Sort by: CAMK2D rank, then by selectivity margin
    df = df.sort_values(['Selectivity_Margin_CAMK2_Max'], 
            ascending=[False])
    
    df.to_csv(output_file, index=False)
    
    print(f"\nProcessed {len(json_files)} compounds")
    print(f"Found {len(df)} compounds with CAMK2D score > {camk2d_threshold}")
    print(f"\nTop selective compounds:")
    print(df.head(20)[['Compound_ID', 'CAMK2D_Score', 'CAMK2A_Score', 'CAMK2G_Score',
                        'CAMK2_Range', 'Selectivity_Margin_CAMK2_Max', 'Aurora_Hit', 'JAK_Hit']])

    # Summary stats
    print(f"Compounds with no Aurora hits: {sum(df['Aurora_Hit'] == 'No')}")
    print(f"Compounds with no JAK hits: {sum(df['JAK_Hit'] == 'No')}")
    
    return df

# Usage
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CAMK2D specificty')
    parser.add_argument('results_dir', help='Directory containing KIPP JSON result files')
    parser.add_argument('output_prefix', help='Prefix for output CSV files')
    parser.add_argument('--threshold', type=float, default=0.9,
                       help='Probability threshold for hit classification (default: 0.9)')

    args = parser.parse_args()
    
    output_file = f"{args.output_prefix}_camk2d_selective.csv"
    
    df = analyze_camk2d_selectivity(
        results_dir=args.results_dir,
        output_file=output_file,
        camk2d_threshold=args.threshold  # Adjust as needed
    )
