#!/usr/bin/env python3
"""
Add kinase family information to existing UniProt kinase mapping file.
Fetches family data from UniProt API and adds it as a new column.

Usage: python add_kinase_families.py <input_tsv> <output_tsv>
"""

import sys
import pandas as pd
import requests
import time
from pathlib import Path

UNIPROT_API = "https://rest.uniprot.org/uniprotkb"

def classify_kinase_family(protein_name, keywords=None):
    """
    Classify kinase into major families based on protein name and keywords
    """
    name_lower = protein_name.lower()
    keywords_str = ' '.join(keywords).lower() if keywords else ''
    combined = name_lower + ' ' + keywords_str
    
    # Tyrosine kinases
    if any(x in combined for x in ['tyrosine-protein kinase', 'tyrosine kinase', 'receptor tyrosine kinase']):
        return 'TK'
    
    # CAMK family
    if any(x in combined for x in ['calcium/calmodulin', 'camk', 'cam kinase', 'calmodulin-dependent']):
        return 'CAMK'
    
    # CMGC family (CDK, MAPK, GSK, CLK)
    if any(x in combined for x in ['cyclin-dependent kinase', 'cdk', 'mapk', 'map kinase', 'erk', 'gsk', 'clk']):
        return 'CMGC'
    
    # AGC family (PKA, PKG, PKC, AKT, RSK, SGK)
    if any(x in combined for x in ['protein kinase c', 'pkc', 'protein kinase a', 'pka', 'protein kinase g', 'akt', 'rsk', 'sgk', 'serum/glucocorticoid']):
        return 'AGC'
    
    # CK1 family
    if 'casein kinase' in combined:
        return 'CK1'
    
    # STE family (MAP kinase pathway)
    if any(x in combined for x in ['ste', 'map kinase kinase', 'mapkk', 'mek', 'map3k', 'map2k', 'pak']):
        return 'STE'
    
    # TKL family (tyrosine kinase-like)
    if any(x in combined for x in ['serine/threonine-protein kinase', 'receptor serine/threonine', 'raf', 'irak', 'ripk', 'lrrk', 'bmpr']):
        # Exclude if it's clearly another family
        if not any(x in combined for x in ['camk', 'mapk', 'cdk', 'sgk', 'pka', 'pkc']):
            return 'TKL'
    
    # Atypical kinases
    if any(x in combined for x in ['atypical', 'pi3k', 'mtor', 'dnapk', 'phosphatidylinositol']):
        return 'Atypical'
    
    return 'Other'

def fetch_kinase_family_batch(uniprot_ids, batch_size=50):
    """
    Fetch kinase family information from UniProt for a batch of IDs
    
    Returns: dict mapping uniprot_id -> family
    """
    results = {}
    
    for i in range(0, len(uniprot_ids), batch_size):
        batch = uniprot_ids[i:i+batch_size]
        
        print(f"  Fetching batch {i//batch_size + 1} ({len(batch)} IDs)...", end='')
        
        # Try individual queries for this batch
        for uniprot_id in batch:
            try:
                url = f"{UNIPROT_API}/{uniprot_id}"
                params = {
                    'format': 'json',
                    'fields': 'accession,gene_names,protein_name,keyword,cc_function'
                }
                
                response = requests.get(url, params=params, timeout=30)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    # Extract protein name
                    protein_name = data.get('proteinDescription', {}).get('recommendedName', {}).get('fullName', {}).get('value', 'Unknown')
                    
                    # Extract keywords
                    keywords = []
                    for kw in data.get('keywords', []):
                        keywords.append(kw.get('name', ''))
                    
                    # Classify family
                    family = classify_kinase_family(protein_name, keywords)
                    results[uniprot_id] = family
                else:
                    print(f"\n    Warning: Failed to fetch {uniprot_id} (status {response.status_code})")
                    results[uniprot_id] = 'Unknown'
                
                time.sleep(0.2)  # Rate limiting
                
            except Exception as e:
                print(f"\n    Error fetching {uniprot_id}: {e}")
                results[uniprot_id] = 'Unknown'
        
        print(f" Done ({len(results)}/{len(uniprot_ids)} total)")
        time.sleep(0.5)
    
    return results

def main():
    if len(sys.argv) < 3:
        print("Usage: python add_kinase_families.py <input_tsv> <output_tsv>")
        print("\nExample:")
        print("  python add_kinase_families.py uniprot_kinase_mapping.tsv kinase_family_mapping.tsv")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    print("="*60)
    print("Adding Kinase Family Information")
    print("="*60)
    
    # Read the input file
    print(f"\nReading {input_file}...")
    df = pd.read_csv(input_file, sep='\t')
    
    print(f"Found {len(df)} kinase entries")
    print(f"Columns: {list(df.columns)}")
    
    # Get unique UniProt IDs
    uniprot_ids = df['Entry'].unique().tolist()
    print(f"\nFetching family information for {len(uniprot_ids)} unique UniProt IDs...")
    print("This may take several minutes...")
    
    # Fetch family information
    family_mapping = fetch_kinase_family_batch(uniprot_ids)
    
    # Add family column
    df['Family'] = df['Entry'].map(family_mapping)
    
    # Summary statistics
    print("\n" + "="*60)
    print("Family Distribution:")
    print("="*60)
    family_counts = df['Family'].value_counts()
    print(family_counts)
    
    # Save to output file
    print(f"\nSaving to {output_file}...")
    df.to_csv(output_file, sep='\t', index=False)
    
    print("\n" + "="*60)
    print("Complete!")
    print("="*60)
    print(f"\nOutput file: {output_file}")
    print(f"Total entries: {len(df)}")
    print(f"Families identified: {df['Family'].nunique()}")

if __name__ == '__main__':
    main()

