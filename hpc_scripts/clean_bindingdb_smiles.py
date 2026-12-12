#!/usr/bin/env python3
"""
Clean SMILES from BindingDB for KIPP input
Removes extended SMILES notation and canonicalizes
"""

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

# Read the BindingDB selectivity file
df = pd.read_csv('camk2d_bindingdb_selectivity.csv')

print(f"Original compounds: {len(df)}")

# Clean SMILES
def clean_smiles(smiles):
    """Remove extended SMILES notation and canonicalize"""
    if pd.isna(smiles):
        return None
    
    # Remove everything after | (extended SMILES notation)
    clean = smiles.split('|')[0].strip()
    
    # Canonicalize with RDKit
    try:
        mol = Chem.MolFromSmiles(clean)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)
    except:
        return None

df['clean_smiles'] = df['smiles'].apply(clean_smiles)

# Remove rows with invalid SMILES
df_clean = df[df['clean_smiles'].notna()].copy()

print(f"Valid SMILES: {len(df_clean)}")
print(f"Removed: {len(df) - len(df_clean)} compounds")

# Create KIPP input file
kipp_input = df_clean[['compound_id', 'clean_smiles']].copy()
kipp_input.columns = ['molecule', 'smile']

# Save
kipp_input.to_csv('bindingdb_kipp_input.csv', index=False)

# Also save full cleaned dataset for later merging
df_clean.to_csv('camk2d_bindingdb_selectivity_cleaned.csv', index=False)

print(f"\n✓ Created: bindingdb_kipp_input.csv")
print(f"✓ Created: camk2d_bindingdb_selectivity_cleaned.csv")

# Show examples
print("\nExample cleaned SMILES:")
for i in range(min(3, len(df_clean))):
    orig = df_clean.iloc[i]['smiles'][:80]
    clean = df_clean.iloc[i]['clean_smiles'][:80]
    print(f"Original: {orig}...")
    print(f"Cleaned:  {clean}...")
    print()
