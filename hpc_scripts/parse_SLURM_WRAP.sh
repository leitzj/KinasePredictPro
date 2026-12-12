#!/bin/bash
#SBATCH --job-name=parse_bindingdb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --output=bindingdb_parse_%j.out
#SBATCH --error=bindingdb_parse_%j.err

# Activate your environment
source ~/anaconda3/etc/profile.d/conda.sh
conda activate kinasepred_JL

# Run the script
python3 ~/Software/KIPP/KinasePredictPro/hpc_scripts/parse_bindingdb_selectivity.py \
  --bindingdb ~/Libraries/Binding_DB/BindingDB_All.tsv \
  --target-kinase CAMK2D \
  --target-uniprot Q13557 \
  --output /data/jleitz/CAMK2D/BindingDB/KIPP/Benchmark/camk2d_bindingdb_Q13557_selectivity.csv \
  --min-kinases 10

echo "Job completed!"
