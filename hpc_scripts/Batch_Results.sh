#!/bin/bash
#Script to split folder into chunks and process

#SBATCH --job-name=KIPP_ANALYSIS
#SBATCH --array=0-15%4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=30
#SBATCH --exclusive

#Arguments
Results_DIR=$1
Output_Prefix=$2
Threshold=${3:-0.8}

#Get list of all json files
FILES=(${Results_DIR}/*_KIPP_Results.json)
Total_files=${#FILES[@]}

#Calculate chunk size
CHUNK_SIZE=$(( (Total_files + (SLURM_ARRAY_TASK_COUNT -1)) / SLURM_ARRAY_TASK_COUNT ))
START=$(( SLURM_ARRAY_TASK_ID * CHUNK_SIZE ))
END=$(( START + CHUNK_SIZE ))

echo "Processing files $START to $END (total: $Total_files)"

#Create temp directory for the chunk
TEMP_DIR="/tmp/kipp_chunk_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TEMP_DIR"

#Create symbolic links to just this chunk's files
for i in $(seq $START $(($END - 1))); do
	if [ $i -lt $Total_files ]; then
		ln -s "${FILES[$i]}" "$TEMP_DIR/"
	fi
done

#Run analysis on a chunk
python ~/Software/KIPP/KinasePredictPro/hpc_scripts/analyze_kipp_results.py -i "$TEMP_DIR" -o "${Output_Prefix}_chunk${SLURM_ARRAY_TASK_ID}" --threshold $Threshold
#Create directory
mkdir -p "${Output_Prefix}_chunks"
#Check if CAMK selectivity file was created
if [ -f "${Output_Prefix}_chunk${SLURM_ARRAY_TASK_ID}_CAMK_selectivity.csv" ]; then
	cp "${Output_Prefix}_chunk${SLURM_ARRAY_TASK_ID}_CAMK_selectivity.csv" "${Output_Prefix}_chunks/"
	echo "Chunk ${SLURM_ARRAY_TASK_ID} complete. Copied to ${Output_Prefix}_chunks/"
else 
	echo "ERROR: CAMK selectivity file not found for chunk ${SLURM_ARRAY_TASK_ID}"
	exit 1
fi

rm -rf "$TEMP_DIR"

echo "Chunk ${SLURM_ARRAY_TASK_ID} complete.  Copied to ${Output_Prefix}_chunks"
