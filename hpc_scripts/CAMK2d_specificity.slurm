#!/bin/bash
#Script to split folder into chunks and process

#SBATCH --job-name=KIPP_ANALYSIS
#SBATCH --array=0-15%4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=30
#SBATCH --exclusive
#SBATCH --output=CAMKD2_analysis_%A_%a.out
#SBATCH --error=CAMKD2_analysis_%A_%a.err

#Arguments
Results_DIR=$1
Output_Prefix=$2
Threshold=${3:-0.9}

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

#Clean temp dir
if [ -d "$TEMP_DIR" ]; then
        echo "cleaning old temp dir"
        rm -rf "/tmp/kipp_chunk_*"
fi

mkdir -p "$TEMP_DIR"

#Create symbolic links to just this chunk's files
for i in $(seq $START $(($END - 1))); do
	if [ $i -lt $Total_files ]; then
		ln -s "${FILES[$i]}" "$TEMP_DIR/"
	fi
done

#Run analysis on a chunk
CHUNK_PREFIX="${Output_prefix}_chunk${SLURM_ARRAY_TASK_ID}"
python ~/Software/KIPP/KinasePredictPro/hpc_scripts/CAMK2d_Specificity.py "$TEMP_DIR" "$CHUNK_PREFIX" --threshold "$Threshold"
#Create directory

mkdir -p "${Output_Prefix}_chunks"
#Check if CAMK selectivity file was created
EXPECTED_FILE="${CHUNK_PREFIX}_camk2d_selective.csv"

if [ -f "$EXPECTED_FILE" ]; then
	cp "$EXPECTED_FILE" "${Output_Prefix}_chunks/"
	echo "Chunk ${SLURM_ARRAY_TASK_ID} complete. Copied to ${Output_Prefix}_chunks/"
else 
	echo "ERROR: CAMK selectivity file not found for chunk ${SLURM_ARRAY_TASK_ID}, expected: $EXPECTED_FILE"
	exit 1
fi

rm -rf "$TEMP_DIR"

echo "Chunk ${SLURM_ARRAY_TASK_ID} complete.  Copied to ${Output_Prefix}_chunks"
