#!/bin/bash

# run the job for a max of 30 minutes
#PBS -l walltime=00:30:00

# reserve 1 CPU, 1 GPU with min. 4GB VRAM, min. comp. cap. 7.5, 10 GB disc space and 10 GB RAM
#PBS -l select=1:ncpus=1:ngpus=1:gpu_mem=4gb:mem=10gb:scratch_local=10gb:gpu_cap=compute_75  

# name of the job (not necessary)
#PBS -N sam3_test

# name a job info file
infofile=sam3_test.${PBS_JOBID}

# load the mamba module
module add mambaforge

mamba activate <env path>
export TMPDIR=$SCRATCHDIR  
export HF_HOME=<path>
export HF_TOKEN_PATH=<path>

# go to the scratchdir 
cd ${SCRATCHDIR}

# create the job info file
touch ${infofile}

# save a basic info about the job 
echo -e "Hello world at `date` from user ${USER}!\n" >> ${infofile}
echo -e "$PBS_JOBID is running on node `hostname -f` in a scratch directory $SCRATCHDIR\n" >> ${infofile}

cp <path>/segment_folder_test.py ${SCRATCHDIR}/

touch sam3_test_log.txt
exec > sam3_test_log.txt 2>&1	# redirect further standard and error output to the created file
echo "sam3_test_log.txt"

python segment_folder_test.py

# copy the outputs back to where qsub was called
cp ${infofile} ${PBS_O_WORKDIR}/
cp sam3_test_log.txt ${PBS_O_WORKDIR}/

# apply a scratch automatic cleanup utility
clean_scratch