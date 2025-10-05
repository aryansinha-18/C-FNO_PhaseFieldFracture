#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --gres=gpumem:18g
#SBATCH --mem-per-cpu=36g
#SBATCH --time=1:00:00   # walltime
# SBATCH --error=err$2.txt
module load stack/2024-06  gcc/12.2.0  python/3.11.6  #openmpi/4.1.6
#python -m pip install pyvista
#python -m pip install wandb pytorch-lightning pandas einops #torch
#python wandb login
echo "Starting run at: `date`"

#python -c "import vtk; print(vtk.__version__)"

python TrainFNO_test.py --config configs/config_fracture.json --sweep_dir general_project --wandb-project-name general_project --wandb-run-name SEN_angled_AT1_256_0205_ns175pad_disp_v25

echo "Program finished with exit code $? at: `date`"
