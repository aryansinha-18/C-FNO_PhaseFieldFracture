#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --gres=gpumem:43g
#SBATCH --mem-per-cpu=64g
#SBATCH --time=20:00:00   # walltime
#SBATCH --error=err$new.txt
module load stack/2024-06  gcc/12.2.0  python/3.11.6  #openmpi/4.1.6
module python_gpu
#python -m pip install pyvista

#python -m pip install wandb pytorch-lightning pandas einops #torch
#python wandb login
echo "Starting run at: `date`"

#python -c "import vtk; print(vtk.__version__)"

python TrainFNO.py --config configs/config_fracture.json --wandb-run-name SEN_angled_AT1_256_2808_ns175_v25_4L64UD

echo "Program finished with exit code $? at: `date`"
