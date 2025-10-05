import torch
import argparse
import pyvista as pv
import numpy as np
from Modules.FNO2d_pl import FNO2d_pl
from utils.utils_read import read_cli, get_workdir, save_id, save_params_to_json, load_params_from_json
import wandb
from Dataloaders.load_utils import load_dataset
from torch.utils.data import DataLoader


from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

import copy
import json
import os
import sys
import gc

import pandas as pd
import torch
import pprint

os.environ["WANDB__SERVICE_WAIT"] = "300"
#os.environ["WANDB_DIR"] = "/cluster/work/math/braonic/TrainedModels/general_project_wandb_logs"
os.environ["WANDB_DIR"] = "/cluster/scratch/sinhaa/MasterThesis/FNO/Sweep_studies_wandb_logs"
os.environ["WANDB_API_KEY"] = "enterkeyhere"  # Set API key in environment
wandb.login()

class CustomEarlyStopping(EarlyStopping):
    def on_validation_end(self, trainer, pl_module):
        if trainer.should_stop:
            print(f"Early stopping triggered at epoch {trainer.current_epoch}")
        super().on_validation_end(trainer, pl_module)
           

def load_config():
    """Parse arguments and load the experiment configuration."""
    parser = argparse.ArgumentParser(description="Load parameters")
    args = read_cli(parser).parse_args()
    #args = parser.parse_args()
    sweep_folder = args.sweep_dir

    try:
        # Try parsing as JSON string first
        config = json.loads(args.config)
    except (json.decoder.JSONDecodeError, ValueError):
        try:
            # Load from file
            with open(args.config, 'r') as file:
                config = json.load(file)
        except (FileNotFoundError, ValueError):
            raise ValueError("The input is not a valid JSON file or string")

    # Load experiment-specific parameters
    Dict_EXP = json.load(open("Dataloaders/all_experiments_config.json"))
    if config["which_example"] in Dict_EXP:
        config = config | Dict_EXP[config["which_example"]]
    else:
        raise ValueError("Please specify a valid benchmark")

    return config, sweep_folder, args
    
def test():
    full_config, sweep_folder, args = load_config()  # Load full JSON config
    config_arch = full_config["arch"]
    print("Initalize Wandb")
    wandb.login(key=os.environ.get("WANDB_API_KEY"))
    # Replace 'your-sweep-id' with your actual sweep ID
    sweep_id = 'y1w0namt'
    #api = wandb.Api()
    checkpoint_path = "/cluster/home/sinhaa/scratch_link/MasterThesis/FNO/Sweep_studies/Sweep_1902/SEN_tensile_1902a_LR0.0001_WD0.05_L5_H128_Opt0.25/model123/epoch=62-step=2772.ckpt" 
    workdir = "/cluster/scratch/sinhaa/MasterThesis/FNO/Sweep_studies/Sweep_1902/SEN_tensile_1902a_LR0.0001_WD0.05_L5_H128_Opt0.25/"
    # Extract learning rate from WandB
    learning_rate = 0.0001  # This ensures we get a float value
    num_layers = 5
    hidden_dim = 128
    weight_decay = 0.05
    scheduler_gamma = 0.25

    config_arch = full_config["arch"]
    config_arch["n_layers"] = num_layers
    config_arch["hidden_dim"] = hidden_dim
    model = FNO2d_pl.load_from_checkpoint(
        checkpoint_path,
        in_dim = full_config["in_dim"], 
        out_dim = full_config["out_dim"],
        config_arch = config_arch,
        is_time = config_arch["is_time"],
        lr=learning_rate,  # This is now a float!
        batch_size = full_config["batch_size"],
        weight_decay = weight_decay,
        scheduler_step = full_config["scheduler_step"],
        scheduler_gamma = full_config["scheduler_gamma"],
        config = full_config)

    # Initialize the trainer
    trainer = Trainer()
    
    # Evaluate on test set
    trainer.test(model, dataloaders=test_loaders)

def train():
    # Load the full config from file (has nested keys like "arch")
    full_config, sweep_folder, args = load_config()  # Load full JSON config
    config_arch = full_config["arch"]
    print("Initalize Wandb")
    wandb.login(key=os.environ.get("WANDB_API_KEY"))
    
    run = wandb.init(entity="aryansinha", 
                     project=args.wandb_project_name, 
                     config=wandb.config)
    # Extract learning rate from WandB
    learning_rate = wandb.config.lr  # This ensures we get a float value
    num_layers = wandb.config.num_layers
    hidden_dim = wandb.config.hidden_dim
    weight_decay = wandb.config.weight_decay
    
    config = dict(wandb.config)  # Convert to dictionary
    #config["lr"] = learning_rate
    # Set a unique run name based on the learning rate
    #weight_decay = full_config["weight_decay"] 
    #hidden_dim = config_arch["hidden_dim"]
    run_name = f"{args.wandb_run_name}_LR{learning_rate}_WD{weight_decay}_L{num_layers}_H{hidden_dim}"  # e.g., "SEN_tensile_1702_LR1e-3"
    wandb.run.name = run_name  # Assign the name after `wandb.init()`
    
    print(f"Starting run: {run_name}")
    print(f"Training with LR={learning_rate}, Layers={num_layers}, Hidden Dim={hidden_dim}, Weight Decay={weight_decay}")

    # Merge WandB sweep parameters with the full config
    full_config.update(dict(wandb.config))

    
    if ("workdir" not in config or not config["workdir"]):
        workdir = get_workdir(run, 
                          sweep_folder, 
                          main_path="/cluster/scratch/sinhaa/MasterThesis/FNO/Sweep_studies/")
        
    else: os.path.join(os.getcwd(), config["workdir"])

    if not os.path.isdir(workdir):
        print('creating working directory')
        os.mkdir(workdir)

    full_config["workdir"] = workdir
    save_params_to_json(full_config, workdir)
    
    print(f"Working and saving directory {workdir}")
    pprint.pprint(full_config)
    save_params_to_json(full_config, workdir)
    #---------------------------------------------------------
    #---------------------------------------------------------
    # Initialize CNO

    config_arch = full_config["arch"]
    config_arch["n_layers"] = num_layers
    config_arch["hidden_dim"] = hidden_dim
    model = FNO2d_pl(in_dim = full_config["in_dim"], 
                     out_dim = full_config["out_dim"],
                     config_arch = config_arch,
                     is_time = config_arch["is_time"],
                     lr=learning_rate,  # This is now a float!
                     batch_size = full_config["batch_size"],
                     weight_decay = weight_decay,
                     scheduler_step = full_config["scheduler_step"],
                     scheduler_gamma = full_config["scheduler_gamma"],
                     config = full_config)
    
    #---------------------------------------------------------
    
    ver = 123 # Just a random string to be added to the model name
    
    checkpoint_callback = ModelCheckpoint(dirpath = workdir+"/model"+str(ver), \
                                          monitor='best_val_loss', save_top_k=1,mode="min")
    early_part = 10
    #early_stop_callback = EarlyStopping(monitor="mean_val_loss", patience=config["epochs"]//early_part)
    #early_stop_callback = CustomEarlyStopping(monitor="mean_val_loss", patience=10)#full_config["epochs"] // early_part)
    early_stop_callback = CustomEarlyStopping(monitor="best_val_loss", patience=10) #full_config["epochs"] // early_part)

    logger = TensorBoardLogger(save_dir=workdir, version=ver, name="logs")
    trainer = Trainer(devices = 1,
                    max_epochs = full_config["epochs"],
                    callbacks = [checkpoint_callback,early_stop_callback],
                    logger=logger) #gradient_clip_val=1.0
    torch.set_float32_matmul_precision('high')
    trainer.fit(model)
    trainer.validate(model)
    

    #---------------------------------------------------------
    test_dataset  =  load_dataset(config = full_config, 
                                          which = full_config["which_example"], 
                                          which_loader = "test",
                                          in_dim = full_config["in_dim"],
                                          out_dim = full_config["out_dim"],
                                          masked_input = None)
    test_loaders = DataLoader(test_dataset, batch_size=full_config["batch_size"], shuffle=False, num_workers=0)
    trainer.test(model, dataloaders=test_loaders)
    
    del model
    del trainer
    del test_dataset
    del test_loaders
    gc.collect()
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    #---------------------------------------------------------

if __name__ == "__main__":

    full_config, sweep_folder, args = load_config()  # Load full JSON config
    config_arch = full_config["arch"]
    print("Initalize Wandb")
    wandb.login(key=os.environ.get("WANDB_API_KEY"))
    # Replace 'your-sweep-id' with your actual sweep ID
    #sweep_id = 'zt0c2k0x'
    #api = wandb.Api()
    checkpoint_path ="/cluster/work/compmech/sinhaa/CFNO_PF_Fracture/model_ckpts/SEN_AL/train_all_fields/ns175_300/ckpt/SEN_angled_AT1_256_0205_ns175pad_disp_v25/model501/epoch=51-step=14508.ckpt"
    workdir ="/cluster/work/compmech/sinhaa/CFNO_PF_Fracture/model_ckpts/SEN_AL/train_all_fields/ns175_300/ckpt/SEN_angled_AT1_256_0205_ns175pad_disp_v25"

    # Extract learning rate from WandB
    learning_rate = 0.0001  # This ensures we get a float value
    num_layers = 5
    hidden_dim = 128
    weight_decay = 0.01
    #scheduler_gamma = 0.5

    config_arch = full_config["arch"]
    #config_arch["n_layers"] = num_layers
    #config_arch["hidden_dim"] = hidden_dim
    model = FNO2d_pl.load_from_checkpoint(
        checkpoint_path,
        in_dim = full_config["in_dim"], 
        out_dim = full_config["out_dim"],
        config_arch = config_arch,
        is_time = config_arch["is_time"],
        lr=full_config["lr"],  # This is now a float!
        batch_size = full_config["batch_size"],
        weight_decay = full_config["weight_decay"],
        scheduler_step = full_config["scheduler_step"],
        scheduler_gamma = full_config["scheduler_gamma"],
        config = full_config)

    # Initialize the trainer
    trainer = Trainer()
    
    # Evaluate on test set
    test_dataset  =  load_dataset(config = full_config, 
                                          which = full_config["which_example"], 
                                          which_loader = "test",
                                          in_dim = full_config["in_dim"],
                                          out_dim = full_config["out_dim"],
                                          masked_input = None)
    test_loaders = DataLoader(test_dataset, batch_size=full_config["batch_size"], shuffle=False, num_workers=4)
    trainer.test(model, dataloaders=test_loaders)








