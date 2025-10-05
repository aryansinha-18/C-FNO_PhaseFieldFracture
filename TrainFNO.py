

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

import pandas as pd
import torch
import pprint

os.environ["WANDB__SERVICE_WAIT"] = "300"
#os.environ["WANDB_DIR"] = "/cluster/work/math/braonic/TrainedModels/general_project_wandb_logs"
os.environ["WANDB_DIR"] = "/cluster/scratch/sinhaa/MasterThesis/FNO/Sweep_studies_wandb_logs"
os.environ["WANDB_API_KEY"] = "ENTERTHEKEYNUMBER"  # Set API key in environment
wandb.login()

class CustomEarlyStopping(EarlyStopping):
    def on_validation_end(self, trainer, pl_module):
        if trainer.should_stop:
            print(f"Early stopping triggered at epoch {trainer.current_epoch}")
        super().on_validation_end(trainer, pl_module)
        
if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Load parameters")
    args = read_cli(parser).parse_args()
    sweep_folder = args.sweep_dir
    try:
        # First, try to parse it as a JSON string
        config = json.loads(args.config)
    except (json.decoder.JSONDecodeError, ValueError):
        try:
            # Try to open the file and load it
            with open(args.config, 'r') as file:
                config = json.load(file)
        except (FileNotFoundError, ValueError):
            raise ValueError("The input is not a a valid JSON")

    #---------------------------------------------------------
    # Load parameters related to the specific experiment -- "DataLoaders/all_experiments.json"
    
    Dict_EXP = json.load(open("Dataloaders/all_experiments_config.json"))
    if config['which_example'] in Dict_EXP:
        config =  config | Dict_EXP[config['which_example']]
    else:
        raise ValueError("Please specify different benchmark")

    
    if "workdir" in args and args.workdir and os.path.isfile(args.workdir + '/ids.txt'):
        
        raise Exception("No yet tested feature")
        
    else:
        print("Initalize Wandb")
        wandb.login(key=os.environ.get("WANDB_API_KEY"))
        run = wandb.init(entity="aryansinha", 
                         project=args.wandb_project_name, 
                         name=args.wandb_run_name, 
                         config=config)

        #parameters = dict(wandb.config)
        workdir = get_workdir(run, 
                              sweep_folder, 
                              main_path= "/cluster/scratch/sinhaa/MasterThesis/FNO/general_project") if ("workdir" not in config or not config["workdir"]) else os.path.join(os.getcwd(), config["workdir"])

        if not os.path.isdir(workdir):
            os.mkdir(workdir)

        save_id(run, workdir)
        config["workdir"] = workdir
    
    print(f"Working and saving directory {workdir}")
    pprint.pprint(config)
    save_params_to_json(config, workdir)
    
    #---------------------------------------------------------
    # Which transitions during the training are allowed?
    _allowed = []
    if "include_zero" in config and config["include_zero"]:
        start_t = 0
    else:
        start_t = 1
    
    if config['allowed'] == 'all':
        for t in range(start_t, config["time_steps"] + 1):
            _allowed.append(t)
    elif config['allowed']  == "one2all":
        _allowed = None
    elif config['allowed'] == 'one':
        _allowed = [1]
    
    config["allowed_tran"] = _allowed
    
    
    #---------------------------------------------------------
    # Initialize CNO

    config_arch = config["arch"]
    #config_arch["n_layers"] = 6
    model = FNO2d_pl(in_dim = config["in_dim"], 
                     out_dim = config["out_dim"],
                     config_arch = config_arch,
                     is_time = config_arch["is_time"],
                     lr =config["lr"],
                     batch_size = config["batch_size"],
                     weight_decay = config["weight_decay"],
                     scheduler_step = config["scheduler_step"],
                     scheduler_gamma = config["scheduler_gamma"],
                     config = config)
    
    #---------------------------------------------------------
    
    ver = 501 # Just a random string to be added to the model name
    
    checkpoint_callback = ModelCheckpoint(dirpath = workdir+"/model"+str(ver), monitor='best_val_loss')
    early_part = 10
    checkpoint_train = ModelCheckpoint(dirpath=workdir+"/model"+str(ver), filename="best_model_train", monitor="train_loss", mode="min", save_top_k=1, verbose=True)
    
    early_stop_callback = CustomEarlyStopping(monitor="best_val_loss", patience=15)
    logger = TensorBoardLogger(save_dir=workdir, version=ver, name="logs")
    trainer = Trainer(devices = 1,
                    max_epochs = config["epochs"],
                    callbacks = [checkpoint_callback, checkpoint_train, early_stop_callback],
                    logger=logger) #gradient_clip_val=1.0
    torch.set_float32_matmul_precision('high')
    trainer.fit(model)
    trainer.validate(model)
    
    '''
    #---------------------------------------------------------
    test_dataset  =  load_dataset(config = config, 
                                          which = config["which_example"], 
                                          which_loader = "test",
                                          in_dim = config["in_dim"],
                                          out_dim = config["out_dim"],
                                          masked_input = None)
    test_loaders = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False, num_workers=8)
    trainer.test(model, dataloaders=test_loaders)
    
    #---------------------------------------------------------


    '''    





