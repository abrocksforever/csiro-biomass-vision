import os
import random
import numpy as np
import torch
import math

class Config:
    IS_KAGGLE = os.path.exists("/kaggle/input")
    
    # Base Directories
    if IS_KAGGLE:
        BASE_DIR = "/kaggle/input/csiro-biomass"
        WEIGHTS_DIR = "/kaggle/input/dinov2/pytorch/large/1"
    else:
        # Local Setup: Expects a 'data' folder in the project root
        BASE_DIR = "./data"
        WEIGHTS_DIR = "./models/dinov2"
    
    # Data Paths
    TRAIN_CSV = os.path.join(BASE_DIR, "train.csv")
    TEST_CSV = os.path.join(BASE_DIR, "test.csv")
    IMG_DIR = BASE_DIR 
    
    # Model Weights
    WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, "pytorch_model.bin")
    CONFIG_PATH = os.path.join(WEIGHTS_DIR, "config.json")
    
    # Hyperparameters
    SEED = 42
    IMG_SIZE = 518
    BATCH_SIZE = 4 
    EFFECTIVE_BATCH_SIZE = 8
    # Gradient Accumulation Logic
    ACCUMULATION_STEPS = max(1, EFFECTIVE_BATCH_SIZE // BATCH_SIZE) #// used for floor division
    
    N_FOLDS = 5
    EPOCHS = 20
    NUM_WORKERS = 4
    
    LR_BACKBONE = 5e-6
    LR_HEAD = 1e-3       
    WEIGHT_DECAY = 1e-2
    HUBER_DELTA = math.log(1.25)
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    TARGET_COLS = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
    TARGET_WEIGHTS = {"Dry_Green_g": 0.1, "Dry_Dead_g": 0.1, "Dry_Clover_g": 0.1, "GDM_g": 0.2, "Dry_Total_g": 0.5}

def seed_everything(seed=Config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False