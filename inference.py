import os
import torch
import pandas as pd
import numpy as np
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader

from config import Config
from dataset import BiomassDataset
from model import DinoV2Regressor

#TRANSFORMS 
TEST_TRANSFORMS = A.Compose([
    A.LongestMaxSize(max_size=Config.IMG_SIZE),
    A.PadIfNeeded(
        min_height=Config.IMG_SIZE, min_width=Config.IMG_SIZE, 
        border_mode=cv2.BORDER_CONSTANT
    ),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

def run_inference():
    print("\nStarting Inference...")
    
    if not os.path.exists(Config.TEST_CSV):
        print(f"Test CSV not found at {Config.TEST_CSV}")
        return

    # 1. Load Test Data
    test_df = pd.read_csv(Config.TEST_CSV)
    #predict on unique images 
    unique_test = test_df.drop_duplicates(subset="image_path").reset_index(drop=True)
    
    test_ds = BiomassDataset(unique_test, transform=TEST_TRANSFORMS, is_test=True)
    test_loader = DataLoader(
        test_ds, 
        batch_size=Config.BATCH_SIZE, 
        shuffle=False, 
        num_workers=Config.NUM_WORKERS
    )
    
    # 2. Prediction Loop
    avg_preds = np.zeros((len(unique_test), len(Config.TARGET_COLS)))
    folds_found = 0
    
    for fold in range(1, Config.N_FOLDS + 1):
        weight_path = f"best_model_fold_{fold}.pth"
        if not os.path.exists(weight_path):
            print(f"Skipping Fold {fold} (Weights not found: {weight_path})")
            continue
        
        print(f"Predicting with Fold {fold}...")
        
        # Load Model
        model = DinoV2Regressor() # Weights path handled manually below
        model.load_state_dict(torch.load(weight_path, map_location=Config.DEVICE))
        model.to(Config.DEVICE)
        model.eval()
        
        fold_preds = []
        with torch.no_grad():
            for imgs in test_loader:
                imgs = imgs.to(Config.DEVICE)
                
                # Test Time Augmentation (Flip + Original)
                l1 = torch.clamp(model(imgs), -20, 20)
                l2 = torch.clamp(model(torch.flip(imgs, dims=[3])), -20, 20)
                
                # Average and convert from Log Space -> Linear Space
                batch_preds = (torch.expm1(l1) + torch.expm1(l2)) / 2.0
                fold_preds.append(batch_preds.cpu().numpy())
        
        avg_preds += np.concatenate(fold_preds, axis=0)
        folds_found += 1
        
        # Cleanup
        torch.cuda.empty_cache()
    
    # 3. Save Submission
    if folds_found > 0:
        avg_preds /= folds_found
        final_preds = np.clip(avg_preds, 0, None) # Biomass cannot be negative
        
        rows = []
        for i, path in enumerate(unique_test["image_path"].values):
            base = os.path.splitext(os.path.basename(path))[0]
            for t_idx, t_name in enumerate(Config.TARGET_COLS):
                rows.append({
                    "sample_id": f"{base}__{t_name}", 
                    "target": float(final_preds[i, t_idx])
                })
        
        submission = pd.DataFrame(rows)
        submission.to_csv("submission.csv", index=False)
        print(f"Submission saved to submission.csv with {len(submission)} rows.")
    else:
        print("No models found. Run train.py first!")

if __name__ == "__main__":
    run_inference()