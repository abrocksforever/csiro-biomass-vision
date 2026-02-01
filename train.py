import os
import gc
import sys
import numpy as np
import pandas as pd
import torch
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

# Import Modules
from config import Config, seed_everything
from dataset import BiomassDataset
from model import DinoV2Regressor
from utils import weighted_huber_loss, calculate_global_weighted_r2

# --- AUGMENTATIONS ---
TRAIN_TRANSFORMS = A.Compose([
    A.LongestMaxSize(max_size=Config.IMG_SIZE),
    A.PadIfNeeded(min_height=Config.IMG_SIZE, min_width=Config.IMG_SIZE, border_mode=cv2.BORDER_CONSTANT),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.RandomResizedCrop(size=(Config.IMG_SIZE, Config.IMG_SIZE), scale=(0.9, 1.0), ratio=(0.9, 1.1), p=0.5),
    A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05, p=0.3),
    A.CoarseDropout(num_holes_range=(4, 8), hole_height_range=(16, 32), hole_width_range=(16, 32), p=0.2),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

TEST_TRANSFORMS = A.Compose([
    A.LongestMaxSize(max_size=Config.IMG_SIZE),
    A.PadIfNeeded(min_height=Config.IMG_SIZE, min_width=Config.IMG_SIZE, border_mode=cv2.BORDER_CONSTANT),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

# --- TRAINER CLASS ---
class Trainer:
    def __init__(self, model, train_loader, val_loader, fold_idx):
        self.model = model.to(Config.DEVICE)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.fold_idx = fold_idx
        self.best_val_r2 = -float('inf')
        
        # Optimizer Groups (decay vs no decay)
        backbone_params = list(self.model.backbone.named_parameters())
        head_params = list(self.model.head.named_parameters())
        
        def get_params(params, lr):
            no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
            return [
                {'params': [p for n, p in params if not any(nd in n for nd in no_decay) and p.requires_grad],
                 'weight_decay': Config.WEIGHT_DECAY, 'lr': lr},
                {'params': [p for n, p in params if any(nd in n for nd in no_decay) and p.requires_grad],
                 'weight_decay': 0.0, 'lr': lr}
            ]
        
        optimizer_groups = get_params(backbone_params, Config.LR_BACKBONE) + get_params(head_params, Config.LR_HEAD)
        self.optimizer = torch.optim.AdamW(optimizer_groups)
        self.scaler = torch.amp.GradScaler('cuda') 

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )

    def train_one_epoch(self):
        self.model.train()
        loss_sum = 0
        preds_bucket = []
        targets_bucket = []
        
        self.optimizer.zero_grad()
        
        for step, (imgs, targets) in enumerate(self.train_loader):
            imgs, targets = imgs.to(Config.DEVICE), targets.to(Config.DEVICE)
            
            with torch.amp.autocast('cuda'):
                outputs = self.model(imgs)
                loss = weighted_huber_loss(outputs, targets)
                loss = loss / Config.ACCUMULATION_STEPS
            
            self.scaler.scale(loss).backward()
            
            if (step + 1) % Config.ACCUMULATION_STEPS == 0 or (step + 1) == len(self.train_loader):
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
            
            loss_sum += loss.item() * Config.ACCUMULATION_STEPS
            preds_bucket.append(outputs.detach().cpu().float())
            targets_bucket.append(targets.detach().cpu())
            
        global_pred = torch.cat(preds_bucket, dim=0)
        global_true = torch.cat(targets_bucket, dim=0)
        r2 = calculate_global_weighted_r2(global_true, global_pred)
        
        self.scheduler.step()
        return loss_sum / len(self.train_loader), r2

    def validate_one_epoch(self):
        self.model.eval()
        loss_sum = 0
        preds_bucket = []
        targets_bucket = []
        
        with torch.no_grad():
            for imgs, targets in self.val_loader:
                imgs, targets = imgs.to(Config.DEVICE), targets.to(Config.DEVICE)
                
                with torch.amp.autocast('cuda'):
                    # Test Time Augmentation (Horizontal Flip)
                    out1 = self.model(imgs)
                    out2 = self.model(torch.flip(imgs, dims=[3]))
                    outputs = (out1 + out2) / 2.0
                    loss = weighted_huber_loss(outputs, targets)
                
                loss_sum += loss.item()
                preds_bucket.append(outputs.cpu().float())
                targets_bucket.append(targets.cpu())
        
        global_pred = torch.cat(preds_bucket, dim=0)
        global_true = torch.cat(targets_bucket, dim=0)
        r2 = calculate_global_weighted_r2(global_true, global_pred)
        return loss_sum / len(self.val_loader), r2

    def run(self):
        print(f"\n========== Fold {self.fold_idx} Started ==========")
        for epoch in range(Config.EPOCHS):
            train_loss, train_r2 = self.train_one_epoch()
            val_loss, val_r2 = self.validate_one_epoch()
            
            lr = self.optimizer.param_groups[-1]['lr']
            print(f"Epoch {epoch+1} | LR: {lr:.2e} | Train Loss: {train_loss:.4f} R2: {train_r2:.4f} | Val Loss: {val_loss:.4f} R2: {val_r2:.4f}")
            
            if val_r2 > self.best_val_r2:
                self.best_val_r2 = val_r2
                torch.save(self.model.state_dict(), f"best_model_fold_{self.fold_idx}.pth")
                print("  --> New Best Model Saved!")

# --- MAIN EXECUTION ---
def main():
    seed_everything()
    
    if not os.path.exists(Config.TRAIN_CSV):
        print(f"Error: Dataset not found at {Config.TRAIN_CSV}")
        print("Please check README.md for setup instructions.")
        return

    # Load and Preprocess CSV
    df = pd.read_csv(Config.TRAIN_CSV)
    df['target_name'] = df['target_name'].astype(str).str.strip()
    pivot = df.pivot(index="image_path", columns="target_name", values="target").reset_index()
    df = pivot.dropna().reset_index(drop=True)
    
    # Calculate Target Means for Bias Init
    raw_targets = df[Config.TARGET_COLS].values.astype(np.float32)
    target_means = np.mean(np.log1p(raw_targets), axis=0)
    
    # Stratification Strategy
    df["location_group"] = df["image_path"].apply(lambda x: str(x).split('_')[0])
    df["stratify_bin"] = pd.qcut(df["Dry_Total_g"], q=10, labels=False, duplicates='drop')
    
    sgkf = StratifiedGroupKFold(n_splits=Config.N_FOLDS, shuffle=True, random_state=Config.SEED)
    split_gen = sgkf.split(df, df["stratify_bin"], groups=df["location_group"])
    
    # Run Training for Each Fold
    for fold, (train_idx, val_idx) in enumerate(split_gen):
        print(f"\n--- Setup Fold {fold+1} ---")
        
        train_ds = BiomassDataset(df.iloc[train_idx].reset_index(drop=True), transform=TRAIN_TRANSFORMS)
        val_ds = BiomassDataset(df.iloc[val_idx].reset_index(drop=True), transform=TEST_TRANSFORMS)
        
        train_loader = DataLoader(train_ds, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=Config.NUM_WORKERS, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS, pin_memory=True)
        
        model = DinoV2Regressor(target_means=target_means)
        
        trainer = Trainer(model, train_loader, val_loader, fold_idx=fold+1)
        trainer.run()
        
        # Cleanup
        del model, trainer, train_loader, val_loader
        gc.collect()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()