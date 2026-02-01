import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from config import Config

class BiomassDataset(Dataset):
    def __init__(self, df, transform=None, is_test=False):
        self.df = df
        self.transform = transform
        self.is_test = is_test
        self.image_paths = df["image_path"].values
        self.img_dir = Config.IMG_DIR
        
        if not self.is_test:
            raw_targets = df[Config.TARGET_COLS].values.astype(np.float32)
            # Log transform targets for stability during training
            self.targets = np.log1p(raw_targets)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        filename = self.image_paths[idx]
        full_path = os.path.join(self.img_dir, filename)
        
        # Load Image
        img = cv2.imread(full_path)
        if img is None:
            # Fallback for missing images (prevents crash on local runs without full data)
            img = np.zeros((Config.IMG_SIZE, Config.IMG_SIZE, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Apply Augmentations
        if self.transform:
            img = self.transform(image=img)['image']
        
        if self.is_test:
            return img
        else:
            return img, torch.tensor(self.targets[idx], dtype=torch.float32)