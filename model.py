import os
import torch
import numpy as np
import torch.nn as nn
from transformers import AutoConfig, AutoModel
from config import Config

class BiomassAttentionHead(nn.Module):
    """
    Custom Attention Pooling to aggregate features from DinoV2 patch tokens.
    """
    def __init__(self, hidden_size):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
            nn.Softmax(dim=1)
        )
        
    def forward(self, x):
        # x shape: [Batch, Num_Patches, Hidden_Size]
        weights = self.attention(x)
        weighted_features = torch.sum(x * weights, dim=1)
        return weighted_features

class DinoV2Regressor(nn.Module):
    def __init__(self, config_path=Config.CONFIG_PATH, weights_path=Config.WEIGHTS_PATH, target_means=None):
        super(DinoV2Regressor, self).__init__()
        
        # 1. Try loading from local path (Kaggle / Offline)
        if os.path.exists(weights_path):
            print(f"Loading weights locally from {weights_path}...")
            config_dir = os.path.dirname(config_path)
            config = AutoConfig.from_pretrained(config_dir)
            self.backbone = AutoModel.from_config(config)
            state_dict = torch.load(weights_path, map_location='cpu')
            self.backbone.load_state_dict(state_dict)
            
        # 2. Fallback: Download from Hugging Face (Local Machine with Internet)
        else:
            print(f"Local weights not found at {weights_path}.")
            print("Downloading 'facebook/dinov2-large' from Hugging Face Hub...")
            model_name = "facebook/dinov2-large"
            config = AutoConfig.from_pretrained(model_name)
            self.backbone = AutoModel.from_pretrained(model_name)
        
        # --- FREEZE LAYERS ---
        # Freeze entire backbone first
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # Unfreeze last 4 layers
        for param in self.backbone.encoder.layer[-4:].parameters():
            param.requires_grad = True
        for param in self.backbone.layernorm.parameters():
            param.requires_grad = True
            
        # --- HEADS ---
        self.attention_pool = BiomassAttentionHead(config.hidden_size)
        self.head = nn.Sequential(
            nn.Linear(config.hidden_size, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, len(Config.TARGET_COLS))
        )
        
        # --- BIAS INITIALIZATION ---
        if target_means is not None:
            if isinstance(target_means, (np.ndarray, list)):
                target_means = torch.tensor(target_means, dtype=torch.float32)
            self.head[-1].bias.data = target_means

    def forward(self, x):
        outputs = self.backbone(x)
        patch_tokens = outputs.last_hidden_state
        pooled_features = self.attention_pool(patch_tokens)
        return self.head(pooled_features)