import torch
import torch.nn as nn
import numpy as np
import os
import sys
from PIL import Image
from pathlib import Path
from datetime import datetime
from torch.utils.data import Dataset, DataLoader
import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
from config import (
    DATASET_DIR,
    DATASET_SPLIT_DIR,
    IMAGE_AUTOENCODER_DIR,
    IMAGE_AUTOENCODER_PATH,
)


class ImageAutoencoder(nn.Module):
    def __init__(self, latent_dim=256):
        super(ImageAutoencoder, self).__init__()
        self.latent_dim = latent_dim
        
        
        self.encoder = nn.Sequential(
            
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            
            nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
        )
        
        self.bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 8 * 8, 2048),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(2048, latent_dim),  
        )
        
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 2048),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(2048, 512 * 8 * 8),
            nn.ReLU(),
        )
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )
        
    def encode(self, x):
        features = self.encoder(x)
        latent = self.bottleneck(features)
        return latent
    
    def decode(self, latent):
        x = self.decoder_fc(latent)
        x = x.view(x.size(0), 512, 8, 8)
        x = self.decoder(x)
        return x
    
    def forward(self, x):
        latent = self.encode(x)
        reconstructed = self.decode(latent)
        return reconstructed, latent
    
class ImageDataset(Dataset):
    
    def __init__(self, image_paths):
        self.image_paths = image_paths
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('L')
        image_array = np.array(image, dtype=np.float32) / 255.0
        
        if image_array.shape != (512, 512):
            image = image.resize((512, 512), Image.LANCZOS)
            image_array = np.array(image, dtype=np.float32) / 255.0
        
        image_tensor = torch.tensor(image_array, dtype=torch.float32).unsqueeze(0)
        return image_tensor


class ImageAutoencoderTrainer:
    
    def __init__(self, latent_dim=256):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        self.latent_dim = latent_dim
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self.model_save_path = str(IMAGE_AUTOENCODER_PATH)
        os.makedirs(IMAGE_AUTOENCODER_DIR, exist_ok=True)
        print(f"Model will be saved to: {self.model_save_path}")
        
        self.model = ImageAutoencoder(latent_dim=latent_dim).to(self.device)
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.0001, weight_decay=1e-5)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.7, patience=5, verbose=True
        )
        
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()
    
    def combined_loss(self, pred, target):
        mse = self.mse_loss(pred, target)
        l1 = self.l1_loss(pred, target)
        total_loss = mse + 0.1 * l1
        return total_loss, {
            'mse': mse.item(),
            'l1': l1.item()
        }
    
    def load_dataset(
        self,
        data_dir=None,
        train_ratio=0.7,
        target_folders=None,
        samples_per_folder=None,
    ):
        if data_dir is None:
            data_dir = str(DATASET_DIR)

        if target_folders is None:
            target_folders = ['1', '2']
        
        all_pairs = []
        for subdir in target_folders:
            subdir_path = os.path.join(data_dir, subdir)
            png_files = sorted([f for f in os.listdir(subdir_path) if f.endswith('.png')])
            
            if samples_per_folder is None or len(png_files) < samples_per_folder:
                selected_files = png_files
            else:
                folder_seed = 42 + int(subdir)
                np.random.seed(folder_seed)
                selected_indices = np.random.choice(len(png_files), size=samples_per_folder, replace=False)
                selected_files = [png_files[i] for i in selected_indices]
            
            for png_file in selected_files:
                image_path = os.path.join(subdir_path, png_file)
                txt_file = png_file.replace('.png', '.txt')
                matrix_path = os.path.join(subdir_path, txt_file)
                if os.path.exists(matrix_path):
                    all_pairs.append({
                        'image_path': image_path,
                        'matrix_path': matrix_path
                    })
        
        if not all_pairs:
            raise ValueError("No valid image file found.")

        rng = np.random.default_rng(42)
        indices = rng.permutation(len(all_pairs))
        split_idx = int(len(all_pairs) * train_ratio)
        train_indices = indices[:split_idx]
        test_indices = indices[split_idx:]

        train_pairs = [all_pairs[i] for i in train_indices]
        test_pairs = [all_pairs[i] for i in test_indices]
        
        dataset_info = {
            'timestamp': self.timestamp,
            'total_samples': len(all_pairs),
            'train_ratio': train_ratio,
            'train_samples': len(train_pairs),
            'test_samples': len(test_pairs),
            'samples_per_folder': samples_per_folder,
            'target_folders': target_folders,
            'data_pairs': train_pairs,
            'train_pairs': train_pairs,
            'test_pairs': test_pairs,
        }

        os.makedirs(DATASET_SPLIT_DIR, exist_ok=True)
        info_save_path = str(DATASET_SPLIT_DIR / 'image_autoencoder_dataset.json')
        with open(info_save_path, 'w', encoding='utf-8') as f:
            json.dump(dataset_info, f, indent=2, ensure_ascii=False)
        
        train_image_paths = [item['image_path'] for item in train_pairs]
        return train_image_paths
    
    
    def train_model(
        self,
        epochs=200,
        batch_size=16,
        data_dir=None,
        train_ratio=0.7,
        samples_per_folder=None,
        target_folders=None,
    ):
        
        train_paths = self.load_dataset(
            data_dir=data_dir,
            train_ratio=train_ratio,
            samples_per_folder=samples_per_folder,
            target_folders=target_folders,
        )
        
        train_dataset = ImageDataset(train_paths)
        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        
        train_losses = []
        train_loss_components = {'mse': [], 'l1': []}
        
        best_train_loss = float('inf')
        
        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0
            epoch_components = {k: 0 for k in train_loss_components.keys()}
            num_batches = 0
            
            for batch_images in train_dataloader:
                batch_images = batch_images.to(self.device)
                
                self.optimizer.zero_grad()
                
                reconstructed, _ = self.model(batch_images)
                loss, components = self.combined_loss(reconstructed, batch_images)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                
                epoch_loss += loss.item()
                for k in epoch_components:
                    epoch_components[k] += components[k]
                num_batches += 1
            
            avg_train_loss = epoch_loss / num_batches
            train_losses.append(avg_train_loss)
            
            for k in train_loss_components:
                train_loss_components[k].append(epoch_components[k] / num_batches)
            
            self.scheduler.step(avg_train_loss)
            
            if avg_train_loss < best_train_loss:
                best_train_loss = avg_train_loss
            
            if (epoch + 1) % 10 == 0:
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'latent_dim': self.latent_dim,
                    'epoch': epoch + 1,
                    'train_loss': avg_train_loss,
                }, self.model_save_path)
                
                print(f"Epoch [{epoch+1}/{epochs}]")
                print(f"  Train Loss: {avg_train_loss:.6f} {'✓ Best' if avg_train_loss == best_train_loss else ''}")
                print(f"  Train Components - MSE: {epoch_components['mse']/num_batches:.6f}, "
                      f"L1: {epoch_components['l1']/num_batches:.6f}")
                print(f"  Model saved: {self.model_save_path}")
        
        if epochs % 10 != 0:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'latent_dim': self.latent_dim,
                'epoch': epochs,
                'train_loss': train_losses[-1],
            }, self.model_save_path)
        
        return self.model_save_path


if __name__ == "__main__":
    latent_dim = 512
    trainer = ImageAutoencoderTrainer(latent_dim=latent_dim)
    
    model_path = trainer.train_model(epochs=200, batch_size=16)
    
