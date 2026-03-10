import torch
import torch.nn as nn
import numpy as np
import os
from PIL import Image
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = PROJECT_ROOT / "scripts" / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.append(str(TRAINING_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from config import (
    DATASET_SPLIT_DIR,
    IMAGE_AUTOENCODER_PATH,
    MATRIX_TO_LATENT_DIR,
    MATRIX_TO_LATENT_PATH,
)
from image_autoencoder import ImageAutoencoder

class MatrixToLatentModel(nn.Module):
    
    def __init__(self, latent_dim=256):
        super(MatrixToLatentModel, self).__init__()
        self.latent_dim = latent_dim
        
        self.encoder = nn.Sequential(
          
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2), 
            
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(2),  
        )
        
        self.fc = nn.Sequential(
            nn.Linear(512 * 4 * 4, 2048),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, latent_dim)  
        )
        
    def forward(self, x):
       
        features = self.encoder(x)
        features = features.view(features.size(0), -1)
        
        latent = self.fc(features)
        
        return latent  
    


class MatrixToLatentTrainer:
    
    def __init__(self, autoencoder_path=None,
                 dataset_json_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        if autoencoder_path is None:
            autoencoder_path = str(IMAGE_AUTOENCODER_PATH)
        if dataset_json_path is None:
            dataset_json_path = str(DATASET_SPLIT_DIR / "image_autoencoder_dataset.json")
        
        self.model_save_path = str(MATRIX_TO_LATENT_PATH)
        os.makedirs(MATRIX_TO_LATENT_DIR, exist_ok=True)
        
        autoencoder_checkpoint = torch.load(autoencoder_path, map_location=self.device, weights_only=False)
        self.latent_dim = autoencoder_checkpoint.get('latent_dim', 256)
        
        self.autoencoder = ImageAutoencoder(latent_dim=self.latent_dim).to(self.device)
        self.autoencoder.load_state_dict(autoencoder_checkpoint['model_state_dict'])
        self.autoencoder.eval()  
        
        
     
        self.model = MatrixToLatentModel(latent_dim=self.latent_dim).to(self.device)
        
    
       
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.0001)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.7, patience=5, verbose=True
        )
        
    
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()
      
        self.dataset_json_path = dataset_json_path
        
    def combined_loss(self, pred, target):
        mse = self.mse_loss(pred, target)
        l1 = self.l1_loss(pred, target)
        
        total_loss = mse + 0.1 * l1
        
        return total_loss, {
            'mse': mse.item(),
            'l1': l1.item()
        }
    
    def evaluate_model(self, val_matrices, val_latents, batch_size=32):
        self.model.eval()
        
        val_dataset = torch.utils.data.TensorDataset(val_matrices, val_latents)
        val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        total_loss = 0
        total_components = {'mse': 0, 'l1': 0}
        num_batches = 0
        
        with torch.no_grad():
            for batch_matrices, batch_latents in val_dataloader:
                batch_matrices = batch_matrices.to(self.device)
                batch_latents = batch_latents.to(self.device)
                
                batch_matrices = batch_matrices.view(-1, 1, 36, 36)
                
                outputs = self.model(batch_matrices)
                loss, components = self.combined_loss(outputs, batch_latents)
                
                total_loss += loss.item()
                for k in total_components:
                    total_components[k] += components[k]
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_components = {k: v / num_batches for k, v in total_components.items()}
        
        return avg_loss, avg_components
    
    def _build_tensors_from_pairs(self, data_pairs, batch_size=32):
        matrices_list = []
        images_list = []
        metadata_list = []

        for i, pair in enumerate(data_pairs):
            image_path = pair['image_path']
            matrix_path = pair['matrix_path']
            if matrix_path is None:
                continue
            try:
                matrix = np.loadtxt(matrix_path).astype(np.float32)
                if matrix.shape != (36, 36):
                    continue
                image = Image.open(image_path).convert('L')
                if image.size != (512, 512):
                    image = image.resize((512, 512), Image.LANCZOS)
                image_array = np.array(image, dtype=np.float32) / 255.0

                matrices_list.append(matrix.flatten())
                images_list.append(image_array)
                metadata_list.append({
                    'matrix_path': matrix_path,
                    'image_path': image_path
                })
            except Exception:
                continue

            if (i + 1) % 100 == 0:
                print(f"  Processed {i + 1}/{len(data_pairs)} pairs")

        if not matrices_list:
            raise ValueError("No valid matrix-image pairs found.")

        self.autoencoder.eval()
        latents_list = []
        with torch.no_grad():
            for i in range(0, len(images_list), batch_size):
                batch_images = images_list[i:i + batch_size]
                batch_tensor = torch.tensor(np.array(batch_images), dtype=torch.float32).unsqueeze(1).to(self.device)
                batch_latents = self.autoencoder.encode(batch_tensor)
                latents_list.append(batch_latents.cpu().numpy())

        all_latents = np.vstack(latents_list)
        matrices_array = np.array(matrices_list)
        latents_array = np.array(all_latents)
        matrices_tensor = torch.tensor(matrices_array, dtype=torch.float32)
        latents_tensor = torch.tensor(latents_array, dtype=torch.float32)

        return matrices_tensor, latents_tensor, metadata_list

    def load_dataset(self):
        

        
        if not os.path.exists(self.dataset_json_path):
            raise ValueError(f"JSON file does not exist.: {self.dataset_json_path}")
        
        with open(self.dataset_json_path, 'r', encoding='utf-8') as f:
            dataset_info = json.load(f)
        
        train_pairs = dataset_info.get('train_pairs')
        test_pairs = dataset_info.get('test_pairs')

        if train_pairs is None or test_pairs is None:
            raise ValueError("The JSON file must contain the 'train_pairs' and 'test_pairs' fields.")

        train_matrices_tensor, train_latents_tensor, _ = self._build_tensors_from_pairs(train_pairs)
        val_matrices_tensor, val_latents_tensor, _ = self._build_tensors_from_pairs(test_pairs)
  
        return train_matrices_tensor, train_latents_tensor, val_matrices_tensor, val_latents_tensor
    
    def train_model(self, epochs=200, batch_size=32):

      
        train_matrices, train_latents, val_matrices, val_latents = self.load_dataset()
        
        train_dataset = torch.utils.data.TensorDataset(train_matrices, train_latents)
        train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        train_losses = []
        val_losses = []
        train_loss_components = {'mse': [], 'l1': []}
        val_loss_components = {'mse': [], 'l1': []}
        
        best_val_loss = float('inf')
        patience = 50
        patience_counter = 0
        
        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0
            epoch_components = {k: 0 for k in train_loss_components.keys()}
            num_batches = 0
            
            for batch_matrices, batch_latents in train_dataloader:
                batch_matrices = batch_matrices.to(self.device)
                batch_latents = batch_latents.to(self.device)
                
                batch_matrices = batch_matrices.view(-1, 1, 36, 36)
                
                self.optimizer.zero_grad()
                
                outputs = self.model(batch_matrices)
                loss, components = self.combined_loss(outputs, batch_latents)
                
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
            
            val_loss, val_components = self.evaluate_model(val_matrices, val_latents, batch_size)
            val_losses.append(val_loss)
            
            for k in val_loss_components:
                val_loss_components[k].append(val_components[k])
            
            self.scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'latent_dim': self.latent_dim,
                    'epoch': epoch,
                    'val_loss': val_loss,
                }, self.model_save_path)
                patience_counter = 0
            else:
                patience_counter += 1
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}]")
                print(f"  Train Loss: {avg_train_loss:.6f}")
                print(f"  Validation Loss: {val_loss:.6f} {'✓ Best' if val_loss == best_val_loss else ''}")
                print(f"  Train Components - MSE: {epoch_components['mse']/num_batches:.6f}, "
                      f"L1: {epoch_components['l1']/num_batches:.6f}")
                print(f"  Validation Components - MSE: {val_components['mse']:.6f}, "
                      f"L1: {val_components['l1']:.6f}")
                
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered: validation loss did not improve for {patience} epochs")
                break
        
        print(f"  Best validation loss: {best_val_loss:.6f}")
        print(f"  Model saved: {self.model_save_path}")
        
        return self.model_save_path
    
if __name__ == "__main__":
    
    trainer = MatrixToLatentTrainer()
    model_path = trainer.train_model(epochs=200, batch_size=32)
    
    print(f"\nTraining completed! Model saved at: {model_path}")
