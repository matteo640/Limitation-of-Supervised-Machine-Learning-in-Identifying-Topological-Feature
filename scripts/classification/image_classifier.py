import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset, random_split, WeightedRandomSampler
import numpy as np
import os
import sys
from pathlib import Path
from sklearn.metrics import accuracy_score
from PIL import Image
import torchvision.transforms as transforms
import random

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from config import DATASET_DIR, PROJECT_ROOT as CONFIG_PROJECT_ROOT

class ImageDataset(Dataset):
    
    def __init__(self, data_dir, label, image_size=512):

        self.data_dir = data_dir
        self.label = label
        self.image_size = image_size
        self.png_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.png')])
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])
        
    def __len__(self):
        return len(self.png_files)
    
    def __getitem__(self, idx):
        png_file = self.png_files[idx]
        png_path = os.path.join(self.data_dir, png_file)
        
        try:
            image = Image.open(png_path)
            
            image_tensor = self.transform(image)  
            
            image_np = image_tensor.squeeze().numpy()

            threshold = 0.95
            image_np = np.where(image_np > threshold, 0.0, 1.0)

            image_tensor = torch.from_numpy(image_np).unsqueeze(0).float()
            
            label_tensor = torch.tensor(self.label, dtype=torch.long)
            
            return image_tensor, label_tensor
        except Exception as e:
            print(f"Error loading image {png_file}: {e}")
            image_tensor = torch.zeros(1, self.image_size, self.image_size)
            label_tensor = torch.tensor(self.label, dtype=torch.long)
            return image_tensor, label_tensor


class ImageClassifier(nn.Module):
    
    def __init__(self, input_size=512):
        super(ImageClassifier, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),  
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(4, 4),  

            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1), 
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), 
            
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1), 
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), 
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1), 
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1), 
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(128 * 4 * 4, 256),  
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),  
            nn.Dropout(0.4),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 2)  
        )

        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1) 
        x = self.classifier(x)
        return x


class ImageClassifierTrainer:
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        model_dir = CONFIG_PROJECT_ROOT / 'models' / 'classifier'
        model_dir.mkdir(parents=True, exist_ok=True)
        self.model_save_path = str(model_dir / 'image_classifier.pth')
        print(f"Model will be saved to: {self.model_save_path}")
        
        self.model = ImageClassifier().to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=0.0001, weight_decay=1e-3)
        self.criterion = nn.CrossEntropyLoss()
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=8, verbose=True, min_lr=1e-7
        )
    
    def train_epoch(self, dataloader):
        self.model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        num_batches = 0
        
        for images, labels in dataloader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
    
            outputs = torch.clamp(outputs, min=-10, max=10)
            
            loss = self.criterion(outputs, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            num_batches += 1
        
        
        avg_loss = running_loss / num_batches
        accuracy = accuracy_score(all_labels, all_preds)
        
        return avg_loss, accuracy
    
    def validate(self, dataloader):
        self.model.eval()  
        
        running_loss = 0.0
        all_preds = []
        all_labels = []
        num_batches = 0
        
        with torch.no_grad(): 
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)

                outputs = torch.clamp(outputs, min=-10, max=10)
                loss = self.criterion(outputs, labels)
                running_loss += loss.item()
                
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                num_batches += 1
        
        
        avg_loss = running_loss / num_batches
        accuracy = accuracy_score(all_labels, all_preds)
        
        return avg_loss, accuracy, all_preds, all_labels
    
    def train(self, epochs=10, batch_size=32, train_ratio=0.8):
        random.seed(42)
        torch.manual_seed(42)
        np.random.seed(42)
        
        train_full_dataset_1 = ImageDataset(str(DATASET_DIR / '1'), label=0)
        train_full_dataset_2 = ImageDataset(str(DATASET_DIR / '2'), label=0)
        train_full_dataset_3 = ImageDataset(str(DATASET_DIR / '3'), label=1)

        num_samples_1 = min(256, len(train_full_dataset_1))
        num_samples_2 = min(256, len(train_full_dataset_2))
        
        if len(train_full_dataset_1) > num_samples_1:
            indices_1 = random.sample(range(len(train_full_dataset_1)), num_samples_1)
            train_dataset_1 = Subset(train_full_dataset_1, indices_1)
        else:
            train_dataset_1 = train_full_dataset_1
        
        if len(train_full_dataset_2) > num_samples_2:
            indices_2 = random.sample(range(len(train_full_dataset_2)), num_samples_2)
            train_dataset_2 = Subset(train_full_dataset_2, indices_2)
        else:
            train_dataset_2 = train_full_dataset_2
        
        train_dataset_3 = train_full_dataset_3

        dataset_label_0 = ConcatDataset([train_dataset_1, train_dataset_2])
        
        len_label_0 = len(dataset_label_0)
        train_len_0 = int(len_label_0 * train_ratio)
        val_len_0 = len_label_0 - train_len_0
        
        train_label_0, val_label_0 = random_split(
            dataset_label_0, [train_len_0, val_len_0]
        )
        
        len_label_1 = len(train_dataset_3)
        train_len_1 = int(len_label_1 * train_ratio)
        val_len_1 = len_label_1 - train_len_1
        
        train_label_1, val_label_1 = random_split(
            train_dataset_3, [train_len_1, val_len_1]
        )

        train_dataset = ConcatDataset([train_label_0, train_label_1])
        val_dataset = ConcatDataset([val_label_0, val_label_1])
        train_labels = []
        for i in range(len(train_dataset)):
            _, label = train_dataset[i]
            train_labels.append(label.item())
        train_labels = np.array(train_labels)
        
        class_counts = np.bincount(train_labels)
        class_weights = 1.0 / class_counts
        sample_weights = class_weights[train_labels]
        train_sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler)
        
        val_batch_size = max(batch_size, 128)  
        val_loader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=True, 
                               num_workers=0, pin_memory=False,
                               generator=torch.Generator().manual_seed(42))

        train_losses = []
        train_accuracies = []
        val_losses = []
        val_accuracies = []
        
        best_val_loss = float('inf')
        best_val_acc = 0.0
        patience = 15
        patience_counter = 0
        
        print(f"\nStart training for {epochs} epochs...")
        print(f"Batch size: {batch_size}")
        
        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(train_loader)
 
            val_loss, val_acc, _, _ = self.validate(val_loader)

            self.scheduler.step(val_loss)
            
            train_losses.append(train_loss)
            train_accuracies.append(train_acc)
            val_losses.append(val_loss)
            val_accuracies.append(val_acc)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                patience_counter = 0
                torch.save(self.model.state_dict(), self.model_save_path)
                best_epoch = epoch + 1
            else:
                patience_counter += 1

            print(f"Epoch [{epoch+1}/{epochs}]")
            print(f"  Train Loss: {train_loss:.6f}, Train Accuracy: {train_acc:.4f}")
            print(f"  Validation Loss: {val_loss:.6f}, Validation Accuracy: {val_acc:.4f}")
            print(f"  Best Validation Loss: {best_val_loss:.6f} (Epoch {best_epoch})")
            
            if patience_counter >= patience:
                print(f"\nEarly stopping: no improvement for {patience} epochs")
                break
        
        print("\n")
        print("Training completed!")
        print(f"Best Validation Loss: {best_val_loss:.6f} (Epoch {best_epoch})")
        print(f"Best Validation Accuracy: {best_val_acc:.4f}")

        return train_losses, train_accuracies, val_losses, val_accuracies


if __name__ == "__main__":
    trainer = ImageClassifierTrainer()
    trainer.train(epochs=18, batch_size=32, train_ratio=0.8)
