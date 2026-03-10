import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from PIL import Image
import ot  
from pathlib import Path

_LOCAL_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_LOCAL_PROJECT_ROOT) not in sys.path:
    sys.path.append(str(_LOCAL_PROJECT_ROOT))
from config import PROJECT_ROOT

class FeatureExtractor(nn.Module):
    def __init__(self, feature_dim=256):
        super(FeatureExtractor, self).__init__()
        self.feature_dim = feature_dim
        
        input_dim = 2 * 36 * 36
        
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
    def forward(self, x):
        return self.encoder(x)

class DomainClassifier(nn.Module):
    def __init__(self, feature_dim=256):
        super(DomainClassifier, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)  
        )

    def forward(self, x):
        return self.classifier(x)

class TaskPredictor(nn.Module):
    def __init__(self, feature_dim=256):
        super(TaskPredictor, self).__init__()
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 4 * 4 * 128),
            nn.ReLU(),
            nn.Unflatten(1, (128, 4, 4)),
            
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            
            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        image = self.decoder(x) 
        return image.view(image.size(0), -1)  

class GradientReverseLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, lambda_grl=1.0):
        ctx.lambda_grl = lambda_grl
        return input.view_as(input)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_grl, None

class GradientReversal(nn.Module):
    def __init__(self, lambda_grl=1.0):
        super().__init__()
        self.lambda_grl = lambda_grl
    
    def set_lambda(self, lambda_grl):
        self.lambda_grl = lambda_grl
    
    def forward(self, x):
        return GradientReverseLayer.apply(x, self.lambda_grl)

def compute_wasserstein_distance(source_features, target_features, reg=1.0, max_iter=2000, warn=True):

    if isinstance(source_features, torch.Tensor):
        source_features = source_features.detach().cpu().numpy()
    if isinstance(target_features, torch.Tensor):
        target_features = target_features.detach().cpu().numpy()
  
    source_features = (source_features - source_features.mean(axis=0)) / (source_features.std(axis=0) + 1e-8)
    target_features = (target_features - target_features.mean(axis=0)) / (target_features.std(axis=0) + 1e-8)
    
    # Euclidean distance
    source_features_expanded = source_features[:, np.newaxis, :]  
    target_features_expanded = target_features[np.newaxis, :, :]  
    distance_matrix = np.sqrt(np.sum((source_features_expanded - target_features_expanded) ** 2, axis=2))
    
    source_weights = np.ones(len(source_features)) / len(source_features)
    target_weights = np.ones(len(target_features)) / len(target_features)
    
    # Sinkhorn's algorithm
    try:
        result = ot.sinkhorn2(
            source_weights, target_weights, distance_matrix, 
            reg=reg, numItermax=max_iter, warn=warn, log=True
        )
        
        if isinstance(result, tuple):
            wasserstein_distance, log = result
            if log.get('niter', 0) >= max_iter - 1:
                if reg < 2.0:
                    result2 = ot.sinkhorn2(
                        source_weights, target_weights, distance_matrix,
                        reg=reg * 1.5, numItermax=max_iter, warn=False, log=True
                    )
                    if isinstance(result2, tuple):
                        wasserstein_distance2, log2 = result2
                        if log2.get('niter', max_iter) < max_iter - 1:
                            wasserstein_distance = wasserstein_distance2  
        else:
            wasserstein_distance = result
        
        if np.isnan(wasserstein_distance) or np.isinf(wasserstein_distance):
            raise RuntimeError("Wasserstein distance is NaN or Inf")
    except Exception as e:
        raise RuntimeError(f"Sinkhorn failed when computing Wasserstein distance: {e}") from e
    
    return float(wasserstein_distance)

def train(source_matrices, target_matrices, source_images, feature_extractor, domain_classifier, 
          task_predictor, grl, optimizer, device, lambda_task=1.0, lambda_wasserstein=0.7, 
          lambda_domain=1.0):

    feature_extractor.train()
    domain_classifier.train()
    task_predictor.train()

    optimizer.zero_grad()

    source_features = feature_extractor(source_matrices)
    target_features = feature_extractor(target_matrices)

    source_predicted_images = task_predictor(source_features)  
    task_loss = F.mse_loss(source_predicted_images, source_images)

    source_features_grl = grl(source_features)  
    target_features_grl = grl(target_features)
    
    source_domain_preds = domain_classifier(source_features_grl)  
    target_domain_preds = domain_classifier(target_features_grl)  
    
    source_labels = torch.zeros(source_domain_preds.size(0), 1).to(device)
    target_labels = torch.ones(target_domain_preds.size(0), 1).to(device)
    
    domain_loss = (
        F.binary_cross_entropy_with_logits(source_domain_preds, source_labels) +
        F.binary_cross_entropy_with_logits(target_domain_preds, target_labels)
    ) / 2

    wasserstein_dist = compute_wasserstein_distance(source_features, target_features, reg=0.5, max_iter=5000, warn=True)
    wasserstein_loss = torch.tensor(wasserstein_dist, dtype=torch.float32, device=device)

    total_loss = (
        lambda_task * task_loss + 
        lambda_wasserstein * wasserstein_loss + 
        lambda_domain * domain_loss
    )
    
    total_loss.backward()
    
    torch.nn.utils.clip_grad_norm_(feature_extractor.parameters(), max_norm=1.0)
    torch.nn.utils.clip_grad_norm_(task_predictor.parameters(), max_norm=1.0)
    torch.nn.utils.clip_grad_norm_(domain_classifier.parameters(), max_norm=1.0)
    
    optimizer.step()

    with torch.no_grad():
        source_probs = torch.sigmoid(source_domain_preds)
        target_probs = torch.sigmoid(target_domain_preds)
        source_correct = (source_probs < 0.5).sum().item()
        target_correct = (target_probs >= 0.5).sum().item()
        total_correct = source_correct + target_correct
        total_samples = source_domain_preds.size(0) + target_domain_preds.size(0)

    return total_loss.item(), task_loss.item(), domain_loss.item(), wasserstein_loss.item(), total_correct, total_samples

def load_data():

    dataset_root = os.path.join(PROJECT_ROOT, "GBZ_dataset")
    source_dirs = [
        os.path.join(dataset_root, "1"),
        os.path.join(dataset_root, "2"),
    ]
    target_dir = os.path.join(dataset_root, "3")
    
    source_matrices = []
    source_images = []
    target_matrices = []
    
    for source_dir in source_dirs:
        print(f"\nLoading source folder: {source_dir}")
        if not os.path.isdir(source_dir):
            print(f"Source folder does not exist, skipped: {source_dir}")
            continue
        png_files = sorted([f for f in os.listdir(source_dir) if f.lower().endswith(".png")])
        loaded_count = 0
        for png_file in png_files:
            image_path = os.path.join(source_dir, png_file)
            matrix_path = os.path.join(source_dir, png_file.replace(".png", ".txt"))
            if not os.path.exists(matrix_path):
                continue
            try:
                image = Image.open(image_path).convert('L')
                image = image.resize((64, 64), Image.LANCZOS)
                image_array = np.array(image, dtype=np.float32) / 255.0
                
                matrix = np.loadtxt(matrix_path).astype(np.float32)
                if matrix.shape != (36, 36):
                    continue
                binary_mask = (matrix != 0).astype(np.float32)
                source_matrices.append(np.stack([matrix, binary_mask], axis=0))
                source_images.append(image_array.flatten())
                loaded_count += 1
            except Exception:
                continue
        print(f"  Loaded {loaded_count} source pairs")
    
    print(f"\nLoading target folder: {target_dir}")
    if not os.path.isdir(target_dir):
        raise FileNotFoundError(f"Target folder not found: {target_dir}")
    target_txt_files = sorted([f for f in os.listdir(target_dir) if f.lower().endswith(".txt")])
    loaded_target = 0
    for txt_file in target_txt_files:
        matrix_path = os.path.join(target_dir, txt_file)
        try:
            matrix = np.loadtxt(matrix_path).astype(np.float32)
            if matrix.shape != (36, 36):
                continue
            binary_mask = (matrix != 0).astype(np.float32)
            target_matrices.append(np.stack([matrix, binary_mask], axis=0))
            loaded_target += 1
        except Exception:
            continue
    print(f"  Loaded {loaded_target} target matrices")
    
    source_matrices_tensor = torch.tensor(np.array(source_matrices), dtype=torch.float32)
    source_images_tensor = torch.tensor(np.array(source_images), dtype=torch.float32)
    target_matrices_tensor = torch.tensor(np.array(target_matrices), dtype=torch.float32)
    
    print(f"\n Dataset loading completed:")
    print(f"   Source: {len(source_matrices)} pairs (matrix + image)")
    print(f"   Target: {len(target_matrices)} matrices")

    return source_matrices_tensor, target_matrices_tensor, source_images_tensor, dataset_root

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    source_matrices, target_matrices, source_images, record_path = load_data()
    
    source_matrices = source_matrices.view(-1, 2, 36, 36)
    target_matrices = target_matrices.view(-1, 2, 36, 36)
    
    source_matrices = source_matrices.to(device)
    target_matrices = target_matrices.to(device)
    source_images = source_images.to(device)
    
    feature_dim = 256
    feature_extractor = FeatureExtractor(feature_dim=feature_dim).to(device)
    domain_classifier = DomainClassifier(feature_dim=feature_dim).to(device)
    task_predictor = TaskPredictor(feature_dim=feature_dim).to(device)
    grl = GradientReversal(lambda_grl=1.0).to(device)
    
    optimizer = optim.Adam(
        list(feature_extractor.parameters()) + 
        list(domain_classifier.parameters()) + 
        list(task_predictor.parameters()),
        lr=1e-4, weight_decay=1e-4
    )
    
    source_dataset = torch.utils.data.TensorDataset(source_matrices, source_images)
    target_dataset = torch.utils.data.TensorDataset(target_matrices)
    
    batch_size = 32
    source_loader = torch.utils.data.DataLoader(source_dataset, batch_size=batch_size, shuffle=True)
    target_loader = torch.utils.data.DataLoader(target_dataset, batch_size=batch_size, shuffle=True)
   
    epochs = 400
    lambda_task = 5.0  
    lambda_wasserstein = 0.05 
    lambda_domain = 1.0 
    lambda_grl_max = 1.0 
    
    history = {
        'task_loss': [],
        'domain_loss': [],
        'wasserstein_loss': [],
        'total_loss': [],
        'lambda_grl': []  
    }
    
    for epoch in range(epochs):
        progress = epoch / max(epochs - 1, 1)
        k = 18
        sigmoid_value = 1 / (1 + np.exp(-k * (progress - 0.4)))
        sigmoid_min = 1 / (1 + np.exp(-k * (0 - 0.4)))
        sigmoid_max = 1 / (1 + np.exp(-k * (1 - 0.4)))
        normalized_sigmoid = (sigmoid_value - sigmoid_min) / (sigmoid_max - sigmoid_min)
        current_lambda_grl = lambda_grl_max * normalized_sigmoid
        
        grl.set_lambda(current_lambda_grl)
        
        epoch_task_loss = 0
        epoch_domain_loss = 0
        epoch_wasserstein_loss = 0
        epoch_total_loss = 0
        epoch_domain_acc_correct = 0
        epoch_domain_acc_total = 0
        num_batches = 0
        
        source_iter = iter(source_loader)
        target_iter = iter(target_loader)
        min_len = min(len(source_loader), len(target_loader))
        
        for batch_idx in range(min_len):
            try:
                source_batch_matrices, source_batch_images = next(source_iter)
                target_batch_matrices = next(target_iter)[0]
            except StopIteration:
                break
            
            total_loss, task_loss, domain_loss, wasserstein_loss, batch_domain_correct, batch_domain_total = train(
                source_batch_matrices, target_batch_matrices, source_batch_images,
                feature_extractor, domain_classifier, task_predictor, grl,
                optimizer, device, lambda_task, lambda_wasserstein, lambda_domain
            )
            
            epoch_task_loss += task_loss
            epoch_domain_loss += domain_loss
            epoch_wasserstein_loss += wasserstein_loss
            epoch_total_loss += total_loss
            num_batches += 1
            epoch_domain_acc_correct += batch_domain_correct
            epoch_domain_acc_total += batch_domain_total
        
        history['task_loss'].append(epoch_task_loss / num_batches)
        history['domain_loss'].append(epoch_domain_loss / num_batches)
        history['wasserstein_loss'].append(epoch_wasserstein_loss / num_batches)
        history['total_loss'].append(epoch_total_loss / num_batches)
        history['lambda_grl'].append(current_lambda_grl)
        history.setdefault('domain_accuracy', []).append(
            epoch_domain_acc_correct / max(epoch_domain_acc_total, 1)
        )
        
        if (epoch + 1) % 10 == 0:
            domain_acc_epoch = epoch_domain_acc_correct / max(epoch_domain_acc_total, 1)
            task_contrib = lambda_task * history['task_loss'][-1]
            wasserstein_contrib = lambda_wasserstein * history['wasserstein_loss'][-1]
            domain_contrib = lambda_domain * history['domain_loss'][-1]
            
            print(f"\nEpoch [{epoch+1}/{epochs}]")
            print(f"  Lambda_GRL: {current_lambda_grl:.4f}")
            print(f"  Task Loss (matrix->image): {history['task_loss'][-1]:.6f} (contribution: {task_contrib:.6f})")
            print(f"  Domain Classification Loss: {history['domain_loss'][-1]:.6f} (contribution: {domain_contrib:.6f})")
            print(f"  Domain Classification Accuracy: {domain_acc_epoch*100:.2f}%")
            print(f"  Wasserstein Distance: {history['wasserstein_loss'][-1]:.6f} (contribution: {wasserstein_contrib:.6f})")
            print(f"  Total Loss: {history['total_loss'][-1]:.6f}")
            print(f"  Loss Composition: task={task_contrib/history['total_loss'][-1]*100:.1f}%, "
                  f"Wasserstein={wasserstein_contrib/history['total_loss'][-1]*100:.1f}%, "
                  f"domain={domain_contrib/history['total_loss'][-1]*100:.1f}%")
    
    model_dir = PROJECT_ROOT / "models" / "domain_adaptaion"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "domain_adaptaion.pth"
    torch.save({
        'feature_extractor': feature_extractor.state_dict(),
        'task_predictor': task_predictor.state_dict(),
        'domain_classifier': domain_classifier.state_dict(),
        'lambda_task': lambda_task,
        'lambda_wasserstein': lambda_wasserstein,
        'lambda_domain': lambda_domain,
        'lambda_grl_max': lambda_grl_max,
        'history': history
    }, str(model_path))
    print(f"\nModel saved to: {model_path}")
    
if __name__ == '__main__':
    main()
