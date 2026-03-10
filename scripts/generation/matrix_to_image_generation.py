import torch
import numpy as np
from PIL import Image
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from config import (
    IMAGE_AUTOENCODER_PATH,
    MATRIX_TO_LATENT_PATH,
    OUTPUT_IMAGES_DIR,
    SAMPLE_MATRIX_PATH,
)
from scripts.training.image_autoencoder import ImageAutoencoder
from scripts.training.matrix_to_latent import MatrixToLatentModel

class MatrixToLatentTester:
    def __init__(self, autoencoder_path, model_path, sample_matrix_path, output_dir):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        autoencoder_checkpoint = torch.load(autoencoder_path, map_location=self.device, weights_only=False)
        latent_dim = autoencoder_checkpoint.get('latent_dim', 256)
        self.autoencoder = ImageAutoencoder(latent_dim=latent_dim).to(self.device)
        self.autoencoder.load_state_dict(autoencoder_checkpoint['model_state_dict'])
        self.autoencoder.eval()  
      
        model_checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model = MatrixToLatentModel(latent_dim=latent_dim).to(self.device)
        self.model.load_state_dict(model_checkpoint['model_state_dict'])
        self.model.eval()  

        self.sample_matrix_path = sample_matrix_path
        self.sample_matrix = self.load_sample_matrix()

        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
    
    def load_sample_matrix(self):
        if not os.path.exists(self.sample_matrix_path):
            raise ValueError(f"Matrix file does not exist: {self.sample_matrix_path}")
        
        try:
            matrix = np.loadtxt(self.sample_matrix_path).astype(np.float32)
            if matrix.shape != (36, 36):
                raise ValueError(f"Matrix shape must be 36x36, got: {matrix.shape}")
            tensor = torch.tensor(matrix, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)
            print("Matrix loaded successfully")
            return tensor
        except Exception as e:
            print(f"Failed to load matrix: {e}")
            return None
    
    def test_model(self):
        if self.sample_matrix is None:
            print("Invalid matrix data, skipping inference")
            return
        
        with torch.no_grad():
            latent_vector = self.model(self.sample_matrix)  
           
            reconstructed_image = self.autoencoder.decode(latent_vector)  
        
            output_image = reconstructed_image[0, 0].cpu().numpy()
            image_array = (output_image * 255).clip(0, 255).astype(np.uint8)
            image = Image.fromarray(image_array, mode='L')

            output_image_path = os.path.join(self.output_dir, "reconstructed_image.png")
            image.save(output_image_path)
            print(f"Generated image saved to: {output_image_path}")
    
if __name__ == "__main__":
    autoencoder_model_path = str(IMAGE_AUTOENCODER_PATH)
    matrix_to_latent_model_path = str(MATRIX_TO_LATENT_PATH)
    sample_matrix_path = str(SAMPLE_MATRIX_PATH)
    output_dir = str(OUTPUT_IMAGES_DIR)

    tester = MatrixToLatentTester(autoencoder_model_path, matrix_to_latent_model_path, sample_matrix_path, output_dir)
    tester.test_model()
