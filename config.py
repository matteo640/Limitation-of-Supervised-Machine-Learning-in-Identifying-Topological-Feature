from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_ROOT / "GBZ_dataset"
DATASET_SPLIT_DIR = PROJECT_ROOT / "dataset_splitting"

MODELS_DIR = PROJECT_ROOT / "models"
IMAGE_AUTOENCODER_DIR = MODELS_DIR / "image_autoencoder"
MATRIX_TO_LATENT_DIR = MODELS_DIR / "matrix_to_latent"

IMAGE_AUTOENCODER_PATH = IMAGE_AUTOENCODER_DIR / "image_autoencoder.pth"
MATRIX_TO_LATENT_PATH = MATRIX_TO_LATENT_DIR / "matrix_to_latent_model.pth"

SAMPLE_MATRIX_PATH = PROJECT_ROOT / "sample" / "sample.txt"
OUTPUT_IMAGES_DIR = PROJECT_ROOT / "output_images"
