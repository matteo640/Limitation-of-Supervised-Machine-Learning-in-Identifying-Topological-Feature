# GBZ_GNN

This repository contains code for image generation, classification, and domain adaptation experiments based on GBZ-related matrix-image paired data.

## Structure

- `config.py`: project-level paths
- `requirements.txt`: Python dependencies
- `scripts/training/`: training code
- `scripts/generation/`: generation and inference code
- `scripts/classification/`: image classification code
- `scripts/domain_adaptation/`: domain adaptation code
- `sample/`: example input files

## Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Dataset

The code expects the dataset under:

```text
GBZ_dataset/
  1/
  2/
  3/
  4/
```

Each folder should contain paired files such as:

```text
1.png
1.txt
2.png
2.txt
...
```

## Main Scripts

### Train image autoencoder

```bash
python scripts/training/image_autoencoder.py
```

### Train matrix-to-latent model

```bash
python scripts/training/matrix_to_latent.py
```

### Generate image from a matrix

```bash
python scripts/generation/matrix_to_image_generation.py
```

### Train image classifier

```bash
python scripts/classification/image_classifier.py
```

### Run domain adaptation experiment

```bash
python scripts/domain_adaptation/DA_w_disc_sinkhorn_12_3good_test.py
```

## Notes

- Paths are configured through `config.py`.
- Large datasets, trained models, and generated outputs are not intended to be committed to the repository.
