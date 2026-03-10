# Limitation of Supervised Machine Learning in Identifying Topological Feature

## Structure

- `config.py`: project-level paths
- `requirements.txt`: Python dependencies
- `scripts/training/`: training code
- `scripts/generation/`: GBZ image generation
- `scripts/classification/`: GBZ classification 
- `scripts/domain_adaptation/`: Computation of the Wasserstein distance
- `sample/`: real-space Hamiltonian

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




## Notes

- Paths are configured through `config.py`.
- Large datasets, trained models, and generated outputs are not intended to be committed to the repository.
