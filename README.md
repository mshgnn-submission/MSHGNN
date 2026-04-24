# MSHGNN

Official code repository for the anonymous submission: **MSHGNN**.

This repository contains three experiment notebooks for the benchmark heterogeneous graph datasets **DBLP**, **IMDB**, and **ACM**.  
Datasets are downloaded automatically when running the notebooks, and experiment results are saved as CSV files in the `results/` directory.

## Repository Structure

```text
MSHGNN/
├── MSHGNN_ACM.ipynb      # Experiments on ACM
├── MSHGNN_DBLP.ipynb     # Experiments on DBLP
├── MSHGNN_IMDB.ipynb     # Experiments on IMDB
├── models.py             # Model definitions
├── utils.py              # Utility functions
├── datasets/             # Automatically downloaded datasets
├── results/              # Generated CSV experiment results
└── README.md
```

## Environment Setup (macOS / Apple Silicon)

We recommend using **Conda** with **Python 3.11**.

### Install dependencies

```bash
pip install -r requirements-mac.txt
pip install torch_sparse torch_scatter -f https://data.pyg.org/whl/torch-2.1.2+cpu.html
```

## Anonymous Submission

This repository is released for peer-review purposes.
All identifying information has been removed.