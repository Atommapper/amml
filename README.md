# KUBQFormer: Supervised VAE for Molecular Glue Activity Prediction

This repository contains code for training and evaluating a supervised variational autoencoder (VAE) model to predict molecular glue activity in the DDB1–MG–CDK12–Cyclin K protein-protein interaction system.

## Overview

The model predicts pDC50 values (negative log of degradation DC50) for molecular glues targeting the DDB1-CDK12 interaction. It uses structural features from molecular dynamics simulations, including:
- DDB1–CDK12 interface distances
- Lysine–Ubiquitin (K-UBQ) distances

The architecture combines:
- A variational autoencoder (VAE) for feature reconstruction
- An attention-based regression head for pDC50 prediction

## Quick Start

### Requirements

The code requires Python 3.7+ and the following packages:
- pytorch
- numpy
- pandas
- scikit-learn
- scipy
- matplotlib
- tqdm

### Running the Model

All necessary code is contained in the Jupyter notebook `kubq_ensemble_regressor.251203.ipynb`. Simply open and run the notebook:

```bash
jupyter notebook kubq_ensemble_regressor.251203.ipynb
```

The notebook includes:
- Data loading 
- Model training with cross-validation
- Evaluation and visualization of results
- Generation of prediction plots

Code illustrating our data processing pipeline is presented in `data_preparation.ipynb`, but this notebook requires proprietary code and is not runnable.

## Repository Structure

### Main Files
- **`kubq_ensemble_regressor.251203.ipynb`**: Main notebook containing the complete workflow
- **`kubq_ensemble_regressor.py`**: Model class definition (`KUBQEnsembleRegressor`)
- **`modules.py`**: Neural network modules (encoder, decoder, attention layers)
- **`loss.py`**: Custom loss functions for training
- **`model_wrapper.py`**: Training wrapper and utilities
- **`glue_labels_split.csv`**: Experimental data with train/validation splits

### Data files
- **`data.tgz`**: once unpacked, contains all data files below
- **`interface_distances/`**: DDB1–CDK12 interface distance features (`.npy` files)
- **`ubq_lys_distances/`**: Lysine–Ubiquitin distance features (`.npy` files)
- **`res_pair_indices/`**: Residue pair indices for distance calculations

### Reference Files
- **`data_preparation.ipynb`**: Illustrates data preparation procedure (requires proprietary code, not runnable)

### Output Files
Generated during training/evaluation:
- `predicted_true_pdc50_transformer.png`: Predicted vs. true pDC50 scatter plot
- `latent_space_scatter_kubq-*.png`: Latent space visualizations
- `train_val_loss.png`: Training and validation loss curves
- `val_*_loss.png`: Individual loss component plots

## Data

The dataset includes 10 molecular glue systems derived from PDB structures:
- **Degraders**: 6TD3, 8BU1, 8BU2, 8BU5
- **Weak degraders**: 8BUG, 8BUT, 8BUN, 8BUR
- **Non-degraders**: 8BUD, 8BU9

Each system includes:
- Hamiltonian replica exchange MD (HREMD) simulation trajectories
- Experimental DC50 and EC50 values
- Structural features extracted from simulation frames

## Model Architecture

The `KUBQEnsembleRegressor` consists of:

1. **VAE Encoder**: Compresses input features to latent space
2. **VAE Decoder**: Reconstructs input features from latent representation
3. **Attention-based Regressor**: Predicts pDC50 from latent features

### Loss Function

Multi-component loss including:
- Reconstruction loss (MSE)
- Regression loss (pDC50 prediction)
- Regularization terms

## Training

The model uses:
- 50:50 train-validation split
- Cross-validation for hyperparameter tuning
- Adam optimizer

## Contact

For questions or issues, please open a GitHub issue or contact the authors.

## Notes

- This model is specifically trained for the DDB1-CDK12 PPI system and this chemical series

