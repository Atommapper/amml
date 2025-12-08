# Model card — supervised VAE for DDB1–MG–CDK12–Cyclin K

## Intended use
Rank molecular glues by predicted pDC50 under a fixed simulation/feature-extraction protocol.

## Out of scope
Not applicable for other chemotypes or DDB1-CDK12 PPIs; not for clinical prediction.

## Data

HREMD frames from ten PDB-derived DDB1–MG–CDK12–CycK systems and experimentally measured pDC50 values

## Features

- DDB1–CDK12 Ca-Ca interface distances
- Lys–Rbx1 distances as proxy for UBQ-ubiquitination site distances
- Default inference uses *nsamp*=128 randomly selected HREMD frames

## Model

Supervised variational autoencoder with attention-based regression head and mean pooling over frames.
Architecture detailed in Methods.
Hyperparameters in Jupyter notebook.

## Training & evaluation

- Primary 50:50 train–test split plus 20 random 70:30 splits
- Evaluated on *R^2* for held-out and cross-validation performance

## Limitations
- CRL context is approximated via superposition
- Generalization beyond this chemical series/PPI is not expected without retraining/additional data

## Compute & software
- Amber and MOE for simulations. Reproducibility artifacts provided in Supporting Information.

## Access
- Code and parameter files are provided in the git repository.