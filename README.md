# Shopping Basket Autoencoder

This project applies unsupervised learning to shopping basket analysis using a neural network autoencoder.
It learns co-purchase patterns between technology products and recommends additional items that might interest a buyer.

## Overview

An autoencoder is trained to reconstruct binary purchase vectors representing baskets of products.
The network compresses each basket into a latent space and then reconstructs it, forcing the model to learn meaningful product associations.

Two kinds of recommendations are supported:

1. Reconstruction-based – predict which items are most likely missing from a basket.

2. Latent-similarity-based – compute cosine similarity between item embeddings to find products used in similar contexts.

## Synthetic Data

The script generates artificial transactions for categories such as computers, 3D printers, networking gear, and peripherals.
Each transaction is sampled from probabilistic “archetypes” like:

- gaming PC builders

- office users

- 3D printer hobbyists

- home office setups

- networking professionals

This yields realistic patterns of co-purchased items.

## Model Architecture

Input: binary vector (one entry per product)

Encoder: dense layers down to a 12-dimensional latent representation

Decoder: mirrors the encoder to reconstruct the basket

Hidden activations: ReLU

Output activation: Sigmoid

Loss: Binary cross-entropy

Optimizer: Adam

Regularization: Dropout and early stopping

## Evaluation

The model is evaluated using hit-rate@5:

- Hide one item from a test basket.

- Predict the top five likely items.

- Count a hit if the hidden item appears among them.

This measures how well the model recovers missing items.

## Outputs

Running the script produces:

- `sample_transactions.csv` – generated transaction data

- `item_latents.npy` – learned item embeddings

- `shopping_autoencoder_model.keras` – trained model file

Console printouts of recommendation examples and latent-space item similarities

## Usage

```bash
pip install -r requirements.txt
python shopping_autoencoder.py
```

The script will generate data, train the model, print example recommendations, and save artifacts in the output directory.

## Results

Below are some examples of model outputs showing purchased items and recommendations.

### Example 1
![Example Results](./output/recommendations_0.png)


### Example 2
![Example Results](./output/recommendations_2.png)

### Example 3
![Example Results](./output/recommendations_120.png)
