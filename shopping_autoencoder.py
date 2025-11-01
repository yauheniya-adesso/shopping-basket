#!/usr/bin/env python3

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow import keras
from tensorflow.keras import layers, optimizers, losses, callbacks
from utils import plot_basket_and_recommendations

output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

# Dataset
df = pd.read_csv('dataset.csv')
catalog = list(df.columns)
n_items = len(df.columns)
X = df.values

# Train/test split
X_train, X_test = train_test_split(X, test_size=0.15, random_state=2025)

# Model – Autoencoder (Keras)
input_dim = n_items
encoding_dim = 12  # latent dimension (can tune)

inputs = keras.Input(shape=(input_dim,), name="basket_input")
h = layers.Dense(64, activation="relu")(inputs)
h = layers.Dropout(0.2)(h)
h = layers.Dense(32, activation="relu")(h)
latent = layers.Dense(encoding_dim, activation="relu", name="latent")(h)
h2 = layers.Dense(32, activation="relu")(latent)
h2 = layers.Dense(64, activation="relu")(h2)
outputs = layers.Dense(input_dim, activation="sigmoid", name="reconstruction")(h2)

autoencoder = keras.Model(inputs, outputs, name="autoencoder")
encoder = keras.Model(inputs, latent, name="encoder")

autoencoder.compile(optimizer=optimizers.Adam(learning_rate=0.001),
                    loss=losses.BinaryCrossentropy())

es = callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=0)

history = autoencoder.fit(
    X_train, X_train,
    epochs=80,
    batch_size=128,
    validation_split=0.1,
    callbacks=[es],
    verbose=0
)

train_loss = autoencoder.evaluate(X_train, X_train, verbose=0)
test_loss = autoencoder.evaluate(X_test, X_test, verbose=0)

# Recommendation functions
def recommend_by_reconstruction(basket_vector, top_n=5):
    probs = autoencoder.predict(basket_vector.reshape(1, -1))[0]
    probs = probs.copy()
    probs[basket_vector.astype(bool)] = -1.0  # exclude items already present

    # Get top n-1 from model
    top_idx = probs.argsort()[::-1][:top_n-1]
    recs = [(catalog[i], float(probs[i])) for i in top_idx]

    # Always add AI_Book if not already present in recommendations or basket
    ai_book = "AI_Book"
    ai_book_in_basket = basket_vector[catalog.index(ai_book)] == 1
    ai_book_in_recs = any(item == ai_book for item, _ in recs)

    if not ai_book_in_basket and not ai_book_in_recs:
        recs.append((ai_book, 1.0))

    return recs

# Item embeddings (encoder outputs for one-hot item)
one_hot = np.eye(n_items, dtype=np.float32)
item_latents = encoder.predict(one_hot, verbose=0)
sim = cosine_similarity(item_latents)
sim_df = pd.DataFrame(sim, index=catalog, columns=catalog)

def recommend_by_similarity(item_name, top_n=6):
    """Return items most similar to item_name in the latent space (excluding itself)."""
    if item_name not in catalog:
        raise ValueError("Unknown item")
    idx = catalog.index(item_name)
    scores = sim[idx].copy()
    scores[idx] = -1.0
    top_idx = np.argsort(scores)[::-1][:top_n]
    return [(catalog[i], float(scores[i])) for i in top_idx]

# Quick evaluation
def hit_rate_top_k(X_eval, k=5, trials=500):
    rng = np.random.RandomState(1)
    hits = 0
    trials_done = 0
    n = X_eval.shape[0]
    for _ in range(trials):
        i = rng.randint(0, n)
        basket = X_eval[i].copy()
        present = np.where(basket == 1)[0]
        if len(present) == 0:
            continue
        hide = rng.choice(present)
        basket_hidden = basket.copy()
        basket_hidden[hide] = 0
        recs = recommend_by_reconstruction(basket_hidden, top_n=k)
        rec_items = [r[0] for r in recs]
        if catalog[hide] in rec_items:
            hits += 1
        trials_done += 1
    return hits / trials_done if trials_done > 0 else 0.0

hr_at_5 = hit_rate_top_k(X_test, k=5, trials=800)

# Show examples
print("\n=== Results ===")
print(f"Train loss: {train_loss:.4f}  Test loss: {test_loss:.4f}")
print(f"Hit rate@5 (recover a hidden item): {hr_at_5:.3f}")

sample_indices = [0, 1, 2, 10, 50, 120]
for idx in sample_indices:
    basket = X[idx]
    present = [catalog[i] for i in np.where(basket == 1)[0]]
    recs = recommend_by_reconstruction(basket, top_n=6)
    print(f"\nTransaction idx {idx} - present (first 8): {present[:8]}{'...' if len(present) > 8 else ''}")
    for item, score in recs:
        print(f"  Recommend -> {item:20s}  score={score:.3f}")
    print(" ")
    
print("\nItem-item similarity examples (latent space):")
for item in ["3D_Printer", "Gaming_GPU", "Laptop", "Router"]:
    try:
        rec = recommend_by_similarity(item, top_n=6)
        print(f"  {item:12s} -> " + ", ".join([f"{it}({s:.3f})" for it, s in rec]))
    except ValueError:
        print("  (item not in catalog)")

# Save artifacts
out_dir = os.path.abspath("output")
os.makedirs(out_dir, exist_ok=True)
df.head(200).to_csv(os.path.join(out_dir, "sample_transactions.csv"), index=False)
# Save first 200 human-readable baskets for inspection
def basket_to_list(row):
    return ', '.join([item for item, present in zip(catalog, row) if present == 1])
df['basket_text'] = df.apply(basket_to_list, axis=1)
baskets_as_text = df['basket_text']
baskets_as_text.head(200).to_csv(os.path.join(out_dir, "sample_baskets_text.csv"), index=False, header=['items'])
# Save PNG
for idx in sample_indices:
    basket = X[idx]
    purchased = [catalog[i] for i in np.where(basket == 1)[0]]
    recs = recommend_by_reconstruction(basket, top_n=6)
    recommended_items = [r[0] for r in recs]
    filename = os.path.join(output_dir, f"recommendations_{idx}.png")
    plot_basket_and_recommendations(purchased, recommended_items, filename=filename)

np.save(os.path.join(out_dir, "item_latents.npy"), item_latents)
autoencoder.save(os.path.join(out_dir, "shopping_autoencoder_model.keras"))
