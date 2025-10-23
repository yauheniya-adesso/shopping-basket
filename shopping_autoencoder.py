#!/usr/bin/env python3
"""
shopping_autoencoder.py

Synthetic shopping-basket generator + autoencoder-based recommender for tech items.

Save as shopping_autoencoder.py and run:
    pip install numpy pandas scikit-learn tensorflow
    python shopping_autoencoder.py

Outputs:
 - Prints train/test losses and example recommendations
 - Saves small CSV of sample transactions and item latents to /tmp/
 - Saves the Keras model to /tmp/shopping_autoencoder_model
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

# Ensure reproducibility
np.random.seed(2025)


# -------------------------
# 1) Catalog and generator
# -------------------------
catalog = [
    "Laptop", "Desktop", "Gaming_GPU", "CPU", "Motherboard", "RAM_16GB", "RAM_32GB", "SSD_512GB", "SSD_1TB",
    "Monitor_24in", "Monitor_27in", "Keyboard", "Mouse", "Headset", "Webcam", "Router", "Switch", "Ethernet_Cable",
    "Power_Supply", "UPS", "3D_Printer", "3D_Filament_PLA", "3D_Filament_ABS", "Resin", "Printer_Enclosure", "Slicer_Software",
    "CAD_Software", "Tool_Kit", "Glue/Adhesive", "HDMI_Cable", "Desk", "Chair"
]
n_items = len(catalog)

# Archetype base probabilities (domain knowledge -> patterns)
archetype_probs = {
    "gaming_pc": {"Laptop":0.05,"Desktop":0.3,"Gaming_GPU":0.6,"CPU":0.5,"Motherboard":0.5,"RAM_32GB":0.4,"SSD_1TB":0.5,"Monitor_27in":0.4,"Power_Supply":0.6},
    "office_pc": {"Laptop":0.25,"Desktop":0.15,"CPU":0.4,"Motherboard":0.3,"RAM_16GB":0.4,"SSD_512GB":0.45,"Monitor_24in":0.35,"Keyboard":0.4,"Mouse":0.5},
    "3d_printer_hobbyist": {"3D_Printer":0.6,"3D_Filament_PLA":0.7,"Tool_Kit":0.45,"Printer_Enclosure":0.2,"Glue/Adhesive":0.25,"Slicer_Software":0.4},
    "home_office": {"Laptop":0.4,"Desk":0.25,"Chair":0.2,"Monitor_24in":0.2,"Router":0.15,"Ethernet_Cable":0.2},
    "networking": {"Router":0.5,"Switch":0.3,"Ethernet_Cable":0.6,"UPS":0.2}
}

def archetype_vector(arch_probs):
    vec = np.full(n_items, 0.02, dtype=float)  # small base chance for everything
    for i, item in enumerate(catalog):
        if item in arch_probs:
            vec[i] = arch_probs[item]
    return vec

archetype_vectors = {k: archetype_vector(v) for k, v in archetype_probs.items()}

def generate_transactions(n_transactions=5000):
    transactions = []
    archetypes = list(archetype_vectors.keys())
    arch_weights = [0.25, 0.25, 0.2, 0.2, 0.1]  # mix across archetypes
    for _ in range(n_transactions):
        arch = np.random.choice(archetypes, p=arch_weights)
        probs = archetype_vectors[arch].copy()
        probs = np.clip(probs + np.random.normal(0, 0.02, size=probs.shape), 0.0, 1.0)
        basket = (np.random.rand(n_items) < probs).astype(int)
        if basket.sum() == 0:  # force at least one item
            basket[np.random.randint(0, n_items)] = 1
        transactions.append(basket)
    return np.array(transactions, dtype=np.int32)

# -------------------------
# 2) Create dataset
# -------------------------
X = generate_transactions(6000)
df = pd.DataFrame(X, columns=catalog)

# Train/test split
X_train, X_test = train_test_split(X, test_size=0.15, random_state=42)

# -------------------------
# 3) Autoencoder (Keras)
# -------------------------
# This block requires tensorflow to be installed.
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, optimizers, losses, callbacks
except Exception as e:
    raise RuntimeError("TensorFlow/Keras not available. Install via `pip install tensorflow` and retry.") from e

# Model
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

es = callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1)

history = autoencoder.fit(
    X_train, X_train,
    epochs=80,
    batch_size=128,
    validation_split=0.1,
    callbacks=[es],
    verbose=1
)

train_loss = autoencoder.evaluate(X_train, X_train, verbose=0)
test_loss = autoencoder.evaluate(X_test, X_test, verbose=0)

# -------------------------
# 4) Recommendation functions
# -------------------------
def recommend_by_reconstruction(basket_vector, top_n=5):
    """
    Given a binary basket vector, predict reconstruction probabilities and recommend top_n items
    that are not yet present in the basket.
    Returns a list of (item_name, score).
    """
    probs = autoencoder.predict(basket_vector.reshape(1, -1))[0]
    probs = probs.copy()
    probs[basket_vector.astype(bool)] = -1.0  # exclude items already present
    top_idx = probs.argsort()[::-1][:top_n]
    return [(catalog[i], float(probs[i])) for i in top_idx]

# Item embeddings (encoder outputs for one-hot item)
one_hot = np.eye(n_items, dtype=np.float32)
item_latents = encoder.predict(one_hot)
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

# -------------------------
# 5) Quick evaluation
# -------------------------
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

# -------------------------
# 6) Show examples
# -------------------------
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

# -------------------------
# 7) Save artifacts
# -------------------------
out_dir = os.path.abspath(".")
os.makedirs(out_dir, exist_ok=True)
df.head(200).to_csv(os.path.join(out_dir, "sample_transactions.csv"), index=False)
np.save(os.path.join(out_dir, "item_latents.npy"), item_latents)
autoencoder.save(os.path.join(out_dir, "shopping_autoencoder_model.keras"))


print("\nSaved artifacts to:", out_dir)
print(" - sample_transactions.csv")
print(" - item_latents.npy")
print(" - shopping_autoencoder_model.keras/  (Keras model folder)")

# End of script
