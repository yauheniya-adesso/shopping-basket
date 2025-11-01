import numpy as np
import pandas as pd

catalog = [
    "Laptop", "Desktop", "Gaming_GPU", "CPU", "Motherboard", "RAM_16GB", "RAM_32GB", "SSD_512GB", "SSD_1TB",
    "Monitor_24in", "Monitor_27in", "Keyboard", "Mouse", "Headset", "Webcam", "Router", "Switch", "Ethernet_Cable",
    "Power_Supply", "UPS", "3D_Printer", "3D_Filament_PLA", "3D_Filament_ABS", "Resin", "Printer_Enclosure", "Slicer_Software",
    "CAD_Software", "Tool_Kit", "Glue_Adhesive", "HDMI_Cable", "Desk", "Chair", "AI_Book"
]
n_items = len(catalog)

archetype_probs = {
    "gaming_pc": {"Laptop":0.05,"Desktop":0.3,"Gaming_GPU":0.6,"CPU":0.5,"Motherboard":0.5,"RAM_32GB":0.4,"SSD_1TB":0.5,"Monitor_27in":0.4,"Power_Supply":0.6},
    "office_pc": {"Laptop":0.25,"Desktop":0.15,"CPU":0.4,"Motherboard":0.3,"RAM_16GB":0.4,"SSD_512GB":0.45,"Monitor_24in":0.35,"Keyboard":0.4,"Mouse":0.5},
    "3d_printer_hobbyist": {"3D_Printer":0.6,"3D_Filament_PLA":0.7,"Tool_Kit":0.45,"Printer_Enclosure":0.2,"Glue_Adhesive":0.25,"Slicer_Software":0.4},
    "home_office": {"Laptop":0.4,"Desk":0.25,"Chair":0.2,"Monitor_24in":0.2,"Router":0.15,"Ethernet_Cable":0.2},
    "networking": {"Router":0.5,"Switch":0.3,"Ethernet_Cable":0.6,"UPS":0.2}
}

def archetype_vector(arch_probs):
    vec = np.full(n_items, 0.02, dtype=float)
    for i, item in enumerate(catalog):
        if item in arch_probs:
            vec[i] = arch_probs[item]
    return vec

archetype_vectors = {k: archetype_vector(v) for k, v in archetype_probs.items()}

def generate_transactions(n_transactions=6000):
    archetypes = list(archetype_vectors.keys())
    arch_weights = [0.25, 0.25, 0.2, 0.2, 0.1]
    transactions = []
    for _ in range(n_transactions):
        arch = np.random.choice(archetypes, p=arch_weights)
        probs = archetype_vectors[arch].copy()
        probs = np.clip(probs + np.random.normal(0, 0.02, size=probs.shape), 0.0, 1.0)
        basket = (np.random.rand(n_items) < probs).astype(int)
        if basket.sum() == 0:
            basket[np.random.randint(0, n_items)] = 1
        transactions.append(basket)
    return np.array(transactions, dtype=np.int32)

def save_dataset(filename="dataset.csv"):
    X = generate_transactions()
    df = pd.DataFrame(X, columns=catalog)
    df.to_csv(filename, index=False)
    print(f"Dataset saved to {filename}")

if __name__ == "__main__":
    save_dataset()
