import os
from PIL import Image
import matplotlib.pyplot as plt


def get_image_path(item_name, assets_dir="assets"):
    for ext in ['.jpg', '.jpeg', '.png', '.avif', '.webp']:
        path = os.path.join(assets_dir, f"{item_name}{ext}")
        if os.path.isfile(path):
            return path
    return None


def plot_basket_and_recommendations(purchased_items, recommended_items, assets_dir="assets", filename=None):
    n_purchased = len(purchased_items)
    n_recommended = len(recommended_items)
    total = max(n_purchased, n_recommended)

    fig, axes = plt.subplots(2, total, figsize=(3*total, 6))
    fig.text(0.02, 0.75, "Purchased", fontsize=14, va='center', ha='left', rotation='vertical')
    fig.text(0.02, 0.25, "Recommended", fontsize=14, va='center', ha='left', rotation='vertical')

    for i in range(total):
        ax = axes[0, i] if total > 1 else axes[0]
        ax.axis('off')
        if i < n_purchased:
            img_path = get_image_path(purchased_items[i], assets_dir)
            if img_path:
                img = Image.open(img_path)
                ax.imshow(img)
            ax.set_title(purchased_items[i], fontsize=10)

    axes[0, 0 if total > 1 else 0].set_ylabel("Purchased", fontsize=12)

    for i in range(total):
        ax = axes[1, i] if total > 1 else axes[1]
        ax.axis('off')
        if i < n_recommended:
            img_path = get_image_path(recommended_items[i], assets_dir)
            if img_path:
                img = Image.open(img_path)
                ax.imshow(img)
            ax.set_title(recommended_items[i], fontsize=10)

    axes[1, 0 if total > 1 else 0].set_ylabel("Recommended", fontsize=12)

    plt.tight_layout(rect=[0.05, 0.05, 1, 1])
    if filename:
        output_dir = os.path.dirname(filename)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.close()
