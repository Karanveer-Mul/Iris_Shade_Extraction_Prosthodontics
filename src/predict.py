import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
import torchvision.transforms.functional as F
from PIL import Image
from skimage.color import rgb2lab, lab2rgb
from sklearn.cluster import KMeans
from model import UNet
import argparse
import warnings
import cv2

warnings.filterwarnings("ignore", category=UserWarning)

def apply_geometric_constraint(mask_np):
    """
    Fits an ellipse to the largest blob in the U-Net mask to simulate the 
    spherical nature of the iris, then intersects it with the original mask
    to preserve eyelid boundaries.
    """
    mask_uint8 = (mask_np * 255).astype(np.uint8)
    
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask_np
        
    largest_contour = max(contours, key=cv2.contourArea)
    
    if len(largest_contour) < 5:
        return mask_np
        
    ellipse = cv2.fitEllipse(largest_contour)
    
    geom_mask = np.zeros_like(mask_uint8)
    cv2.ellipse(geom_mask, ellipse, 255, -1)
    
    hybrid_mask = cv2.bitwise_and(geom_mask, mask_uint8)
    return (hybrid_mask / 255.0).astype(np.uint8)

def get_4_colors_from_mask(img_np, mask_np):
    # Get y, x indices of iris pixels so we can track spatial locations
    y_indices, x_indices = np.where(mask_np == 1)
    iris_pixels = img_np[y_indices, x_indices]
    
    if len(iris_pixels) < 10:
        return []
        
    # --- REFLECTION MITIGATION ---
    # Backlights/Ringlights cause specular highlights (pure white or very bright spots).
    # We calculate the luminance of every extracted pixel.
    luminance = 0.299 * iris_pixels[:, 0] + 0.587 * iris_pixels[:, 1] + 0.114 * iris_pixels[:, 2]
    
    # 1. Top 20% cap (aggressively removes ring lights and their surrounding halos)
    cap_20 = np.percentile(luminance, 80)
    
    # 2. IQR Statistical Outlier Rejection (mathematically removes reflection outliers)
    q1 = np.percentile(luminance, 25)
    q3 = np.percentile(luminance, 75)
    iqr = q3 - q1
    iqr_bound = q3 + 1.5 * iqr
    
    # Use the strictest upper bound to obliterate reflections
    upper_threshold = min(cap_20, iqr_bound, 220)
    
    # 3. Bottom 5% cap (removes dark outliers like stray eyelashes or pupil bleed)
    lower_threshold = np.percentile(luminance, 5)
    
    valid_mask = (luminance <= upper_threshold) & (luminance >= lower_threshold)
    filtered_iris_pixels = iris_pixels[valid_mask]
    filtered_y = y_indices[valid_mask]
    filtered_x = x_indices[valid_mask]
    
    if len(filtered_iris_pixels) < 10:
        filtered_iris_pixels = iris_pixels # Fallback if filtering drops too much
        filtered_y = y_indices
        filtered_x = x_indices
        
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    kmeans.fit(filtered_iris_pixels)
    
    colors = kmeans.cluster_centers_.astype(int)
    labels = kmeans.labels_
    
    counts = np.bincount(labels)
    percentages = counts / len(labels)
    
    sorted_indices = np.argsort(percentages)[::-1]
    colors = colors[sorted_indices]
    
    results = []
    for i, original_cluster_idx in enumerate(sorted_indices):
        color = colors[i]
        
        # Find the pixel in the cluster that is closest to the cluster center to use as the physical location
        cluster_pixel_indices = np.where(labels == original_cluster_idx)[0]
        cluster_pixels = filtered_iris_pixels[cluster_pixel_indices]
        
        distances = np.linalg.norm(cluster_pixels - color, axis=1)
        best_idx_in_cluster = np.argmin(distances)
        best_global_idx = cluster_pixel_indices[best_idx_in_cluster]
        
        rep_x = int(filtered_x[best_global_idx])
        rep_y = int(filtered_y[best_global_idx])
        
        color_norm = np.array([[color / 255.0]])
        lab_color = rgb2lab(color_norm)[0][0]
        
        rgb_int = tuple(int(c) for c in color)
        hex_color = '#{:02x}{:02x}{:02x}'.format(rgb_int[0], rgb_int[1], rgb_int[2])
        
        results.append({
            'lab': tuple(float(round(c, 2)) for c in lab_color),
            'rgb': rgb_int,
            'hex': hex_color,
            'x': rep_x,
            'y': rep_y
        })
    return results

def predict_iris_colors(image_path, model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load U-Net Model
    model = UNet(n_channels=3, n_classes=1)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    original_img = Image.open(image_path).convert('RGB')
    orig_size = original_img.size # (W, H)
    
    # Pad to square to preserve aspect ratio (matches updated dataset.py)
    from PIL import ImageOps
    w, h = orig_size
    max_dim = max(w, h)
    padding = (
        (max_dim - w) // 2,
        (max_dim - h) // 2,
        (max_dim - w) - (max_dim - w) // 2,
        (max_dim - h) - (max_dim - h) // 2
    )
    padded_img = ImageOps.expand(original_img, padding, fill=0)
    
    # Resize and normalize for network
    resized_img = F.resize(padded_img, (224, 224))
    input_tensor = F.to_tensor(resized_img)
    input_tensor = normalize(input_tensor).unsqueeze(0).to(device)
    
    # Predict Mask
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
    
    # Resize mask back to padded size, then crop out the padding to get original size!
    pred_mask = F.resize(preds[0], (max_dim, max_dim), interpolation=Image.NEAREST)
    pred_mask = F.crop(pred_mask, padding[1], padding[0], h, w)
    
    mask_np = pred_mask.squeeze(0).cpu().numpy().astype(np.uint8)
    
    # --- GEOMETRIC REFINEMENT ---
    mask_np = apply_geometric_constraint(mask_np)
    
    # Extract Colors using K-Means on the predicted mask
    img_np = np.array(original_img)
    predicted_colors = get_4_colors_from_mask(img_np, mask_np)
    
    # Create an overlay image for visualization
    overlay = img_np.copy()
    overlay[mask_np == 1] = overlay[mask_np == 1] * 0.5 + np.array([0, 255, 0]) * 0.5
    
    return original_img, overlay, predicted_colors

def plot_prediction(original_img, overlay_img, results, output_path):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    
    axs[0].imshow(original_img)
    axs[0].set_title('Input Eye Image')
    axs[0].axis('off')
    
    # Overlay hex color swatches with leader lines (annotations) on the original image
    if len(results) > 0:
        img_h, img_w = original_img.size[1], original_img.size[0]
        
        # Define anchor positions for the 4 text boxes (Top-Left, Top-Right, Bottom-Left, Bottom-Right)
        anchors = [
            (img_w * 0.25, img_h * 0.2),
            (img_w * 0.75, img_h * 0.2),
            (img_w * 0.25, img_h * 0.8),
            (img_w * 0.75, img_h * 0.8)
        ]
        
        for i, color_info in enumerate(results):
            luminance = 0.299*color_info['rgb'][0] + 0.587*color_info['rgb'][1] + 0.114*color_info['rgb'][2]
            text_color = 'white' if luminance < 140 else 'black'
            
            anchor_x, anchor_y = anchors[i % 4]
            label_text = f"{color_info['hex']}\nSHADE {i+1}"
            
            # Draw the annotation with a line pointing to the exact pixel coordinate
            axs[0].annotate(
                label_text, 
                xy=(color_info['x'], color_info['y']), 
                xytext=(anchor_x, anchor_y),
                textcoords='data',
                arrowprops=dict(arrowstyle="-", color='white', lw=1.5, alpha=0.9),
                bbox=dict(facecolor=color_info['hex'], edgecolor='white', alpha=0.95, boxstyle='square,pad=0.6'),
                color=text_color,
                fontsize=10, weight='bold', ha='center', va='center'
            )
            
            # Draw a dot at the exact physical pixel location
            axs[0].plot(color_info['x'], color_info['y'], 'o', color=color_info['hex'], markeredgecolor='white', markersize=6)
    
    axs[1].imshow(overlay_img)
    axs[1].set_title('Predicted U-Net Mask')
    axs[1].axis('off')
    
    if len(results) > 0:
        palette = np.zeros((50, 300, 3), dtype=np.uint8)
        width = 300 // len(results)
        for i, color_info in enumerate(results):
            start = i * width
            end = start + width if i < len(results) - 1 else 300
            palette[:, start:end] = color_info['rgb']
            
        axs[2].imshow(palette)
        axs[2].set_title('Extracted Colors (K-Means)')
        
        text_y = -30
        for i, color_info in enumerate(results):
            text = f"{color_info['hex']} | LAB: {color_info['lab']}"
            axs[2].text(10, text_y, text, fontsize=12, verticalalignment='top')
            text_y -= 15
    else:
        axs[2].text(0.5, 0.5, "No iris pixels found", ha='center')
        
    axs[2].axis('off')
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"\nSaved prediction visualization to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Iris Mask & Colors using U-Net")
    parser.add_argument('--image', type=str, required=True, help="Path to input eye image (.jpg)")
    parser.add_argument('--model', type=str, default="checkpoints/best_unet.pth", help="Path to trained U-Net model")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"Error: Image {args.image} not found.")
        exit(1)
        
    if not os.path.exists(args.model):
        print(f"Error: Model {args.model} not found. Please train the U-Net first.")
        exit(1)
        
    print(f"Running inference on {args.image}...")
    img, overlay, predicted_colors = predict_iris_colors(args.image, args.model)
    
    print("\n--- Predicted 4 Base Colors ---")
    for i, res in enumerate(predicted_colors):
        print(f"Color {i+1}: RGB={res['rgb']}, Hex={res['hex']}, LAB={res['lab']}")
        
    os.makedirs("artifacts", exist_ok=True)
    basename = os.path.basename(args.image).split('.')[0]
    out_path = os.path.join("artifacts", f"{basename}_unet_prediction.png")
    
    plot_prediction(img, overlay, predicted_colors, out_path)
