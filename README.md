# Iris Shade Extraction System for Prosthodontics

![Iris Extraction Demo](artifacts/49_unet_prediction.png)

## Overview
This project is an automated, deep-learning-powered computer vision pipeline designed for prosthodontics. It takes a raw clinical macro photograph of a patient's eye and automatically extracts the **4 dominant base colors** (shades) of the iris. These mathematically accurate colors (represented in CIELAB, RGB, and Hex formats) assist in the precise color matching and creation of artificial eyes.

## The Technical Pipeline

### 1. Preprocessing & Domain Gap Mitigation
Clinical photos are often massive, perfectly square macro shots, while standard training datasets consist of rectangular, wider shots. To prevent the neural network from distorting the circular aspect ratio of the iris, the pipeline dynamically calculates the image dimensions and applies zero-padding to create a perfect square before resizing.

### 2. Deep Learning Segmentation (U-Net)
The padded image is passed through a custom **U-Net** architecture. The model was trained using aggressive **RandomAffine spatial augmentations** (heavy scaling, rotation, and translation) to teach the network to identify the iris regardless of the camera's zoom level.

### 3. Geometric Spherical Refinement
Because the human iris is a biological sphere (appearing as an ellipse in 2D macro photography), the raw U-Net mask is mathematically refined using OpenCV:
*   We find the largest connected contour in the U-Net prediction.
*   We apply `cv2.fitEllipse` to find the mathematically perfect geometric boundary of the iris.
*   **The Hybrid Intersection:** We intersect this perfect ellipse with the original U-Net mask. This guarantees the sides of the iris are flawlessly smooth, while the top and bottom boundaries respect the U-Net's detection of the eyelids—preventing the accidental inclusion of skin or eyelashes.

### 4. Reflection & Outlier Obliteration
Clinical macro photography relies on ringlights and flashes, which create blinding specular highlights on the wet cornea. If left unchecked, the clustering algorithm will identify "white" as a base iris color.
*   We calculate the luminance of every segmented pixel.
*   We apply a hard cap, automatically dropping the **top 20% brightest pixels**.
*   We apply statistical **Interquartile Range (IQR)** outlier rejection. This mathematically deletes the "halos" surrounding the reflections and drops abnormally dark pixels (like stray eyelashes or pupil bleed).

### 5. Color Clustering & Spatial Mapping
The purified array of true iris pixels is passed into a **K-Means clustering algorithm (K=4)**. Once the 4 mathematically dominant color centers are found, the algorithm searches the image array to find the exact, physical `(x, y)` pixel coordinates that most closely match those theoretical cluster centers.

### 6. Visualization UI
Using Matplotlib annotations, the pipeline generates a professional clinical overlay. It places dynamic anchor boxes in the four corners of the image (containing the Hex code and Shade number) and draws sleek leader lines pointing directly to the exact physical pixel on the patient's iris where that color resides.

## Usage

You can run the inference pipeline on any patient photograph using:

```bash
python src/predict.py --image "path/to/your/image.jpg"
```

## Technologies Used
*   **Deep Learning:** PyTorch, Torchvision 
*   **Computer Vision:** OpenCV (cv2), PIL (Python Imaging Library)
*   **Machine Learning:** Scikit-Learn (K-Means), NumPy
*   **Color Conversion:** Scikit-Image (`rgb2lab`, `lab2rgb`)
*   **Visualization:** Matplotlib
