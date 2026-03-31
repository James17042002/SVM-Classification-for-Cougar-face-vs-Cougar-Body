# Dual SVM Image Classification (Cougar Face vs Body)

This project implements a **Dual Support Vector Machine (SVM)** from scratch using `cvxopt` to classify images of Cougar faces and bodies.

## Overview

The system includes a full pipeline for:
1.  **Image Processing**: Resizing, grayscale conversion, and Gaussian filtering.
2.  **Feature Standardization**: Ensuring zero mean and unit variance across pixel features.
3.  **SVM Model**: A quadratic programming implementation of the Dual SVM with a linear kernel.
4.  **Metric Evaluation**: Accuracy and Confusion Matrix calculations for training and test sets.

## Repository Structure

- `main.py`: Core SVM implementation and training logic.
- `image_processing.py`: Utilities for image loading and feature extraction.
- `caltech_cougar/`: Dataset containing face and body images.
- `main.ipynb` / `image_processing.ipynb`: Jupyter notebooks for interactive development and visualization.

## Setup & Usage

1.  **Dependencies**:
    - `numpy`
    - `cvxopt`
    - `opencv-python` (cv2)
    - `matplotlib`

2.  **Run the script**:
    ```bash
    python main.py
    ```

## Implementation Details

- **Kernel**: Linear Kernel.
- **Optimization**: Solved using `cvxopt.solvers.qp`.
- **Feature Vector**: Images are resized to 64x64 and flattened into a 4096-dimensional vector.
