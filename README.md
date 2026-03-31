# Dual SVM Image Classification (Cougar Face vs Body)

This project implements a **Dual Support Vector Machine (SVM)** from scratch using `cvxopt` to classify images of Cougar faces and bodies.

## Overview

The system includes a full pipeline for:
1.  **Image Processing**: Resizing, grayscale conversion, and Gaussian filtering.
2.  **Feature Standardization**: Ensuring zero mean and unit variance across pixel features.
3.  **SVM Model**: A quadratic programming implementation of the Dual SVM with a linear kernel.
4.  **Metric Evaluation**: Accuracy and Confusion Matrix calculations for training and test sets.

## Repository Structure

- `src/`: Core Python source code.
    - `main.py`: SVM training and comparison logic.
    - `image_processing.py`: Image loading and feature extraction utilities.
- `data/`: Datasets (ignored by Git, but structure preserved).
- `docs/`: Assignment reports and project documentation.
- `notebooks/`: Jupyter notebooks for experimentation.

## Setup & Usage

1.  **Installation**:
    Install the required dependencies using pip:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run Kernel Comparisons**:
    The main script is configured to automatically compare **Polynomial** and **RBF** kernels. Run it from the project root:
    ```bash
    python src/main.py
    ```

## Implementation Details

- **Kernels Supported**: 
    - **Linear**: Baseline dot product.
    - **Polynomial**: $(\gamma \cdot \langle X, X' \rangle + 1)^d$ (Default degree 2).
    - **RBF**: Gaussian kernel using squared Euclidean distance.
- **Optimization**: Solved using `cvxopt.solvers.qp` for scratch-built SVM math.
- **Feature Vector**: Images are resized to 64x64 and flattened into a 4096-dimensional vector.
