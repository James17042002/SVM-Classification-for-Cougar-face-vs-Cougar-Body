import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def process_image(img, target_size):
    # --- FEATURE EXTRACTION PIPELINE ---
    
    # A. Grayscale Conversion (Luminance focus)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # B. Noise Reduction (Gaussian Blur)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # C. Uniformity (Resize)
    resized = cv2.resize(blurred, target_size, interpolation=cv2.INTER_AREA)
    
    # D. Flattening to 1D
    # Using .astype(np.float32) now for future math (normalization/classification)
    vector = resized.flatten().astype(np.float32)

    return vector

def process_folder_to_matrix(folder_path, target_size=(64, 64)):
    # 1. Filter for image files
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    file_names = [f for f in os.listdir(folder_path) if f.lower().endswith(valid_extensions)]
    
    num_images = len(file_names)
    h, w = target_size
    feature_dim = h * w  # Total pixels in 1D
    
    # 2. Pre-allocate the 2D matrix (N, Feature_Dimension)
    # Each row is one image "unrolled" into a 1D vector
    matrix = np.zeros((num_images, feature_dim), dtype=np.float32)
    
    for i, name in enumerate(file_names):
        path = os.path.join(folder_path, name)
        
        # Load image
        img = cv2.imread(path)
        if img is None: 
            continue 
        
        matrix[i] = process_image(img, target_size)
        
    return matrix

def standardize_features(feature_matrix):
    """
    Standardizes a 2D array [samples, features] so each feature
    has a mean of 0 and a standard deviation of 1.
    """
    # 1. Calculate the mean for each column (pixel position)
    # axis=0 means we compute the average vertically across all images
    mean = np.mean(feature_matrix, axis=0)
    
    # 2. Calculate the standard deviation for each column
    std = np.std(feature_matrix, axis=0)
    
    # 3. Handle 'Dead Pixels' 
    # If a pixel is the same color in every image, std is 0. 
    # Dividing by 0 will crash the code, so we replace 0 with 1.
    std[std == 0] = 1.0
    
    # 4. Apply the formula: (x - mu) / sigma
    standardized_matrix = (feature_matrix - mean) / std
    
    return standardized_matrix, mean, std