"""
Advanced skin texture analysis utilities
Detects skin texture patterns, fingerprints, and image quality
"""

import numpy as np
import cv2
from PIL import Image


def detect_skin_texture(image):
    """
    Detect skin texture patterns using edge detection and frequency analysis
    Useful for close-up images where color alone may not be sufficient
    
    Args:
        image: PIL Image or numpy array
        
    Returns:
        dict: Texture analysis results
    """
    # Convert to numpy array if PIL Image
    if isinstance(image, Image.Image):
        image_np = np.array(image)
    else:
        image_np = image
    
    # Convert to grayscale
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    
    # Calculate image sharpness (Laplacian variance)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    # Detect edges using Canny
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size * 100
    
    # Calculate local binary patterns for texture
    # Simplified texture measure using gradient magnitude
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
    texture_score = np.mean(gradient_magnitude)
    
    # Skin texture typically has:
    # - Moderate edge density (5-15%)
    # - Moderate texture score (10-40)
    # - Good sharpness (>100)
    
    has_skin_texture = (
        5 <= edge_density <= 20 and
        10 <= texture_score <= 50 and
        laplacian_var > 50
    )
    
    return {
        'has_skin_texture': has_skin_texture,
        'edge_density': edge_density,
        'texture_score': texture_score,
        'sharpness': laplacian_var
    }


def detect_zoom_level(image):
    """
    Detect if image is too zoomed in (macro/close-up)
    
    Args:
        image: PIL Image or numpy array
        
    Returns:
        dict: Zoom level analysis
    """
    # Convert to numpy array if PIL Image
    if isinstance(image, Image.Image):
        image_np = np.array(image)
    else:
        image_np = image
    
    # Convert to grayscale
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    
    # Calculate blur level (lower = sharper/more zoomed)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    # Calculate color uniformity (high uniformity might indicate close-up)
    color_std = np.std(image_np, axis=(0, 1))
    avg_color_std = np.mean(color_std)
    
    # Detect if image is too zoomed in
    # Very sharp + low color variation = likely macro/close-up
    is_too_zoomed = blur_score > 1000 and avg_color_std < 30
    
    # Detect if image is too blurry
    is_too_blurry = blur_score < 50
    
    return {
        'is_too_zoomed': is_too_zoomed,
        'is_too_blurry': is_too_blurry,
        'blur_score': blur_score,
        'color_variation': avg_color_std
    }


def analyze_image_quality(image):
    """
    Comprehensive image quality analysis
    
    Args:
        image: PIL Image or numpy array
        
    Returns:
        dict: Quality analysis results
    """
    texture_result = detect_skin_texture(image)
    zoom_result = detect_zoom_level(image)
    
    # Determine if image is suitable for analysis
    is_suitable = not (zoom_result['is_too_zoomed'] or zoom_result['is_too_blurry'])
    
    warning = None
    if zoom_result['is_too_zoomed']:
        if texture_result['has_skin_texture']:
            warning = "Image appears very zoomed in. Detected skin texture patterns."
        else:
            warning = "Image is too zoomed in. Please upload a clearer, zoomed-out image."
    elif zoom_result['is_too_blurry']:
        warning = "Image is too blurry. Please upload a clearer image."
    
    return {
        'is_suitable': is_suitable,
        'warning': warning,
        'texture_analysis': texture_result,
        'zoom_analysis': zoom_result
    }
