"""
Color-based skin detection utilities
Uses HSV and RGB color space analysis to detect skin pixels
"""

import numpy as np
from PIL import Image
import cv2


def detect_skin_hsv(image):
    """
    Detect skin using HSV color space
    
    Args:
        image: PIL Image or numpy array
        
    Returns:
        tuple: (skin_percentage, skin_mask)
    """
    # Convert to numpy array if PIL Image
    if isinstance(image, Image.Image):
        image_np = np.array(image)
    else:
        image_np = image
    
    # Convert RGB to HSV
    hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
    
    # Define skin color range in HSV - balanced for human skin
    # Works for various skin tones while avoiding animal fur
    lower_skin1 = np.array([0, 30, 60], dtype=np.uint8)  # Balanced saturation and value
    upper_skin1 = np.array([20, 180, 255], dtype=np.uint8)  # Wider hue for different skin tones
    
    # Create mask
    skin_mask = cv2.inRange(hsv, lower_skin1, upper_skin1)
    
    # Apply moderate morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
    
    # Calculate skin percentage
    total_pixels = skin_mask.size
    skin_pixels = np.sum(skin_mask > 0)
    skin_percentage = (skin_pixels / total_pixels) * 100
    
    return skin_percentage, skin_mask


def detect_skin_rgb(image):
    """
    Detect skin using RGB color space
    
    Args:
        image: PIL Image or numpy array
        
    Returns:
        float: skin_percentage
    """
    # Convert to numpy array if PIL Image
    if isinstance(image, Image.Image):
        image_np = np.array(image)
    else:
        image_np = image
    
    # Extract RGB channels
    R = image_np[:, :, 0]
    G = image_np[:, :, 1]
    B = image_np[:, :, 2]
    
    # RGB skin detection rules - balanced
    # Accepts human skin while avoiding obvious non-skin
    rule1 = (R > 95) & (G > 40) & (B > 20)
    rule2 = (R > G) & (R > B)
    rule3 = (np.abs(R - G) > 15)
    rule4 = (R - np.minimum(G, B)) > 15
    rule5 = (R < 250) & (G < 240) & (B < 220)  # Avoid overly bright
    
    # Combine rules - most must be true
    skin_mask = rule1 & rule2 & rule3 & rule4 & rule5
    
    # Calculate skin percentage
    total_pixels = skin_mask.size
    skin_pixels = np.sum(skin_mask)
    skin_percentage = (skin_pixels / total_pixels) * 100
    
    return skin_percentage


def detect_skin_ycbcr(image):
    """
    Detect skin using YCbCr color space
    
    Args:
        image: PIL Image or numpy array
        
    Returns:
        float: skin_percentage
    """
    # Convert to numpy array if PIL Image
    if isinstance(image, Image.Image):
        image_np = np.array(image)
    else:
        image_np = image
    
    # Convert RGB to YCbCr
    ycbcr = cv2.cvtColor(image_np, cv2.COLOR_RGB2YCrCb)
    
    # Extract channels
    Y = ycbcr[:, :, 0]
    Cb = ycbcr[:, :, 1]
    Cr = ycbcr[:, :, 2]
    
    # YCbCr skin detection rules - more strict
    skin_mask = (Cr >= 135) & (Cr <= 170) & (Cb >= 80) & (Cb <= 125)  # Tighter ranges
    
    # Calculate skin percentage
    total_pixels = skin_mask.size
    skin_pixels = np.sum(skin_mask)
    skin_percentage = (skin_pixels / total_pixels) * 100
    
    return skin_percentage


def combined_skin_detection(image, threshold=12.0):
    """
    Combined skin detection using multiple color spaces
    
    Args:
        image: PIL Image or numpy array
        threshold: Minimum percentage of skin pixels to classify as skin (default: 12%)
        
    Returns:
        dict: Detection results with percentages and classification
    """
    # Detect using different methods
    hsv_percentage, skin_mask = detect_skin_hsv(image)
    rgb_percentage = detect_skin_rgb(image)
    ycbcr_percentage = detect_skin_ycbcr(image)
    
    # Average the results (weighted) - balanced weighting
    combined_percentage = (hsv_percentage * 0.4 + rgb_percentage * 0.4 + ycbcr_percentage * 0.2)
    
    # Classify - balanced threshold
    is_skin = combined_percentage >= threshold
    
    return {
        'is_skin': is_skin,
        'skin_percentage': combined_percentage,
        'hsv_percentage': hsv_percentage,
        'rgb_percentage': rgb_percentage,
        'ycbcr_percentage': ycbcr_percentage,
        'skin_mask': skin_mask
    }
