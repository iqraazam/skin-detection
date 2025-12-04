"""
Image preprocessing utilities for the skin detection model
"""

import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import config


def get_transforms():
    """
    Get the image transformation pipeline for ResNet50
    
    Returns:
        torchvision.transforms.Compose: Transformation pipeline
    """
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.MEAN, std=config.STD)
    ])


def preprocess_image(image):
    """
    Preprocess an image for model input
    
    Args:
        image: PIL Image or numpy array or file path
        
    Returns:
        torch.Tensor: Preprocessed image tensor of shape (1, 3, 224, 224)
    """
    # Convert to PIL Image if necessary
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image).convert('RGB')
    elif not isinstance(image, Image.Image):
        raise ValueError("Image must be a PIL Image, numpy array, or file path")
    
    # Ensure RGB mode
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Apply transformations
    transform = get_transforms()
    image_tensor = transform(image)
    
    # Add batch dimension
    image_tensor = image_tensor.unsqueeze(0)
    
    return image_tensor


def denormalize_image(tensor):
    """
    Denormalize an image tensor for visualization
    
    Args:
        tensor (torch.Tensor): Normalized image tensor
        
    Returns:
        numpy.ndarray: Denormalized image as numpy array
    """
    mean = torch.tensor(config.MEAN).view(3, 1, 1)
    std = torch.tensor(config.STD).view(3, 1, 1)
    
    tensor = tensor * std + mean
    tensor = torch.clamp(tensor, 0, 1)
    
    # Convert to numpy and transpose to (H, W, C)
    image = tensor.numpy().transpose(1, 2, 0)
    
    return (image * 255).astype(np.uint8)
