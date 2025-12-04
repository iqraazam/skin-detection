"""
Configuration settings for the skin detection model
"""

# Model Configuration
MODEL_NAME = "resnet50"
PRETRAINED = True
NUM_CLASSES = 2  # Binary classification: skin vs non-skin
CONFIDENCE_THRESHOLD = 0.5  # Threshold for classification

# Image Processing
IMAGE_SIZE = 224  # ResNet input size
MEAN = [0.485, 0.456, 0.406]  # ImageNet normalization mean
STD = [0.229, 0.224, 0.225]   # ImageNet normalization std

# Gradio Interface
INTERFACE_TITLE = "🔍 Skin Detection Model"
INTERFACE_DESCRIPTION = """
Upload an image to detect if it contains skin. 
The model uses ResNet50 pretrained on ImageNet to classify images as either **skin** or **non-skin**.
"""
EXAMPLES_PATH = "examples"  # Path to example images (optional)

# Model Weights
WEIGHTS_PATH = None  # Set to path of fine-tuned weights, or None to use pretrained
