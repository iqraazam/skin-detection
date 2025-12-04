"""
ResNet50 model for skin detection
Uses pretrained ResNet50 from ImageNet and modifies the final layer for binary classification
"""

import torch
import torch.nn as nn
from torchvision import models
import config


class SkinDetectionModel(nn.Module):
    """
    Skin Detection Model based on ResNet50
    """
    
    def __init__(self, pretrained=True, num_classes=2):
        """
        Initialize the model
        
        Args:
            pretrained (bool): Whether to use ImageNet pretrained weights
            num_classes (int): Number of output classes (2 for binary classification)
        """
        super(SkinDetectionModel, self).__init__()
        
        # Load pretrained ResNet50
        try:
            if pretrained:
                print("Loading pretrained ResNet50 weights from ImageNet...")
                self.resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
                print("✓ Pretrained weights loaded successfully!")
            else:
                self.resnet = models.resnet50(weights=None)
        except Exception as e:
            print(f"⚠️ Warning: Could not load pretrained weights: {e}")
            print("Using ResNet50 without pretrained weights (random initialization)")
            self.resnet = models.resnet50(weights=None)
        
        # Get the number of features in the final layer
        num_features = self.resnet.fc.in_features
        
        # Replace the final fully connected layer for binary classification
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            torch.Tensor: Output logits of shape (batch_size, num_classes)
        """
        return self.resnet(x)
    
    def load_weights(self, weights_path):
        """
        Load custom trained weights
        
        Args:
            weights_path (str): Path to the weights file
        """
        try:
            state_dict = torch.load(weights_path, map_location=torch.device('cpu'))
            self.load_state_dict(state_dict)
            print(f"Successfully loaded weights from {weights_path}")
        except Exception as e:
            print(f"Error loading weights: {e}")
            print("Using current model weights instead")
    
    def save_weights(self, weights_path):
        """
        Save model weights
        
        Args:
            weights_path (str): Path to save the weights
        """
        torch.save(self.state_dict(), weights_path)
        print(f"Model weights saved to {weights_path}")


def create_model(weights_path=None):
    """
    Factory function to create and initialize the model
    
    Args:
        weights_path (str, optional): Path to custom weights
        
    Returns:
        SkinDetectionModel: Initialized model
    """
    model = SkinDetectionModel(
        pretrained=config.PRETRAINED,
        num_classes=config.NUM_CLASSES
    )
    
    if weights_path:
        model.load_weights(weights_path)
    
    model.eval()  # Set to evaluation mode
    return model
