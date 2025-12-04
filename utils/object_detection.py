"""
ResNet-based object detection to identify non-skin objects
Uses ImageNet predictions to detect animals and other objects
"""

import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np


class ObjectDetector:
    """
    Uses ResNet ImageNet predictions to identify objects
    """
    
    def __init__(self, model):
        """
        Initialize with a pretrained ResNet model
        
        Args:
            model: Pretrained ResNet model
        """
        self.model = model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
        
        # ImageNet class indices for animals and common non-skin objects
        # These are approximate ranges - ImageNet has 1000 classes
        self.animal_classes = set(range(0, 398))  # Animals: 0-397
        self.non_skin_indicators = {
            'cat': list(range(281, 286)),  # Various cat breeds
            'dog': list(range(151, 269)),  # Various dog breeds
            'bird': list(range(80, 101)),  # Various birds
            'vehicle': list(range(407, 547)),  # Vehicles
            'furniture': list(range(423, 476)),  # Furniture
        }
        
    def predict_object(self, image, top_k=5):
        """
        Predict what object is in the image using ImageNet classes
        
        Args:
            image: PIL Image
            top_k: Number of top predictions to return
            
        Returns:
            dict: Prediction results
        """
        # Preprocess image for ResNet
        preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        # Convert to PIL if needed
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.array(image)).convert('RGB')
        
        input_tensor = preprocess(image)
        input_batch = input_tensor.unsqueeze(0).to(self.device)
        
        # Get predictions
        with torch.no_grad():
            output = self.model(input_batch)
            probabilities = F.softmax(output[0], dim=0)
        
        # Get top k predictions
        top_probs, top_indices = torch.topk(probabilities, top_k)
        top_probs = top_probs.cpu().numpy()
        top_indices = top_indices.cpu().numpy()
        
        # Check if top prediction is an animal or non-skin object
        top_class = int(top_indices[0])
        top_prob = float(top_probs[0])
        
        is_animal = top_class in self.animal_classes
        is_likely_non_skin = is_animal and top_prob > 0.3  # High confidence animal
        
        # Identify specific object type
        object_type = None
        for obj_name, class_indices in self.non_skin_indicators.items():
            if top_class in class_indices:
                object_type = obj_name
                break
        
        return {
            'is_likely_non_skin': is_likely_non_skin,
            'is_animal': is_animal,
            'object_type': object_type,
            'top_class_index': top_class,
            'confidence': top_prob,
            'top_predictions': list(zip(top_indices.tolist(), top_probs.tolist()))
        }
