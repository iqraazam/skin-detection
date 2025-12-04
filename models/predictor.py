"""
Predictor class for skin detection inference
"""

import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from models.resnet_model import create_model
from utils.preprocessing import preprocess_image
import config


class SkinPredictor:
    """
    Predictor class for skin detection
    """
    
    def __init__(self, weights_path=None, device=None):
        """
        Initialize the predictor
        
        Args:
            weights_path (str, optional): Path to custom model weights
            device (str, optional): Device to run inference on ('cpu' or 'cuda')
        """
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = create_model(weights_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Class labels
        self.class_labels = ['Non-Skin', 'Skin']
        
    def predict(self, image):
        """
        Advanced skin prediction using color, texture, and object detection
        
        Args:
            image: PIL Image, numpy array, or file path
            
        Returns:
            dict: Comprehensive prediction results
        """
        try:
            # Import detection utilities
            from utils.skin_color_detection import combined_skin_detection
            from utils.texture_analysis import analyze_image_quality
            from torchvision import models as tv_models
            
            # Preprocess image for color detection
            if isinstance(image, str):
                image = Image.open(image).convert('RGB')
            elif not isinstance(image, Image.Image):
                image = Image.fromarray(np.array(image)).convert('RGB')
            
            # Step 1: Analyze image quality and zoom level
            quality_analysis = analyze_image_quality(image)
            
            # Step 2: Perform color-based skin detection
            color_detection = combined_skin_detection(image, threshold=12.0)
            
            # Step 3: Use ResNet to detect objects (cats, dogs, etc.)
            # Create a separate ResNet50 with original ImageNet weights for object detection
            resnet_original = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
            resnet_original.to(self.device)
            resnet_original.eval()
            
            from utils.object_detection import ObjectDetector
            object_detector = ObjectDetector(resnet_original)
            object_prediction = object_detector.predict_object(image)
            
            # Step 4: Combine all analyses for final decision
            skin_percentage = color_detection['skin_percentage']
            has_skin_texture = quality_analysis['texture_analysis']['has_skin_texture']
            is_animal = object_prediction['is_animal']
            object_confidence = object_prediction['confidence']
            
            # Decision logic:
            # 1. If ResNet strongly detects an animal (>40% confidence), it's NOT skin
            if is_animal and object_confidence > 0.4:
                is_skin = False
                prediction = 'Non-Skin'
                confidence = object_confidence
                reason = f"Detected {object_prediction.get('object_type', 'animal')} with {object_confidence:.1%} confidence"
            
            # 2. If image is too zoomed but has skin texture, it's skin
            elif quality_analysis['zoom_analysis']['is_too_zoomed'] and has_skin_texture:
                is_skin = True
                prediction = 'Skin'
                confidence = 0.75
                reason = "Detected skin texture patterns (close-up image)"
            
            # 3. If image is too zoomed and NO skin texture, uncertain
            elif quality_analysis['zoom_analysis']['is_too_zoomed'] and not has_skin_texture:
                is_skin = False
                prediction = 'Non-Skin'
                confidence = 0.6
                reason = "Image too zoomed in without skin texture"
            
            # 4. Use color-based detection
            elif skin_percentage >= 12.0:
                is_skin = True
                prediction = 'Skin'
                confidence = min(0.5 + (skin_percentage / 100.0) * 0.5, 0.95)
                reason = f"{skin_percentage:.1f}% skin pixels detected"
            
            # 5. Low skin percentage
            else:
                is_skin = False
                prediction = 'Non-Skin'
                confidence = min(0.5 + ((100 - skin_percentage) / 100.0) * 0.5, 0.95)
                reason = f"Only {skin_percentage:.1f}% skin pixels detected"
            
            # Prepare comprehensive results
            result = {
                'prediction': prediction,
                'confidence': confidence,
                'probabilities': {
                    'Non-Skin': 1.0 - confidence if is_skin else confidence,
                    'Skin': confidence if is_skin else 1.0 - confidence
                },
                'is_skin': is_skin,
                'skin_percentage': skin_percentage,
                'detection_details': {
                    'hsv': color_detection['hsv_percentage'],
                    'rgb': color_detection['rgb_percentage'],
                    'ycbcr': color_detection['ycbcr_percentage']
                },
                'texture_analysis': {
                    'has_texture': has_skin_texture,
                    'edge_density': quality_analysis['texture_analysis']['edge_density'],
                    'sharpness': quality_analysis['texture_analysis']['sharpness']
                },
                'object_detection': {
                    'detected_object': object_prediction.get('object_type', 'unknown'),
                    'is_animal': is_animal,
                    'confidence': object_confidence
                },
                'reason': reason
            }
            
            # Add warnings
            if quality_analysis['warning']:
                result['warning'] = quality_analysis['warning']
            elif 10 <= skin_percentage <= 15:
                result['warning'] = f"⚠️ Borderline case ({skin_percentage:.1f}% skin pixels). Confidence is low - results may alter with different images or lighting conditions."
            
            return result
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                'error': str(e),
                'prediction': 'Error',
                'confidence': 0.0,
                'probabilities': {'Non-Skin': 0.0, 'Skin': 0.0},
                'is_skin': False
            }
    
    def predict_batch(self, images):
        """
        Predict for a batch of images
        
        Args:
            images (list): List of images (PIL Images, numpy arrays, or file paths)
            
        Returns:
            list: List of prediction results
        """
        return [self.predict(image) for image in images]
    
    def validate_image(self, image):
        """
        Validate if the input is a valid image
        
        Args:
            image: Input to validate
            
        Returns:
            tuple: (is_valid, error_message)
        """
        try:
            preprocess_image(image)
            return True, None
        except Exception as e:
            return False, str(e)
