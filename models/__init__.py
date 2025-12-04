"""
Models package for skin detection
"""

from .resnet_model import SkinDetectionModel
from .predictor import SkinPredictor

__all__ = ['SkinDetectionModel', 'SkinPredictor']
