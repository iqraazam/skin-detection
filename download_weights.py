"""
Script to download and cache pretrained ResNet50 weights
Run this script when you have internet connectivity to download the weights
"""

import torch
from torchvision import models

print("="*60)
print("Downloading Pretrained ResNet50 Weights")
print("="*60)

try:
    print("\nAttempting to download ImageNet weights...")
    print("This may take a few minutes depending on your internet speed.")
    print("File size: ~98 MB\n")
    
    # Download the weights
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    
    print("\n✓ Successfully downloaded and cached pretrained weights!")
    print("The weights are now cached and will be used automatically.")
    print("\nCache location:")
    print(f"  {torch.hub.get_dir()}")
    
except Exception as e:
    print(f"\n❌ Error downloading weights: {e}")
    print("\nPossible solutions:")
    print("1. Check your internet connection")
    print("2. Try again later")
    print("3. Use a VPN if the download is blocked")
    print("\nNote: The application will still work without pretrained weights,")
    print("but accuracy may be lower until you fine-tune on your own dataset.")

print("\n" + "="*60)
