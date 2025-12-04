# 🔍 Skin Detection Model

A deep learning-based skin detection system using **ResNet50** pretrained on ImageNet with an interactive **Gradio** web interface.

## 📋 Overview

This project implements a binary classification model that detects whether an image contains skin or not. It uses a pretrained ResNet50 architecture with a modified final layer for skin detection.

## 🌟 Features

- ✅ **ResNet50 Architecture** - Pretrained on ImageNet for robust feature extraction
- 🎨 **Interactive Gradio Interface** - Beautiful, user-friendly web UI
- 🚀 **Real-time Predictions** - Instant classification results
- 📊 **Confidence Scores** - Detailed probability distributions
- 🔧 **Extensible Design** - Easy to fine-tune with custom datasets
- 💻 **CPU/GPU Support** - Automatic device detection

## 📁 Project Structure

```
skin-detection-model/
├── models/
│   ├── __init__.py           # Models package
│   ├── resnet_model.py       # ResNet50 model definition
│   └── predictor.py          # Inference logic
├── utils/
│   ├── __init__.py           # Utils package
│   └── preprocessing.py      # Image preprocessing
├── app.py                    # Gradio web interface
├── config.py                 # Configuration settings
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone or navigate to the project directory:**
   ```bash
   cd "c:\Users\Admin\OneDrive\Desktop\skin detection model"
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   This will install:
   - PyTorch (>=2.0.0)
   - torchvision (>=0.15.0)
   - Gradio (>=4.0.0)
   - Pillow (>=10.0.0)
   - NumPy (>=1.24.0)

## 💻 Usage

### Running the Web Interface

Launch the Gradio interface:

```bash
python app.py
```

The interface will be available at: **http://127.0.0.1:7860**

### Using the Interface

1. **Upload an image** - Click or drag & drop an image
2. **Analyze** - Click "Analyze Image" or wait for auto-prediction
3. **View results** - See prediction, confidence score, and probabilities

### Programmatic Usage

You can also use the model programmatically:

```python
from models.predictor import SkinPredictor

# Initialize predictor
predictor = SkinPredictor()

# Predict on an image
result = predictor.predict("path/to/image.jpg")

print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Is Skin: {result['is_skin']}")
```

## ⚙️ Configuration

Edit `config.py` to customize:

- **Model settings** - Architecture, pretrained weights
- **Image processing** - Input size, normalization parameters
- **Confidence threshold** - Minimum confidence for predictions
- **Interface settings** - Title, description, examples

## 🎯 Model Details

### Architecture

- **Base Model:** ResNet50
- **Pretrained Weights:** ImageNet
- **Input Size:** 224×224 pixels
- **Output Classes:** 2 (Skin, Non-Skin)
- **Final Layer:** Custom fully connected layers with dropout

### Performance Notes

⚠️ **Important:** This model uses pretrained ImageNet weights without fine-tuning on skin-specific data. For production use:

1. Collect a labeled skin detection dataset
2. Fine-tune the model using transfer learning
3. Evaluate on a validation set
4. Adjust the confidence threshold based on your use case

## 🔧 Fine-tuning (Optional)

To fine-tune the model on your own dataset:

1. Prepare your dataset in the following structure:
   ```
   dataset/
   ├── train/
   │   ├── skin/
   │   └── non_skin/
   └── val/
       ├── skin/
       └── non_skin/
   ```

2. Create a training script using PyTorch's training loop
3. Save the trained weights
4. Update `config.py` to point to your weights:
   ```python
   WEIGHTS_PATH = "path/to/your/weights.pth"
   ```

## 📊 Example Results

The model provides:
- **Prediction:** "Skin" or "Non-Skin"
- **Confidence:** Percentage confidence (0-100%)
- **Probabilities:** Distribution across both classes
- **Warnings:** Low confidence alerts

## 🛠️ Troubleshooting

### Common Issues

1. **CUDA out of memory:**
   - The model will automatically fall back to CPU
   - Reduce batch size if using batch predictions

2. **Import errors:**
   - Ensure all dependencies are installed: `pip install -r requirements.txt`
   - Check Python version (3.8+)

3. **Model loading errors:**
   - Verify internet connection (for downloading pretrained weights)
   - Check disk space for model downloads

## 📝 License

This project is open-source and available for educational and research purposes.

## 🙏 Acknowledgments

- **PyTorch** - Deep learning framework
- **torchvision** - Pretrained models
- **Gradio** - Web interface framework
- **ImageNet** - Pretrained weights source

## 📧 Support

For issues or questions, please check:
- Configuration in `config.py`
- Model architecture in `models/resnet_model.py`
- Preprocessing in `utils/preprocessing.py`

---

**Built with ❤️ using PyTorch and Gradio**
