"""
Gradio Web Interface for Skin Detection Model
Run this file to launch the interactive interface
"""

import gradio as gr
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.predictor import SkinPredictor
import config


# Initialize the predictor
print("Initializing Skin Detection Model...")
predictor = SkinPredictor(weights_path=config.WEIGHTS_PATH)
print("Model loaded successfully!")


def predict_skin(image):
    """
    Prediction function for Gradio interface
    
    Args:
        image: Input image from Gradio
        
    Returns:
        tuple: (result_text, confidence_dict)
    """
    if image is None:
        return "⚠️ Please upload an image", {}
    
    # Get prediction
    result = predictor.predict(image)
    
    # Check for errors
    if 'error' in result:
        return f"❌ Error: {result['error']}", {}
    
    # Format output
    prediction = result['prediction']
    confidence = result['confidence']
    probabilities = result['probabilities']
    
    # Create result text with emoji
    if result['is_skin']:
        emoji = "✅"
        status = "SKIN DETECTED"
    else:
        emoji = "❌"
        status = "NOT SKIN"
    
    # Get additional details
    skin_pct = result.get('skin_percentage', 0)
    details = result.get('detection_details', {})
    texture = result.get('texture_analysis', {})
    obj_detect = result.get('object_detection', {})
    reason = result.get('reason', '')
    
    result_text = f"""
    {emoji} **{status}**
    
    **Prediction:** {prediction}
    **Confidence:** {confidence:.2%}
    **Reason:** {reason}
    
    ---
    
    **Color Analysis:**
    - Skin Pixels: {skin_pct:.1f}%
    - HSV: {details.get('hsv', 0):.1f}%
    - RGB: {details.get('rgb', 0):.1f}%
    - YCbCr: {details.get('ycbcr', 0):.1f}%
    
    **Texture Analysis:**
    - Has Skin Texture: {'Yes' if texture.get('has_texture', False) else 'No'}
    - Edge Density: {texture.get('edge_density', 0):.1f}%
    - Sharpness: {texture.get('sharpness', 0):.1f}
    
    **Object Detection (ImageNet):**
    - Detected: {obj_detect.get('detected_object', 'N/A')}
    - Is Animal: {'Yes' if obj_detect.get('is_animal', False) else 'No'}
    - Confidence: {obj_detect.get('confidence', 0):.1%}
    
    {'⚠️ ' + result.get('warning', '') if 'warning' in result else ''}
    """
    
    return result_text.strip(), probabilities


# Custom CSS for premium design
custom_css = """
#main_container {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 2rem;
    border-radius: 20px;
}

.gradio-container {
    font-family: 'Inter', 'Segoe UI', sans-serif;
    max-width: 1200px;
    margin: auto;
}

#title {
    text-align: center;
    color: white;
    font-size: 2.5rem;
    font-weight: 700;
    margin-bottom: 1rem;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
}

#description {
    text-align: center;
    color: rgba(255,255,255,0.9);
    font-size: 1.1rem;
    margin-bottom: 2rem;
}

.output-class {
    font-size: 1.2rem;
    padding: 1rem;
    border-radius: 10px;
    background: rgba(255,255,255,0.1);
    backdrop-filter: blur(10px);
}

#image_input {
    border: 3px dashed rgba(255,255,255,0.3);
    border-radius: 15px;
    transition: all 0.3s ease;
}

#image_input:hover {
    border-color: rgba(255,255,255,0.6);
    transform: scale(1.02);
}

.gr-button {
    background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
    border: none;
    color: white;
    font-weight: 600;
    padding: 0.75rem 2rem;
    border-radius: 10px;
    transition: all 0.3s ease;
}

.gr-button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 20px rgba(0,0,0,0.2);
}

footer {
    text-align: center;
    color: rgba(255,255,255,0.7);
    margin-top: 2rem;
}
"""


# Create Gradio interface
with gr.Blocks() as demo:
    
    # Inject custom CSS
    gr.HTML(f"<style>{custom_css}</style>")
    
    gr.HTML("<h1 id='title'>🔍 Skin Detection Model</h1>")
    
    gr.Markdown(
        """
        <div id='description'>
        Upload an image to detect if it contains human skin. 
        Uses <b>hybrid detection</b> combining color analysis, texture patterns, and AI object recognition.
        Detects all body parts (hands, face, feet, etc.) while filtering out animals and other objects.
        </div>
        """,
        elem_id="description"
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                label="Upload Image",
                type="pil",
                elem_id="image_input"
            )
            
            predict_btn = gr.Button(
                "🚀 Analyze Image",
                variant="primary",
                size="lg"
            )
            
            gr.Markdown(
                """
                ### 📝 Instructions:
                1. Upload an image (JPG, PNG, etc.)
                2. Click "Analyze Image"
                3. View the prediction results
                
                ### ℹ️ About:
                - **Model:** ResNet50 (ImageNet pretrained)
                - **Task:** Binary classification (Skin/Non-Skin)
                - **Input Size:** 224x224 pixels
                """
            )
        
        with gr.Column(scale=1):
            result_output = gr.Markdown(
                label="Prediction Result",
                elem_classes="output-class"
            )
            
            confidence_output = gr.Label(
                label="Confidence Scores",
                num_top_classes=2
            )
            
            gr.Markdown(
                """
                ### 🎯 Interpretation:
                - **Confidence > 90%:** High confidence
                - **Confidence 70-90%:** Medium confidence
                - **Confidence < 70%:** Low confidence (uncertain)
                
                ### ⚠️ Note:
                This model uses pretrained ImageNet weights. For production use, 
                fine-tune on a skin detection dataset for better accuracy.
                """
            )
    
    # Examples section (optional)
    gr.Markdown("### 📸 Try with sample images or upload your own!")
    
    # Connect the prediction function
    predict_btn.click(
        fn=predict_skin,
        inputs=image_input,
        outputs=[result_output, confidence_output]
    )
    
    # Also trigger on image upload
    image_input.change(
        fn=predict_skin,
        inputs=image_input,
        outputs=[result_output, confidence_output]
    )
    
    gr.HTML(
        """
        <footer>
        <p>Built with ❤️ using PyTorch and Gradio | ResNet50 Architecture</p>
        </footer>
        """
    )


if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 Starting Skin Detection Model Interface")
    print("="*60)
    print(f"📊 Model: {config.MODEL_NAME}")
    print(f"🎯 Classes: {config.NUM_CLASSES} (Skin/Non-Skin)")
    print(f"📏 Input Size: {config.IMAGE_SIZE}x{config.IMAGE_SIZE}")
    print(f"💻 Device: {'GPU' if predictor.device.type == 'cuda' else 'CPU'}")
    print("="*60 + "\n")
    
    # Launch the interface
    demo.launch(
        share=False,  # Set to True to create a public link
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True
    )
