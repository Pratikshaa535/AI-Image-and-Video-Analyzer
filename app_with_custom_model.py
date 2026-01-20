"""
AI Filter Detective - Enhanced with Custom Trained Model
FIXED VERSION - All imports working
"""

import gradio as gr
from PIL import Image
import warnings
import json
import torch
import os
import sys

# Suppress warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🚀 AI FILTER DETECTIVE - CUSTOM MODEL EDITION")
print("="*70)

# ============================================
# CHECK AND IMPORT MODULES
# ============================================

print("\n🔍 Checking required modules...")

# Check for custom modules
required_files = {
    'filter_detector.py': 'Filter Detector',
    'metadata_extractor.py': 'Metadata Extractor',
    'custom_model_loader.py': 'Custom Model Loader'
}

missing_files = []
for file, name in required_files.items():
    if os.path.exists(file):
        print(f"✅ {name} found")
    else:
        print(f"❌ {name} NOT found - {file}")
        missing_files.append(file)

if missing_files:
    print(f"\n❌ Missing required files: {', '.join(missing_files)}")
    print("\n💡 Make sure these files are in the same directory:")
    print("   - filter_detector.py")
    print("   - metadata_extractor.py") 
    print("   - custom_model_loader.py")
    sys.exit(1)

# Import custom modules
try:
    from filter_detector import FilterDetector
    print("✅ FilterDetector imported")
except ImportError as e:
    print(f"❌ Failed to import FilterDetector: {e}")
    sys.exit(1)

try:
    from metadata_extractor import MetadataExtractor
    print("✅ MetadataExtractor imported")
except ImportError as e:
    print(f"❌ Failed to import MetadataExtractor: {e}")
    sys.exit(1)

try:
    from custom_model_loader import CustomAIDetector
    print("✅ CustomAIDetector imported")
except ImportError as e:
    print(f"❌ Failed to import CustomAIDetector: {e}")
    sys.exit(1)

# ============================================
# LOAD MODELS
# ============================================

print("\n📦 Loading models...")

# Try to load custom model
use_custom_model = False
custom_ai_detector = None

if os.path.exists('models/best_ai_detector.pth'):
    try:
        custom_ai_detector = CustomAIDetector('models/best_ai_detector.pth')
        use_custom_model = True
        print("✅ Custom AI detector loaded!")
    except Exception as e:
        print(f"⚠️ Could not load custom model: {e}")
        use_custom_model = False
else:
    print("⚠️ Custom model not found at models/best_ai_detector.pth")
    print("   Train your model first with: python train_ai_detector.py")

# Load pre-trained model as backup
pretrained_ai_detector = None
try:
    from transformers import pipeline
    pretrained_ai_detector = pipeline("image-classification", model="umm-maybe/AI-image-detector")
    print("✅ Pre-trained AI detector loaded (backup)")
except Exception as e:
    print(f"⚠️ Could not load pre-trained model: {e}")

# Load content classifier
content_classifier = None
try:
    from transformers import pipeline
    content_classifier = pipeline("image-classification", model="google/vit-base-patch16-224")
    print("✅ Content classifier loaded")
except Exception as e:
    print(f"⚠️ Could not load content classifier: {e}")

# Initialize custom modules
filter_detector = FilterDetector()
metadata_extractor = MetadataExtractor()

print("\n✅ All available systems ready!")

# ============================================
# ANALYSIS FUNCTIONS
# ============================================

def analyze_with_custom_model(image):
    """Complete analysis using custom model"""
    
    print("\n🔍 Starting analysis...")
    
    try:
        results = {}
        
        # 1. Custom AI Detection
        if use_custom_model and custom_ai_detector:
            print("  → Running custom AI detector...")
            custom_result = custom_ai_detector.predict(image)
            
            results['🤖 AI Detection (YOUR MODEL)'] = {
                'Prediction': custom_result['prediction'],
                'Confidence': f"{custom_result['confidence']:.2f}%",
                'Real Probability': f"{custom_result['probabilities']['real']:.2f}%",
                'AI Probability': f"{custom_result['probabilities']['ai']:.2f}%",
                'Model Type': '🏆 Custom Trained Model'
            }
        
        # 2. Pre-trained comparison
        if pretrained_ai_detector:
            print("  → Running pre-trained detector...")
            pretrained_result = pretrained_ai_detector(image)
            
            results['🔄 AI Detection (Pre-trained)'] = {
                'Result': pretrained_result[0]['label'],
                'Confidence': f"{pretrained_result[0]['score']*100:.2f}%",
                'Model Type': 'Standard Pre-trained'
            }
        
        # 3. Content Classification
        if content_classifier:
            print("  → Classifying content...")
            content_results = content_classifier(image)
            
            results['🎨 Content Classification'] = {
                'Primary Type': content_results[0]['label'],
                'Confidence': f"{content_results[0]['score']*100:.2f}%",
                'Top 3': [f"{r['label']}" for r in content_results[:3]]
            }
        
        # 4. Filter Detection
        print("  → Detecting filters...")
        filter_results = filter_detector.detect_filters(image)
        results['🔍 Filter Analysis'] = filter_results
        
        # 5. Metadata
        print("  → Extracting metadata...")
        metadata_results = metadata_extractor.extract_all_metadata(image)
        results['📄 Metadata'] = metadata_results
        
        print("✅ Analysis complete!")
        
        return json.dumps(results, indent=2)
    
    except Exception as e:
        error_msg = {
            "❌ Error": f"Analysis failed: {str(e)}",
            "💡 Tip": "Check console for details"
        }
        print(f"\n❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        return json.dumps(error_msg, indent=2)

def analyze_quick(image):
    """Quick analysis with custom model"""
    
    try:
        if use_custom_model and custom_ai_detector:
            result = custom_ai_detector.predict(image)
            
            output = f"""
🏆 YOUR CUSTOM MODEL RESULTS:

🤖 Prediction: {result['prediction']}
📊 Confidence: {result['confidence']:.2f}%

Detailed Probabilities:
  • Real/Human: {result['probabilities']['real']:.2f}%
  • AI-Generated: {result['probabilities']['ai']:.2f}%

Model: Custom Trained
Device: {custom_ai_detector.device}
"""
            return output.strip()
        
        elif pretrained_ai_detector:
            result = pretrained_ai_detector(image)
            return f"""
⚠️ Custom model not available

Using pre-trained model:
🤖 Prediction: {result[0]['label']}
📊 Confidence: {result[0]['score']*100:.2f}%

💡 Train your custom model with: python train_ai_detector.py
"""
        
        else:
            return "❌ No AI detection models available"
    
    except Exception as e:
        return f"❌ Error: {str(e)}"

# ============================================
# CREATE INTERFACE
# ============================================

custom_css = """
.gradio-container {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    max-width: 1600px;
    margin: auto;
}

h1 {
    text-align: center;
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.5em;
}
"""

# Create interfaces
quick_interface = gr.Interface(
    fn=analyze_quick,
    inputs=gr.Image(type="pil", label="📤 Upload Image", height=400),
    outputs=gr.Textbox(label="🏆 Results", lines=15),
    title="⚡ Quick Analysis"
)

complete_interface = gr.Interface(
    fn=analyze_with_custom_model,
    inputs=gr.Image(type="pil", label="📤 Upload Image", height=400),
    outputs=gr.Textbox(label="📋 Complete Report", lines=25),
    title="🔬 Complete Analysis"
)

# Combine
demo = gr.TabbedInterface(
    [quick_interface, complete_interface],
    ["⚡ Quick", "🔬 Complete"],
    title="🏆 AI Filter Detective - Custom Model"
)

# ============================================
# LAUNCH
# ============================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 LAUNCHING APP")
    print("="*70)
    
    if use_custom_model:
        print("\n🏆 Using YOUR CUSTOM trained model!")
    else:
        print("\n⚠️ Custom model not loaded")
        if pretrained_ai_detector:
            print("   Using pre-trained model as fallback")
        else:
            print("   ❌ No AI detection available!")
    
    print("\n📱 Opening browser at http://localhost:7860")
    print("⚠️ Press CTRL+C to stop\n")
    
    demo.launch(
        share=False,
        server_name="127.0.0.1",
        server_port=7860
    )
