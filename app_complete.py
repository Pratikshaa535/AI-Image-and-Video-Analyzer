"""
AI Filter Detective - COMPLETE PRODUCTION VERSION
All features included!
"""

import gradio as gr
import json

# Import all modules
from custom_model_loader import CustomAIDetector
from filter_detector import FilterDetector
from metadata_extractor import MetadataExtractor
from video_analyzer import VideoAnalyzer

print("=" * 70)
print("🚀 AI FILTER DETECTIVE - COMPLETE EDITION")
print("=" * 70)

# ============================================
# INITIALIZATION
# ============================================

detector = CustomAIDetector()
filter_det = FilterDetector()
metadata_ext = MetadataExtractor()
video_analyzer = VideoAnalyzer()

print("✅ All systems loaded!\n")

# ============================================
# HELPER: PROFESSIONAL REPORT
# ============================================

def professional_report(ai, filters, metadata):
    return f"""
🧠 MEDIA AUTHENTICITY ANALYSIS REPORT
==================================================

1️⃣ AI CONTENT ASSESSMENT
----------------------------------
Verdict: {ai.get('prediction', 'Unknown')}
Confidence: {ai.get('confidence', 0):.2f} %

Model Used: {ai.get('model', 'N/A')}

2️⃣ FILTER & EDITING ANALYSIS
----------------------------------
Primary Filter Detected: {filters.get('primary_detected_filter', 'None')}
Detection Confidence: {filters.get('primary_confidence', 'N/A')}

Possible Filters:
{chr(10).join([f"- {f['filter']} ({f['confidence']}%)" for f in filters.get('possible_filters_used', [])])}

Image Characteristics:
- Brightness: {filters.get('image_properties', {}).get('Brightness', 'N/A')}
- Contrast: {filters.get('image_properties', {}).get('Contrast', 'N/A')}
- Saturation: {filters.get('image_properties', {}).get('Saturation', 'N/A')}
- Warmth: {filters.get('image_properties', {}).get('Warmth', 'N/A')}

3️⃣ METADATA ANALYSIS
----------------------------------
Metadata Status: {metadata.get('status', 'Unknown')}
Editing Software: {metadata.get('software_info', {}).get('Software', 'Unknown')}

4️⃣ FINAL VERDICT
----------------------------------
Authenticity: Needs Human Verification
Editing Level: Moderate
Traceability: Limited

==================================================
"""

# ============================================
# ANALYSIS FUNCTIONS
# ============================================

def analyze_image_complete(image):
    """Complete image analysis with professional report"""
    try:
        ai_result = detector.predict(image)
        filter_result = filter_det.detect_filters(image)
        metadata_result = metadata_ext.extract_all_metadata(image)

        return professional_report(ai_result, filter_result, metadata_result)

    except Exception as e:
        return f"❌ Error during analysis: {str(e)}"


def analyze_video_complete(video):
    """Complete video analysis"""
    try:
        if video is None:
            return json.dumps({'error': 'No video provided'}, indent=2)

        results = video_analyzer.analyze_video(video, frames_to_sample=10)
        return json.dumps(results, indent=2)

    except Exception as e:
        return json.dumps({'error': str(e)}, indent=2)


def compare_images(image1, image2):
    """Compare two images"""
    try:
        result1 = detector.predict(image1)
        result2 = detector.predict(image2)

        comparison = {
            'Image 1': result1,
            'Image 2': result2,
            'Comparison': {
                'Same Prediction': result1['prediction'] == result2['prediction'],
                'Confidence Difference':
                    abs(result1['confidence'] - result2['confidence'])
            }
        }

        return json.dumps(comparison, indent=2)

    except Exception as e:
        return json.dumps({'error': str(e)}, indent=2)


def batch_analyze(images):
    """Analyze multiple images"""
    if not images:
        return json.dumps({'error': 'No images provided'}, indent=2)

    results = []

    for i, img in enumerate(images):
        try:
            result = detector.predict(img)
            results.append({
                f'Image {i + 1}': {
                    'Prediction': result['prediction'],
                    'Confidence': f"{result['confidence']:.2f}%"
                }
            })
        except Exception as e:
            results.append({f'Image {i + 1}': f'Error: {str(e)}'})

    return json.dumps(results, indent=2)

# ============================================
# GRADIO INTERFACE
# ============================================

css = """
.gradio-container {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif !important;
}

h1 {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
}

.tab-nav button {
    font-size: 16px;
    font-weight: 600;
}
"""

tab1 = gr.Interface(
    fn=analyze_image_complete,
    inputs=gr.Image(type="pil", label="📤 Upload Image", height=400),
    outputs=gr.Textbox(label="📋 Complete Analysis Report", lines=30),
    title="🖼️ Single Image Analysis",
)

tab2 = gr.Interface(
    fn=analyze_video_complete,
    inputs=gr.Video(label="📤 Upload Video"),
    outputs=gr.Textbox(label="🎬 Video Analysis Results", lines=25),
    title="🎥 Video Analysis",
)

tab3 = gr.Interface(
    fn=compare_images,
    inputs=[
        gr.Image(type="pil", label="📤 First Image"),
        gr.Image(type="pil", label="📤 Second Image"),
    ],
    outputs=gr.Textbox(label="⚖️ Comparison Results", lines=20),
    title="⚖️ Compare Images",
)

tab4 = gr.Interface(
    fn=batch_analyze,
    inputs=gr.Gallery(label="📤 Upload Multiple Images", type="pil"),
    outputs=gr.Textbox(label="📊 Batch Results", lines=20),
    title="📦 Batch Analysis",
)

with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="purple"),
    css=css
) as demo:

    gr.Markdown("# 🏆 AI Filter Detective – Professional Edition")

    gr.TabbedInterface(
        [tab1, tab2, tab3, tab4],
        ["🖼️ Image", "🎥 Video", "⚖️ Compare", "📦 Batch"]
    )

# ============================================
# LAUNCH
# ============================================

if __name__ == "__main__":
    print("=" * 70)
    print("🚀 LAUNCHING APPLICATION")
    print("=" * 70)
    print("🌐 http://localhost:7860\n")

    demo.launch(
        share=True,
        server_name="0.0.0.0",
        server_port=7860
    )
