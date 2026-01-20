
"""
Custom Model Loader
Load and use your trained AI detection model
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

class CustomAIDetector:
    """Wrapper for your trained AI detection model"""
   
    def __init__(self, model_path='models/best_ai_detector.pth'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._load_model(model_path)
        self.transform = self._get_transform()
       
        print(f"✅ Custom AI Detector loaded on {self.device}")
   
    def _load_model(self, model_path):
        """Load the trained model"""
       
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at: {model_path}")
       
        # Create model architecture (same as training)
        model = models.resnet50(pretrained=False)
       
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )
       
        # Load trained weights
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model = model.to(self.device)
        model.eval()
       
        return model
   
    def _get_transform(self):
        """Get image transformation"""
       
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
   
    def predict(self, image):
        """
        Predict if image is AI-generated
       
        Returns:
            dict: {
                'prediction': 'Real' or 'AI-Generated',
                'confidence': float (0-100),
                'probabilities': {'real': float, 'ai': float}
            }
        """
       
        # Ensure PIL Image
        if not isinstance(image, Image.Image):
            image = Image.open(image).convert('RGB')
       
        # Transform
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
       
        # Predict
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
           
            real_prob = probabilities[0].item()
            ai_prob = probabilities[1].item()
           
            # Get prediction
            predicted_class = torch.argmax(probabilities).item()
            confidence = max(real_prob, ai_prob) * 100
       
        result = {
            'prediction': 'Real/Human-Created' if predicted_class == 0 else 'AI-Generated',
            'confidence': confidence,
            'probabilities': {
                'real': real_prob * 100,
                'ai': ai_prob * 100
            },
            'model': 'Custom Trained Model'
        }
       
        return result

# Test function
def test_custom_detector():
    """Test the custom detector"""
   
    print("="*70)
    print("🧪 TESTING CUSTOM AI DETECTOR")
    print("="*70)
   
    try:
        detector = CustomAIDetector()
        print("✅ Model loaded successfully!")
       
        # Test with a dummy image
        test_img = Image.new('RGB', (224, 224), color=(100, 100, 100))
        result = detector.predict(test_img)
       
        print("\n📊 Test Prediction:")
        print(f"  Prediction: {result['prediction']}")
        print(f"  Confidence: {result['confidence']:.2f}%")
        print(f"  Real Probability: {result['probabilities']['real']:.2f}%")
        print(f"  AI Probability: {result['probabilities']['ai']:.2f}%")
       
        print("\n✅ Custom detector working!")
       
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure you've trained the model first!")

if __name__ == "__main__":
    test_custom_detector()