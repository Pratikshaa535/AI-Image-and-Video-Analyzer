"""
Filter Detection Module
Detects filters and edits applied to images
"""

import numpy as np
from PIL import Image   # ✅ IMPORTANT

class FilterDetector:
    """Detects filters applied to images"""

    def __init__(self):
        self.filter_signatures = self._load_filter_signatures()

    def _load_filter_signatures(self):
        return {
            'Valencia': {'warmth': 0.3, 'brightness': 0.15, 'saturation': 0.2},
            'Clarendon': {'contrast': 0.35, 'brightness': 0.1, 'saturation': 0.15},
            'Gingham': {'warmth': -0.1, 'saturation': -0.15, 'brightness': 0.05},
            'Juno': {'warmth': 0.4, 'contrast': 0.2, 'saturation': 0.25},
            'Lark': {'brightness': 0.2, 'saturation': -0.1, 'contrast': -0.05}
        }

    # ==================================================
    # 🔍 FILTER DETECTION (FIXED)
    # ==================================================
    def detect_filters(self, image):
        """
        Detect filters applied to image
        Returns primary + possible filters
        """
        try:
            if not isinstance(image, Image.Image):
                image = Image.open(image)

            props = self.analyze_image_properties(image)
            possible_filters = []

            for filter_name, signature in self.filter_signatures.items():
                score = 0
                count = 0

                for feature, value in signature.items():
                    if feature in props:
                        diff = abs(props[feature] - (0.5 + value))
                        score += max(0, 1 - diff)
                        count += 1

                confidence = (score / count) * 100 if count else 0
                possible_filters.append({
                    "filter": filter_name,
                    "confidence": round(confidence, 2)
                })

            possible_filters.sort(key=lambda x: x["confidence"], reverse=True)

            primary = possible_filters[0] if possible_filters else {
                "filter": "No Filter Detected",
                "confidence": 0
            }

            return {
                "primary_detected_filter": primary["filter"],
                "primary_confidence": f"{primary['confidence']}%",
                "possible_filters_used": possible_filters[:3],
                "image_properties": {
                    "Brightness": round(props["brightness"], 2),
                    "Contrast": round(props["contrast"], 2),
                    "Saturation": round(props["saturation"], 2),
                    "Warmth": round(props["warmth"], 2)
                }
            }

        except Exception as e:
            return {
                "error": f"Filter detection failed: {str(e)}",
                "primary_detected_filter": "Unknown",
                "possible_filters_used": []
            }

    # ==================================================
    # 📊 IMAGE PROPERTY ANALYSIS
    # ==================================================
    def analyze_image_properties(self, image):
        try:
            img_array = np.array(image)

            brightness = np.mean(img_array) / 255.0
            contrast = np.std(img_array) / 128.0

            if len(img_array.shape) == 3:
                r_mean = np.mean(img_array[:, :, 0])
                b_mean = np.mean(img_array[:, :, 2])
                warmth = (r_mean - b_mean) / 255.0
            else:
                warmth = 0.0

            hsv = image.convert("HSV")
            hsv_arr = np.array(hsv)
            saturation = np.mean(hsv_arr[:, :, 1]) / 255.0

            return {
                "brightness": brightness,
                "contrast": contrast,
                "warmth": warmth,
                "saturation": saturation
            }

        except:
            return {
                "brightness": 0.5,
                "contrast": 0.5,
                "warmth": 0.0,
                "saturation": 0.5
            }
