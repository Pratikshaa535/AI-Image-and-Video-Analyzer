
"""
Video Analysis Module
Analyzes videos frame-by-frame
"""

import cv2
import numpy as np
from PIL import Image
import tempfile
import os
from tqdm import tqdm
from custom_model_loader import CustomAIDetector

class VideoAnalyzer:
    """Analyze videos for AI-generated content"""
   
    def __init__(self, model_path='models/best_ai_detector.pth'):
        self.detector = CustomAIDetector(model_path)
   
    def analyze_video(self, video_path, frames_to_sample=10):
        """
        Analyze video by sampling frames
       
        Args:
            video_path: Path to video file
            frames_to_sample: Number of frames to analyze
       
        Returns:
            dict: Analysis results
        """
       
        print(f"\n🎬 Analyzing video: {video_path}")
       
        try:
            # Open video
            cap = cv2.VideoCapture(video_path)
           
            if not cap.isOpened():
                return {"error": "Could not open video file"}
           
            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
           
            print(f"  Duration: {duration:.1f}s | Frames: {total_frames} | FPS: {fps:.1f}")
           
            # Calculate frame indices to sample
            if total_frames < frames_to_sample:
                frame_indices = list(range(total_frames))
            else:
                step = total_frames // frames_to_sample
                frame_indices = [i * step for i in range(frames_to_sample)]
           
            # Analyze frames
            frame_results = []
            ai_count = 0
            real_count = 0
            total_confidence = 0
           
            for frame_num in tqdm(frame_indices, desc="Analyzing frames"):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
               
                if not ret:
                    continue
               
                # Convert to PIL Image
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
               
                # Analyze frame
                result = self.detector.predict(frame_pil)
               
                frame_results.append({
                    'frame': frame_num,
                    'timestamp': f"{frame_num/fps:.2f}s",
                    'prediction': result['prediction'],
                    'confidence': result['confidence']
                })
               
                if 'AI' in result['prediction']:
                    ai_count += 1
                else:
                    real_count += 1
               
                total_confidence += result['confidence']
           
            cap.release()
           
            # Aggregate results
            avg_confidence = total_confidence / len(frame_results) if frame_results else 0
           
            # Determine overall verdict
            if ai_count > real_count:
                overall_verdict = "Likely AI-Generated Video"
                verdict_confidence = (ai_count / len(frame_results)) * 100
            elif real_count > ai_count:
                overall_verdict = "Likely Real/Human-Created Video"
                verdict_confidence = (real_count / len(frame_results)) * 100
            else:
                overall_verdict = "Mixed - Contains Both Real and AI Frames"
                verdict_confidence = 50
           
            results = {
                'video_info': {
                    'duration': f"{duration:.2f}s",
                    'total_frames': total_frames,
                    'fps': f"{fps:.1f}",
                    'resolution': f"{width}x{height}",
                    'frames_analyzed': len(frame_results)
                },
                'overall_verdict': {
                    'prediction': overall_verdict,
                    'confidence': f"{verdict_confidence:.1f}%",
                    'ai_frames': ai_count,
                    'real_frames': real_count,
                    'avg_confidence': f"{avg_confidence:.1f}%"
                },
                'frame_analysis': frame_results,
                'summary': self._generate_summary(frame_results, ai_count, real_count)
            }
           
            print(f"✅ Analysis complete!")
           
            return results
       
        except Exception as e:
            return {"error": f"Video analysis failed: {str(e)}"}
   
    def _generate_summary(self, frame_results, ai_count, real_count):
        """Generate human-readable summary"""
       
        total = ai_count + real_count
       
        if ai_count == 0:
            return "All analyzed frames appear to be real/human-created. This video is likely authentic."
        elif real_count == 0:
            return "All analyzed frames appear to be AI-generated. This video is likely fully synthetic."
        else:
            ai_percent = (ai_count / total) * 100
            if ai_percent > 70:
                return f"Majority ({ai_percent:.0f}%) of frames are AI-generated. Video is likely mostly synthetic."
            elif ai_percent > 30:
                return f"Mixed content detected ({ai_percent:.0f}% AI). Video may contain both real and synthetic elements."
            else:
                return f"Mostly real content ({100-ai_percent:.0f}% real). Some AI-generated elements detected."

# Test function
if __name__ == "__main__":
    print("Video Analyzer Module Loaded")
    print("Use this in your main app to analyze videos!")