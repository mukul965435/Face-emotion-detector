"""
Simple Facial Emotion Recognition System
Clean foundation for custom development.
"""

import cv2
import time
import numpy as np
import os
import sys
from collections import deque, Counter

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model.load_model import ModelLoader
from model.inference import EmotionPredictor
from utils.preprocessing import FaceDetector, ImageProcessor
from utils.feedback import EmotionFeedback, save_manual_snapshot

class SimpleEmotionApp:
    """Simple emotion recognition application - foundation for custom development."""
    
    def __init__(self):
        """Initialize the application."""
        print("Initializing Simple Emotion Recognition System...")
        
        try:
            # Initialize model
            self.model_loader = ModelLoader()
            self.model = self.model_loader.load_model()
            self.emotions = self.model_loader.get_emotions()
            self.predictor = EmotionPredictor(self.model, self.emotions)
            
            # Initialize face detector
            self.face_detector = FaceDetector()
            
            # Initialize feedback system
            self.feedback = EmotionFeedback()
            
            # Debug mode control
            self.debug_mode = False
            
            self.prediction_history = deque(maxlen=10)  # Store last 10 predictions
            
            print("System initialized successfully!")
            
        except Exception as e:
            print(f"Error initializing system: {e}")
            raise
    
    def toggle_debug_mode(self):
        """Toggle debug mode on/off."""
        if hasattr(self.model, 'debug_mode'):
            self.model.debug_mode = not self.model.debug_mode
            self.debug_mode = self.model.debug_mode
            status = "ON" if self.debug_mode else "OFF"
            print(f"\n=== DEBUG MODE: {status} ===")
            if self.debug_mode:
                print("You will now see detailed facial analysis in real-time!")
                print("Try making different expressions to see the values change.")
    
    def process_frame(self, frame):
        """Process a single frame."""
        # Detect faces
        faces = self.face_detector.detect_faces(frame)
        
        if len(faces) == 0:
            return frame
        
        # Crop faces for emotion detection
        face_crops = self.face_detector.crop_faces(frame, faces)
        
        # Predict emotions for all faces
        emotions = []
        for face_crop in face_crops:
            try:
                emotion, confidence = self.predictor.predict_emotion(face_crop)
                self.prediction_history.append(emotion)
                most_common_emotion = Counter(self.prediction_history).most_common(1)[0][0]
                emotions.append((most_common_emotion, confidence))
                self.feedback.process_emotion_feedback(frame, most_common_emotion, confidence)
            except Exception as e:
                print(f"Error predicting emotion: {e}")
                emotions.append(("Neutral", 0.5))
        
        # Draw results on frame
        frame = ImageProcessor.draw_face_boxes(frame, faces, emotions)
        
        # Add debug mode indicator
        if self.debug_mode:
            cv2.putText(frame, "DEBUG: ON", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return frame
    
    def run(self):
        """Main application loop."""
        # Start camera
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Camera started successfully!")
        print("Controls:")
        print("- Press 'q' to quit")
        print("- Press 's' to save snapshot")
        print("- Press 'd' to toggle DEBUG mode (see detailed analysis)")
        print("\nTry these expressions to test emotions:")
        print("😊 HAPPY: Smile widely with teeth showing")
        print("😢 SAD: Frown and pull down mouth corners")
        print("😲 SURPRISE: Open mouth wide and raise eyebrows")
        print("😠 ANGRY: Furrow brow and tighten jaw")
        print("🤢 DISGUST: Wrinkle nose and curl upper lip")
        print("😨 FEAR: Wide eyes and pale face")
        print("😐 NEUTRAL: Relaxed face")
        print("\nPress 'd' to see what the system is analyzing in real-time!")
        
        try:
            while True:
                # Capture frame
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame")
                    break
                
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Display frame
                cv2.imshow('Simple Emotion Recognition', processed_frame)
                
                # Handle key press
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save manual snapshot
                    save_manual_snapshot(frame)
                elif key == ord('d'):
                    # Toggle debug mode
                    self.toggle_debug_mode()
                
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("Application closed successfully.")

def main():
    """Main entry point."""
    print("=" * 50)
    print("Simple Facial Emotion Recognition System")
    print("=" * 50)
    
    try:
        app = SimpleEmotionApp()
        app.run()
    except Exception as e:
        print(f"Application error: {e}")
        print("Please check your camera and dependencies.")

if __name__ == "__main__":
    main() 





    # python "c:\Users\ritik\Desktop\aiml - Copy\main.py"
