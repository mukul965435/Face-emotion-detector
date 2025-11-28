"""
Simple feedback utilities for facial emotion recognition.
Handles manual snapshot saving only.
"""

import os
import cv2
import time
from datetime import datetime

class EmotionFeedback:
    """Simple feedback for detected emotions."""
    
    def __init__(self, snapshot_dir="snapshots"):
        self.snapshot_dir = snapshot_dir
        
        # Create snapshot directory
        os.makedirs(snapshot_dir, exist_ok=True)
        
        # Basic emotion settings - original 7 emotions
        self.emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        
        # Add cooldown to prevent infinite printing
        self.last_emotion_time = {}
        self.emotion_cooldown = 3.0  # Seconds between same emotion feedback
    
    def should_trigger_feedback(self, emotion):
        """Check if feedback should be triggered for this emotion."""
        current_time = time.time()
        last_time = self.last_emotion_time.get(emotion, 0)
        
        if current_time - last_time > self.emotion_cooldown:
            self.last_emotion_time[emotion] = current_time
            return True
        return False
    
    def process_emotion_feedback(self, frame, emotion, confidence):
        """
        Process feedback for detected emotion.
        
        Args:
            frame: BGR image frame
            emotion: Detected emotion
            confidence: Confidence score
        """
        # Only print feedback occasionally to prevent spam
        if confidence > 0.5 and self.should_trigger_feedback(emotion):
            print(f"Detected: {emotion} (confidence: {confidence:.2f})")

# Manual snapshot saving function
def save_manual_snapshot(frame, snapshot_dir="snapshots"):
    """Save a manual snapshot when 's' is pressed."""
    os.makedirs(snapshot_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"manual_snapshot_{timestamp}.jpg"
    filepath = os.path.join(snapshot_dir, filename)
    cv2.imwrite(filepath, frame)
    print(f"Manual snapshot saved: {filepath}") 