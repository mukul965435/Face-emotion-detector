"""
Optimized preprocessing utilities for facial emotion recognition.
Handles face detection, cropping, and image processing efficiently.
"""

import cv2
import numpy as np
import os

class FaceDetector:
    """Handles real-time face detection using OpenCV efficiently."""
    
    def __init__(self, cascade_path=None):
        """
        Initialize face detector with optimized settings.
        
        Args:
            cascade_path: Path to Haar cascade file. If None, uses OpenCV's default.
        """
        if cascade_path and os.path.exists(cascade_path):
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
        else:
            # Use OpenCV's built-in face cascade
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
        
        # Check if cascade loaded successfully
        if self.face_cascade.empty():
            raise ValueError("Failed to load face cascade classifier")
        
        print("Face detector initialized successfully")
    
    def detect_faces(self, frame):
        """
        Detect faces in frame using optimized Haar cascade.
        
        Args:
            frame: BGR image frame
            
        Returns:
            List of (x, y, w, h) face rectangles
        """
        try:
            # Convert to grayscale for detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces with optimized parameters
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                maxSize=(300, 300)  # Limit maximum face size for performance
            )
            
            return faces
            
        except Exception as e:
            print(f"Error detecting faces: {e}")
            return np.array([])
    
    def crop_faces(self, frame, face_rectangles):
        """
        Crop face regions from frame with boundary checking.
        
        Args:
            frame: BGR image frame
            face_rectangles: List of (x, y, w, h) face rectangles
            
        Returns:
            List of cropped face images
        """
        face_crops = []
        frame_height, frame_width = frame.shape[:2]
        
        for (x, y, w, h) in face_rectangles:
            # Ensure coordinates are within frame bounds
            x = max(0, min(x, frame_width - 1))
            y = max(0, min(y, frame_height - 1))
            w = min(w, frame_width - x)
            h = min(h, frame_height - y)
            
            if w > 10 and h > 10:  # Minimum size check
                face_crop = frame[y:y+h, x:x+w]
                face_crops.append(face_crop)
        
        return face_crops

class ImageProcessor:
    """Handles image processing utilities efficiently."""
    
    @staticmethod
    def draw_face_boxes(frame, face_rectangles, emotions=None):
        """
        Draw bounding boxes around detected faces with emotion labels.
        
        Args:
            frame: BGR image frame
            face_rectangles: List of (x, y, w, h) face rectangles
            emotions: List of (emotion, confidence) tuples
            
        Returns:
            Frame with drawn bounding boxes and labels
        """
        for i, (x, y, w, h) in enumerate(face_rectangles):
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Add emotion label if available and confidence is reasonable
            if emotions and i < len(emotions):
                emotion, confidence = emotions[i]
                if confidence > 0.2:  # Lowered threshold to show more emotions
                    label = f"{emotion}: {confidence:.2f}"
                    
                    # Calculate text position
                    text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    text_x = x
                    text_y = y - 10 if y - 10 > text_size[1] else y + h + text_size[1]
                    
                    # Draw text background
                    cv2.rectangle(frame, 
                                (text_x, text_y - text_size[1] - 5),
                                (text_x + text_size[0], text_y + 5),
                                (0, 255, 0), -1)
                    
                    # Draw text
                    cv2.putText(frame, label, (text_x, text_y),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        return frame
    
    @staticmethod
    def draw_fps(frame, fps):
        """
        Draw FPS counter on frame.
        
        Args:
            frame: BGR image frame
            fps: Current FPS value
            
        Returns:
            Frame with FPS display
        """
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(frame, fps_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        return frame 