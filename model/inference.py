"""
Optimized inference utilities for facial emotion recognition.
Handles model prediction and post-processing efficiently.
"""

import numpy as np
import cv2

class EmotionPredictor:
    """Handles emotion prediction using the loaded model efficiently."""
    
    def __init__(self, model, emotions):
        self.model = model
        self.emotions = emotions
        # Try to get input shape from the model itself
        try:
            # Keras models: model.input_shape is (None, H, W, C)
            self.input_shape = model.model.input_shape[1:3] if hasattr(model, 'model') and hasattr(model.model, 'input_shape') else model.input_shape[1:3]
        except Exception:
            self.input_shape = (48, 48)  # Fallback

    def preprocess_face(self, face_img):
        """
        Preprocess face image for model inference efficiently.
        Args:
            face_img: BGR face image from OpenCV
        Returns:
            Preprocessed image ready for model input
        """
        try:
            # Convert BGR to grayscale directly (more efficient)
            if len(face_img.shape) == 3:
                face_gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            else:
                face_gray = face_img
            # Resize to model input size (auto-detected)
            face_resized = cv2.resize(face_gray, self.input_shape)
            # Normalize pixel values to [0, 1]
            face_normalized = face_resized.astype('float32') / 255.0
            # Add batch and channel dimensions
            face_batch = np.expand_dims(face_normalized, axis=[0, -1])
            return face_batch
        except Exception as e:
            print(f"Error preprocessing face: {e}")
            # Return a neutral face if preprocessing fails
            neutral_face = np.ones(self.input_shape, dtype='float32') * 0.5
            return np.expand_dims(neutral_face, axis=[0, -1])

    def predict_emotion(self, face_img):
        """
        Predict emotion from face image with improved error handling.
        Args:
            face_img: BGR face image from OpenCV
        Returns:
            tuple: (emotion_label, confidence_score)
        """
        try:
            # Preprocess the face
            processed_face = self.preprocess_face(face_img)
            # Get model prediction
            predictions = self.model.predict(processed_face, verbose=0)
            # Get predicted emotion and confidence
            emotion_idx = np.argmax(predictions[0])
            confidence = predictions[0][emotion_idx]
            emotion_label = self.emotions[emotion_idx]
            return emotion_label, confidence
        except Exception as e:
            print(f"Error during emotion prediction: {e}")
            return "Neutral", 0.5

    def predict_emotions_batch(self, face_images):
        """
        Predict emotions for multiple faces efficiently.
        Args:
            face_images: List of BGR face images
        Returns:
            List of (emotion_label, confidence_score) tuples
        """
        if not face_images:
            return []
        try:
            # Preprocess all faces
            processed_faces = []
            for face_img in face_images:
                processed_face = self.preprocess_face(face_img)
                processed_faces.append(processed_face[0])  # Remove batch dimension
            # Stack into batch
            batch = np.stack(processed_faces)
            # Get predictions
            predictions = self.model.predict(batch, verbose=0)
            # Process results
            results = []
            for pred in predictions:
                emotion_idx = np.argmax(pred)
                confidence = pred[emotion_idx]
                emotion_label = self.emotions[emotion_idx]
                results.append((emotion_label, confidence))
            return results
        except Exception as e:
            print(f"Error during batch emotion prediction: {e}")
            return [("Neutral", 0.5)] * len(face_images) 