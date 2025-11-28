"""
Simple emotion detection model - clean foundation for custom development.
"""

import os
import numpy as np

# Try to import TensorFlow, but don't fail if it's not available
try:
    from tensorflow.keras.models import load_model
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("TensorFlow not available, using rule-based emotion detection")

class BasicEmotionModel:
    """Rule-based emotion detection for all 7 basic emotions."""
    
    def __init__(self, emotions, debug_mode=False):
        self.emotions = emotions
        self.input_shape = (48, 48)
        self.debug_mode = debug_mode  # Debug output is now off by default
        # Indices: 0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral
    
    def predict(self, input_data, verbose=0):
        """Predict emotions using simplified rule-based detection."""
        batch_size = input_data.shape[0]
        predictions = []
        
        for i in range(batch_size):
            face_img = input_data[i, :, :, 0]  # Remove channel dimension
            emotion_probs = self._detect_emotions(face_img)
            predictions.append(emotion_probs)
        
        return np.array(predictions)
    
    def _detect_emotions(self, face_img):
        """Detect 7 basic emotions using simple region-based rules."""
        emotion_probs = np.zeros(len(self.emotions))
        height, width = face_img.shape

        # Use mean values in regions for simple rules
        mouth_region = face_img[2*height//3:, :]
        eyes_region = face_img[:height//3, :]
        middle_region = face_img[height//3:2*height//3, :]
        mouth_mean = np.mean(mouth_region)
        eyes_mean = np.mean(eyes_region)
        middle_mean = np.mean(middle_region)

        # Simple rules for 7 emotions (user should adjust thresholds as needed):
        # These are just placeholders for demonstration
        if mouth_mean > 0.6:
            emotion_probs[3] = 1.0  # Happy
            detected_emotion = "Happy"
        elif mouth_mean < 0.3 and eyes_mean < 0.3:
            emotion_probs[2] = 1.0  # Fear
            detected_emotion = "Fear"
        elif eyes_mean > 0.6:
            emotion_probs[0] = 1.0  # Angry
            detected_emotion = "Angry"
        elif mouth_mean < 0.25 and middle_mean < 0.25:
            emotion_probs[1] = 1.0  # Disgust
            detected_emotion = "Disgust"
        elif mouth_mean < 0.4 and eyes_mean < 0.4:
            emotion_probs[4] = 1.0  # Sad
            detected_emotion = "Sad"
        elif mouth_mean > 0.5 and eyes_mean > 0.5:
            emotion_probs[5] = 1.0  # Surprise
            detected_emotion = "Surprise"
        else:
            emotion_probs[6] = 1.0  # Neutral
            detected_emotion = "Neutral"

        if self.debug_mode:
            print(f"\n=== FACE ANALYSIS (SIMPLE) ===")
            print(f"Mouth mean: {mouth_mean:.3f}, Eyes mean: {eyes_mean:.3f}, Middle mean: {middle_mean:.3f}")
            print(f"=== RESULT: {detected_emotion} ===")
        return emotion_probs

class DeepEmotionModel:
    """Deep learning emotion detection using TensorFlow."""
    def __init__(self, model, emotions):
        self.model = model
        self.emotions = emotions
        self.input_shape = (48, 48)

    def predict(self, input_data, verbose=0):
        preds = self.model.predict(input_data, verbose=verbose)
        return preds

class ModelLoader:
    """Handles loading and managing emotion recognition models."""
    def __init__(self, model_dir="models"):
        self.model_dir = model_dir
        self.model_path = os.path.join(model_dir, "emotion_model.h5")
        # All 7 basic emotions
        self.emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        os.makedirs(model_dir, exist_ok=True)

    def load_model(self):
        """Load the best available emotion recognition model."""
        if TENSORFLOW_AVAILABLE:
            try:
                if os.path.exists(self.model_path):
                    print(f"Loading deep learning model from {self.model_path}")
                    model = load_model(self.model_path, compile=False)
                    return DeepEmotionModel(model, self.emotions)
                else:
                    print("Deep learning model not found, using rule-based detection")
                    return BasicEmotionModel(self.emotions)
            except Exception as e:
                print(f"Error loading deep learning model: {e}")
                print("Falling back to rule-based detection")
                return BasicEmotionModel(self.emotions)
        else:
            print("TensorFlow not available, using rule-based emotion detection")
            return BasicEmotionModel(self.emotions)

    def get_emotions(self):
        return self.emotions 