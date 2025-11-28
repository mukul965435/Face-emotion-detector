# Optimized Facial Emotion Recognition System

A real-time facial emotion recognition system with improved performance and accuracy.

## Features

- **Real-time face detection** using optimized OpenCV Haar cascade
- **Emotion recognition** for 7 basic emotions: Happy, Sad, Angry, Surprise, Neutral, Disgust, Fear
- **Live video feed** with bounding boxes and emotion labels
- **FPS counter** display for performance monitoring
- **Automatic snapshot saving** for high-confidence emotion detections
- **Sound feedback** for specific emotions (Windows)
- **Modular, optimized code structure** for better performance
- **Improved error handling** and robustness

## Requirements

- Python 3.7+
- OpenCV 4.8+
- NumPy 1.21+
- Pillow 9.5+

## Installation

1. Clone or download this project
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the main application:
   ```bash
   python main.py
   ```

2. The system will initialize automatically

3. Controls:
   - Press 'q' to quit
   - Press 's' to save a manual snapshot

## Project Structure

```
aiml/
├── main.py                # Main optimized application
├── model/
│   ├── load_model.py      # Optimized model loading utilities
│   └── inference.py       # Efficient model inference
├── utils/
│   ├── preprocessing.py   # Optimized face detection and image processing
│   └── feedback.py        # Efficient sound and snapshot feedback
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Model

The system uses an optimized emotion detection algorithm that analyzes facial features including:
- Mouth region brightness and variance
- Eye region contrast
- Overall face brightness and contrast
- Middle face region analysis

## Performance Improvements

- **Optimized face detection** with better parameters
- **Efficient preprocessing** pipeline
- **Improved emotion detection** algorithm
- **Better error handling** and recovery
- **Reduced memory usage** and latency
- **Target FPS**: 25+ FPS on modern systems

## Customization

- Modify `utils/feedback.py` to change sound/snapshot triggers
- Adjust confidence thresholds in `main.py`
- Change camera settings in the `run()` method
- Customize emotion detection parameters in `model/load_model.py`

## Troubleshooting

- Ensure your webcam is working and accessible
- Check that all dependencies are installed correctly
- If face detection fails, the system will continue running
- For sound feedback issues, check Windows audio settings

## License

This project is for educational purposes. 