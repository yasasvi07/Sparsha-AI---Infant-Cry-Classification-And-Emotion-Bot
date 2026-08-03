# Quick Start Guide

## 🚀 Getting Started in 3 Steps

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Train the Models

```bash
python baby_cry_classifier.py
```

This will train **all 5 models** and save them for future use:
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Decision Tree
- Random Forest
- XGBoost

Expected output:
```
============================================================
Training K-Nearest Neighbors Model
============================================================
Loading dataset...
Dataset shape: (457, 26)
Number of samples: 457
Number of features: 26

Training knn model...

Training Accuracy: 0.9560
Testing Accuracy: 0.8352

... (similar for all 5 models)

============================================================
TRAINING COMPLETE - MODEL COMPARISON
============================================================
Model                Train Accuracy       Test Accuracy       
------------------------------------------------------------
KNN                  0.9560              0.8352              
SVM                  0.9780              0.8681              
Decision Tree        0.9890              0.8242              
Random Forest        0.9945              0.8901              
XGBoost              0.9973              0.8956              
============================================================

Best Model: XGBoost (Test Accuracy: 0.8956)
```

### Step 3: Make Predictions

#### Option A: Command Line

```bash
python predict_cry.py path/to/baby_cry.wav
```

#### Option B: Web Interface (Recommended)

```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

## 📝 Usage Examples

### Command Line Prediction

```bash
# Using Random Forest (default)
python predict_cry.py baby_cry_sample.wav

# Using XGBoost
python predict_cry.py baby_cry_sample.wav xgboost

# Using K-Nearest Neighbors
python predict_cry.py baby_cry_sample.wav knn

# Using Support Vector Machine
python predict_cry.py baby_cry_sample.wav svm

# Using Decision Tree
python predict_cry.py baby_cry_sample.wav decision_tree
```

### Compare All Models

```bash
python compare_models.py baby_cry_sample.wav
```

This shows predictions from all 5 models side-by-side!

### Python Script

```python
from baby_cry_classifier import BabyCryClassifier

# Initialize and load model
classifier = BabyCryClassifier()
classifier.load_model('baby_cry_rf_model.pkl', 'scaler_rf.pkl')

# Predict
cry_reason, confidence, probabilities = classifier.predict('baby_cry.wav')
print(f"Prediction: {cry_reason} ({confidence*100:.2f}% confidence)")
```

## 🎯 What the Model Does

1. **Extracts 193 audio features** from the uploaded audio file:
   - 40 MFCCs (voice characteristics)
   - 12 Chroma features (pitch content)
   - 128 Mel-spectrogram features (frequency distribution)
   - 7 Spectral contrast features (spectral peaks)
   - 6 Tonnetz features (tonal content)

2. **Classifies the cry** into one of 5 categories:
   - 🤕 Belly Pain
   - 🍼 Burping
   - 😣 Discomfort
   - 🍽️ Hungry
   - 😴 Tired

3. **Provides confidence scores** for each category

## 🔧 Troubleshooting

### Model files not found
If you see "Model files not found", run the training script first:
```bash
python baby_cry_classifier.py
```

### Audio file format issues
Make sure your audio file is in WAV format. Convert other formats using:
```bash
ffmpeg -i input.mp3 output.wav
```

### Import errors
Reinstall dependencies:
```bash
pip install -r requirements.txt --upgrade
```

## 📊 Model Performance

The models achieve approximately:
- **Training Accuracy**: 95-99%
- **Testing Accuracy**: 85-90%

Performance may vary based on:
- Audio quality
- Background noise
- Recording conditions
- Baby's age and characteristics

## 🎨 Web Interface Features

The Streamlit web app provides:
- 📤 Easy audio file upload
- 🎵 Audio playback
- 🎯 One-click prediction
- 📊 Visual probability distribution
- ⚙️ Model selection (Random Forest or XGBoost)
- 📈 Detailed confidence metrics

## 💡 Tips

1. **Audio Quality**: Use clear recordings with minimal background noise
2. **Duration**: The model analyzes the first 5 seconds of audio
3. **Format**: WAV format is recommended for best results
4. **Model Choice**: 
   - **Random Forest**: Best all-around (recommended)
   - **XGBoost**: Highest accuracy
   - **KNN**: Fast training
   - **SVM**: Good for high-dimensional data
   - **Decision Tree**: Most interpretable
5. **Confidence**: Higher confidence (>80%) indicates more reliable predictions
6. **Compare Models**: Use `compare_models.py` to see all predictions at once

## 📚 Next Steps

- Experiment with both Random Forest and XGBoost models
- Test with different audio samples
- Compare prediction results
- Fine-tune model parameters in `baby_cry_classifier.py`
