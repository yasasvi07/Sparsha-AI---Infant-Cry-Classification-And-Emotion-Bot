# Baby Cry Classifier

A machine learning system that predicts the reason behind a baby's cry from audio files using 193 audio features.

## Features Used

The CryMLClassifier model utilizes **193 features** extracted from audio data:

- **40 MFCCs** (Mel-frequency cepstral coefficients)
- **12 Chroma features**
- **128 Mel-spectrogram features**
- **7 Spectral contrast features**
- **6 Tonnetz features**

## Cry Categories

The model classifies baby cries into 5 categories:

1. **Belly Pain** (0)
2. **Burping** (1)
3. **Discomfort** (2)
4. **Hungry** (3)
5. **Tired** (4)

## Installation

1. Install required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Train the Model

Train both Random Forest and XGBoost models:

```bash
python baby_cry_classifier.py
```

This will:
- Load the dataset from `donateacry-corpus_features_final.csv`
- Train Random Forest and XGBoost models
- Save trained models and scalers
- Display training and testing accuracies

### Step 2: Make Predictions

#### Option A: Single File Prediction (Command Line)

```bash
python predict_cry.py <audio_file_path> [model_type]
```

**Examples:**

```bash
# Using Random Forest (default)
python predict_cry.py baby_cry.wav

# Using XGBoost
python predict_cry.py baby_cry.wav xgboost

# Using K-Nearest Neighbors
python predict_cry.py baby_cry.wav knn

# Using Support Vector Machine
python predict_cry.py baby_cry.wav svm

# Using Decision Tree
python predict_cry.py baby_cry.wav decision_tree
```

#### Option B: Web Interface (Recommended)

Launch the interactive web application:

```bash
streamlit run app.py
```

Features:
- 📤 Drag-and-drop audio upload
- 🎵 Audio playback
- 🎯 One-click prediction
- 📊 Visual probability charts
- ⚙️ Model selection (KNN, SVM, Decision Tree, Random Forest, XGBoost)

#### Option C: Batch Prediction

Process multiple audio files at once:

```bash
python batch_predict.py <audio_folder> [output_csv] [model_type]
```

**Example:**

```bash
python batch_predict.py ./audio_samples predictions.csv random_forest
```

## Model Performance

The models are trained using:
- **K-Nearest Neighbors**: 5 neighbors, distance-weighted
- **Support Vector Machine**: RBF kernel, C=10
- **Decision Tree**: Max depth 20
- **Random Forest**: 200 estimators, max depth 20
- **XGBoost**: 200 estimators, max depth 10, learning rate 0.1

All models use:
- 80/20 train-test split
- Stratified sampling
- StandardScaler for feature normalization

When you run training, all 5 models are trained and you can compare their accuracies.

## Output Example

```
PREDICTION RESULTS
============================================================
Predicted Cry Reason: Hungry
Confidence: 87.45%

Probability Distribution:
------------------------------------------------------------
Belly Pain      | ██ 4.23%
Burping         | ███ 5.67%
Discomfort      | █ 2.65%
Hungry          | ███████████████████████████████████████████ 87.45%
============================================================
```

## File Structure

```
.
├── baby_cry_classifier.py          # Main classifier class with training
├── predict_cry.py                  # Single file prediction script
├── batch_predict.py                # Batch prediction for multiple files
├── app.py                          # Streamlit web interface
├── donateacry-corpus_features_final.csv  # Training dataset (457 samples)
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── QUICKSTART.md                   # Quick start guide
├── baby_cry_knn_model.pkl          # Trained KNN model (generated)
├── baby_cry_svm_model.pkl          # Trained SVM model (generated)
├── baby_cry_dt_model.pkl           # Trained Decision Tree model (generated)
├── baby_cry_rf_model.pkl           # Trained Random Forest model (generated)
├── baby_cry_xgb_model.pkl          # Trained XGBoost model (generated)
├── scaler_knn.pkl                  # KNN scaler (generated)
├── scaler_svm.pkl                  # SVM scaler (generated)
├── scaler_dt.pkl                   # Decision Tree scaler (generated)
├── scaler_rf.pkl                   # Random Forest scaler (generated)
└── scaler_xgb.pkl                  # XGBoost scaler (generated)
```

## Audio Requirements

- Format: WAV files
- Sample rate: 22050 Hz (automatically resampled)
- Duration: Up to 5 seconds analyzed

## Notes

- The feature extraction process uses the same 193 features as described in the CryMLClassifier documentation
- All 5 models (KNN, SVM, Decision Tree, Random Forest, XGBoost) are trained and saved
- Models can be reused without retraining
- Compare different models to find the best one for your use case
- Confidence: Higher confidence (>80%) indicates more reliable predictions
