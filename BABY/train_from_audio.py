"""
Train models by extracting 193 features from actual audio files
This allows prediction from raw audio files
"""

import os
import sys
import numpy as np
import pandas as pd
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
import joblib
from tqdm import tqdm

def extract_features(audio_path, sr=22050):
    """Extract 193 features from audio file"""
    try:
        y, sr = librosa.load(audio_path, sr=sr, duration=5)
        
        # 40 MFCCs
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfccs_mean = np.mean(mfccs, axis=1)
        
        # 12 Chroma features
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=12)
        chroma_mean = np.mean(chroma, axis=1)
        
        # 128 Mel-spectrogram features
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        mel_spec_mean = np.mean(mel_spec_db, axis=1)
        
        # 7 Spectral contrast features
        spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
        spectral_contrast_mean = np.mean(spectral_contrast, axis=1)
        
        # 6 Tonnetz features
        tonnetz = librosa.feature.tonnetz(y=y, sr=sr)
        tonnetz_mean = np.mean(tonnetz, axis=1)
        
        # Combine all features (40 + 12 + 128 + 7 + 6 = 193)
        features = np.concatenate([
            mfccs_mean,
            chroma_mean,
            mel_spec_mean,
            spectral_contrast_mean,
            tonnetz_mean
        ])
        
        return features
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None

def load_audio_dataset(data_folder):
    """Load audio files and extract features"""
    
    # Category mapping
    categories = {
        'belly_pain': 0,
        'burping': 1,
        'discomfort': 2,
        'hungry': 3,
        'tired': 4
    }
    
    X = []
    y = []
    
    print("Scanning for audio files...")
    
    for category_name, label in categories.items():
        category_path = os.path.join(data_folder, category_name)
        
        if not os.path.exists(category_path):
            print(f"⚠️  Folder not found: {category_path}")
            continue
        
        audio_files = [f for f in os.listdir(category_path) if f.endswith('.wav')]
        print(f"Found {len(audio_files)} files in {category_name}")
        
        for audio_file in tqdm(audio_files, desc=f"Processing {category_name}"):
            audio_path = os.path.join(category_path, audio_file)
            features = extract_features(audio_path)
            
            if features is not None:
                X.append(features)
                y.append(label)
    
    return np.array(X), np.array(y)

def train_all_models(data_folder):
    """Train all 5 models from audio files"""
    
    print("=" * 60)
    print("TRAINING FROM AUDIO FILES")
    print("=" * 60)
    print(f"Data folder: {data_folder}\n")
    
    # Load and extract features
    X, y = load_audio_dataset(data_folder)
    
    if len(X) == 0:
        print("\n❌ No audio files found!")
        print("\nExpected folder structure:")
        print("  data_folder/")
        print("    ├── belly_pain/")
        print("    │   └── *.wav")
        print("    ├── burping/")
        print("    ├── discomfort/")
        print("    ├── hungry/")
        print("    └── tired/")
        return
    
    print(f"\n✓ Loaded {len(X)} audio samples")
    print(f"✓ Feature shape: {X.shape}")
    print(f"✓ Classes: {np.unique(y)}")
    print()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler for all models
    joblib.dump(scaler, 'scaler_audio.pkl')
    print("✓ Scaler saved to scaler_audio.pkl\n")
    
    models = {
        'knn': KNeighborsClassifier(n_neighbors=5, weights='distance', metric='euclidean', n_jobs=-1),
        'svm': SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42),
        'decision_tree': DecisionTreeClassifier(max_depth=20, min_samples_split=5, min_samples_leaf=2, random_state=42),
        'random_forest': RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1),
        'xgboost': xgb.XGBClassifier(n_estimators=200, max_depth=10, learning_rate=0.1, random_state=42, n_jobs=-1)
    }
    
    results = {}
    
    for model_name, model in models.items():
        print("=" * 60)
        print(f"Training {model_name.upper()} Model")
        print("=" * 60)
        
        model.fit(X_train_scaled, y_train)
        
        train_accuracy = model.score(X_train_scaled, y_train)
        test_accuracy = model.score(X_test_scaled, y_test)
        
        print(f"Training Accuracy: {train_accuracy:.4f}")
        print(f"Testing Accuracy: {test_accuracy:.4f}")
        
        # Save model
        model_file = f'baby_cry_{model_name}_audio.pkl'
        joblib.dump(model, model_file)
        print(f"✓ Model saved to {model_file}\n")
        
        results[model_name] = (train_accuracy, test_accuracy)
    
    # Summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE - MODEL COMPARISON")
    print("=" * 60)
    print(f"{'Model':<20} {'Train Accuracy':<20} {'Test Accuracy':<20}")
    print("-" * 60)
    for model_name, (train_acc, test_acc) in results.items():
        print(f"{model_name.upper():<20} {train_acc:<20.4f} {test_acc:<20.4f}")
    print("=" * 60)
    
    # Find best model
    best_model = max(results.items(), key=lambda x: x[1][1])
    print(f"\n🏆 Best Model: {best_model[0].upper()} (Test Accuracy: {best_model[1][1]:.4f})")
    print("\n✅ All models trained and saved!")
    print("\nYou can now predict from any audio file using:")
    print("  python predict_audio.py <audio_file> <model_name>")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python train_from_audio.py <data_folder>")
        print('Example: python train_from_audio.py "C:\\Users\\S Mudumba\\Desktop\\DeepInfant-main\\Data"')
        print("\nExpected folder structure:")
        print("  data_folder/")
        print("    ├── belly_pain/*.wav")
        print("    ├── burping/*.wav")
        print("    ├── discomfort/*.wav")
        print("    ├── hungry/*.wav")
        print("    └── tired/*.wav")
        sys.exit(1)
    
    data_folder = sys.argv[1]
    
    if not os.path.exists(data_folder):
        print(f"❌ Folder not found: {data_folder}")
        sys.exit(1)
    
    train_all_models(data_folder)
