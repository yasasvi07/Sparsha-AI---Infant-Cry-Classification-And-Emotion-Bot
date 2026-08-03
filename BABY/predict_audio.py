"""
Predict from audio file using models trained on audio features
"""

import sys
import numpy as np
import librosa
import joblib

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
        print(f"Error extracting features: {e}")
        return None

def predict(audio_file, model_name='random_forest'):
    """Predict cry reason from audio file"""
    
    label_mapping = {
        0: 'Belly Pain',
        1: 'Burping',
        2: 'Discomfort',
        3: 'Hungry',
        4: 'Tired'
    }
    
    # Load model and scaler
    model_file = f'baby_cry_{model_name}_audio.pkl'
    scaler_file = 'scaler_audio.pkl'
    
    try:
        model = joblib.load(model_file)
        scaler = joblib.load(scaler_file)
        print(f"✓ Loaded {model_name} model\n")
    except FileNotFoundError:
        print(f"❌ Model not found: {model_file}")
        print("\nPlease train the models first:")
        print('  python train_from_audio.py "C:\\path\\to\\audio\\data"')
        return
    
    # Extract features
    print(f"Analyzing: {audio_file}")
    print("Extracting 193 features...")
    print("  - 40 MFCCs")
    print("  - 12 Chroma features")
    print("  - 128 Mel-spectrogram features")
    print("  - 7 Spectral contrast features")
    print("  - 6 Tonnetz features")
    print()
    
    features = extract_features(audio_file)
    
    if features is None:
        print("❌ Failed to extract features")
        return
    
    # Scale and predict
    features_scaled = scaler.transform(features.reshape(1, -1))
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    
    cry_reason = label_mapping[prediction]
    confidence = probabilities[prediction]
    
    # Display results
    print("=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)
    print(f"Predicted Cry Reason: {cry_reason}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print()
    print("Probability Distribution:")
    print("-" * 60)
    
    emoji_map = {
        'Belly Pain': '🤕',
        'Burping': '🍼',
        'Discomfort': '😣',
        'Hungry': '🍽️',
        'Tired': '😴'
    }
    
    for label_id, label_name in label_mapping.items():
        prob = probabilities[label_id]
        bar = "█" * int(prob * 50)
        emoji = emoji_map.get(label_name, '👶')
        print(f"{emoji} {label_name:15s} | {bar} {prob * 100:.2f}%")
    print("=" * 60)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_audio.py <audio_file> [model_name]")
        print('Example: python predict_audio.py "C:\\path\\to\\baby_cry.wav" random_forest')
        print("\nAvailable models: knn, svm, decision_tree, random_forest, xgboost")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    model_name = sys.argv[2] if len(sys.argv) > 2 else 'random_forest'
    
    predict(audio_file, model_name)
