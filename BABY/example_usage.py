"""
Example Usage of Baby Cry Classifier

This script demonstrates various ways to use the Baby Cry Classifier
"""

from baby_cry_classifier import BabyCryClassifier
import os

def example_1_train_model():
    """Example 1: Train a new model"""
    print("="*60)
    print("EXAMPLE 1: Training a Model")
    print("="*60)
    
    classifier = BabyCryClassifier()
    
    # Train with Random Forest
    print("\nTraining Random Forest...")
    train_acc, test_acc = classifier.train(
        'donateacry-corpus_features_final.csv',
        model_type='random_forest'
    )
    
    # Save the model
    classifier.save_model('my_rf_model.pkl', 'my_scaler.pkl')
    
    print(f"\nModel trained successfully!")
    print(f"Training Accuracy: {train_acc:.4f}")
    print(f"Testing Accuracy: {test_acc:.4f}")


def example_2_load_and_predict():
    """Example 2: Load existing model and make prediction"""
    print("\n" + "="*60)
    print("EXAMPLE 2: Load Model and Predict")
    print("="*60)
    
    # Check if model exists
    if not os.path.exists('baby_cry_rf_model.pkl'):
        print("\nModel not found. Please train the model first:")
        print("python baby_cry_classifier.py")
        return
    
    classifier = BabyCryClassifier()
    classifier.load_model('baby_cry_rf_model.pkl', 'scaler_rf.pkl')
    
    # Example audio file path (replace with your actual file)
    audio_file = 'path/to/your/baby_cry.wav'
    
    if os.path.exists(audio_file):
        print(f"\nPredicting for: {audio_file}")
        cry_reason, confidence, probabilities = classifier.predict(audio_file)
        
        print(f"\nPrediction: {cry_reason}")
        print(f"Confidence: {confidence*100:.2f}%")
        print("\nAll probabilities:")
        for label_id, label_name in classifier.label_mapping.items():
            print(f"  {label_name}: {probabilities[label_id]*100:.2f}%")
    else:
        print(f"\nAudio file not found: {audio_file}")
        print("Please provide a valid audio file path")


def example_3_compare_models():
    """Example 3: Compare Random Forest and XGBoost predictions"""
    print("\n" + "="*60)
    print("EXAMPLE 3: Compare Models")
    print("="*60)
    
    audio_file = 'path/to/your/baby_cry.wav'
    
    if not os.path.exists(audio_file):
        print(f"\nAudio file not found: {audio_file}")
        print("Please provide a valid audio file path")
        return
    
    # Random Forest
    print("\n--- Random Forest Prediction ---")
    rf_classifier = BabyCryClassifier()
    try:
        rf_classifier.load_model('baby_cry_rf_model.pkl', 'scaler_rf.pkl')
        rf_reason, rf_conf, _ = rf_classifier.predict(audio_file)
        print(f"Prediction: {rf_reason}")
        print(f"Confidence: {rf_conf*100:.2f}%")
    except FileNotFoundError:
        print("Random Forest model not found")
    
    # XGBoost
    print("\n--- XGBoost Prediction ---")
    xgb_classifier = BabyCryClassifier()
    try:
        xgb_classifier.load_model('baby_cry_xgb_model.pkl', 'scaler_xgb.pkl')
        xgb_reason, xgb_conf, _ = xgb_classifier.predict(audio_file)
        print(f"Prediction: {xgb_reason}")
        print(f"Confidence: {xgb_conf*100:.2f}%")
    except FileNotFoundError:
        print("XGBoost model not found")


def example_4_feature_extraction():
    """Example 4: Extract features from audio"""
    print("\n" + "="*60)
    print("EXAMPLE 4: Feature Extraction")
    print("="*60)
    
    audio_file = 'path/to/your/baby_cry.wav'
    
    if not os.path.exists(audio_file):
        print(f"\nAudio file not found: {audio_file}")
        print("Please provide a valid audio file path")
        return
    
    classifier = BabyCryClassifier()
    
    print(f"\nExtracting features from: {audio_file}")
    features = classifier.extract_features(audio_file)
    
    if features is not None:
        print(f"\nTotal features extracted: {len(features)}")
        print("\nFeature breakdown:")
        print(f"  MFCCs (40): features[0:40]")
        print(f"  Chroma (12): features[40:52]")
        print(f"  Mel-spectrogram (128): features[52:180]")
        print(f"  Spectral contrast (7): features[180:187]")
        print(f"  Tonnetz (6): features[187:193]")
        
        print(f"\nFirst 10 features: {features[:10]}")
    else:
        print("Error extracting features")


def example_5_custom_prediction():
    """Example 5: Custom prediction with detailed output"""
    print("\n" + "="*60)
    print("EXAMPLE 5: Custom Prediction with Details")
    print("="*60)
    
    audio_file = 'path/to/your/baby_cry.wav'
    
    if not os.path.exists(audio_file):
        print(f"\nAudio file not found: {audio_file}")
        print("Please provide a valid audio file path")
        return
    
    classifier = BabyCryClassifier()
    
    try:
        classifier.load_model('baby_cry_rf_model.pkl', 'scaler_rf.pkl')
    except FileNotFoundError:
        print("Model not found. Please train first.")
        return
    
    print(f"\nAnalyzing: {audio_file}")
    print("\nStep 1: Extracting 193 audio features...")
    features = classifier.extract_features(audio_file)
    
    if features is None:
        print("Error extracting features")
        return
    
    print("✓ Features extracted successfully")
    
    print("\nStep 2: Normalizing features...")
    features_scaled = classifier.scaler.transform(features.reshape(1, -1))
    print("✓ Features normalized")
    
    print("\nStep 3: Making prediction...")
    prediction = classifier.model.predict(features_scaled)[0]
    probabilities = classifier.model.predict_proba(features_scaled)[0]
    print("✓ Prediction complete")
    
    cry_reason = classifier.label_mapping[prediction]
    confidence = probabilities[prediction]
    
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"\n🎯 Predicted Cry Reason: {cry_reason}")
    print(f"📊 Confidence: {confidence*100:.2f}%")
    
    print("\n📈 Detailed Probabilities:")
    sorted_probs = sorted(
        [(classifier.label_mapping[i], probabilities[i]) for i in range(len(probabilities))],
        key=lambda x: x[1],
        reverse=True
    )
    
    for reason, prob in sorted_probs:
        bar = "█" * int(prob * 50)
        print(f"  {reason:15s} {bar} {prob*100:5.2f}%")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("BABY CRY CLASSIFIER - USAGE EXAMPLES")
    print("="*60)
    
    print("\nAvailable examples:")
    print("1. Train a new model")
    print("2. Load model and predict")
    print("3. Compare Random Forest vs XGBoost")
    print("4. Extract features from audio")
    print("5. Custom prediction with detailed steps")
    
    print("\n" + "="*60)
    
    # Uncomment the example you want to run:
    
    # example_1_train_model()
    # example_2_load_and_predict()
    # example_3_compare_models()
    # example_4_feature_extraction()
    # example_5_custom_prediction()
    
    print("\nTo run an example, uncomment the corresponding line in the script")
    print("and replace 'path/to/your/baby_cry.wav' with your actual audio file path")
