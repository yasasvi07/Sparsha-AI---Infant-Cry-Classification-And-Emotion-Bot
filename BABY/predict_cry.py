import sys
import numpy as np
from baby_cry_classifier import BabyCryClassifier

def predict_baby_cry(audio_file_path, model_type='random_forest'):
    """
    Predict the reason behind a baby's cry from an audio file
    
    Args:
        audio_file_path: Path to the audio file (.wav format)
        model_type: 'knn', 'svm', 'decision_tree', 'random_forest', or 'xgboost'
    
    Returns:
        Prediction results
    """
    # Initialize classifier
    classifier = BabyCryClassifier()
    
    # Load the appropriate model
    model_files = {
        'knn': ('baby_cry_knn_model.pkl', 'scaler_knn.pkl'),
        'svm': ('baby_cry_svm_model.pkl', 'scaler_svm.pkl'),
        'decision_tree': ('baby_cry_dt_model.pkl', 'scaler_dt.pkl'),
        'random_forest': ('baby_cry_rf_model.pkl', 'scaler_rf.pkl'),
        'xgboost': ('baby_cry_xgb_model.pkl', 'scaler_xgb.pkl')
    }
    
    if model_type not in model_files:
        print(f"Error: Unknown model type '{model_type}'")
        print(f"Available models: {', '.join(model_files.keys())}")
        return None
    
    model_path, scaler_path = model_files[model_type]
    
    try:
        classifier.load_model(model_path, scaler_path)
    except FileNotFoundError:
        print(f"Error: Model files not found. Please train the model first by running:")
        print("python baby_cry_classifier.py")
        return None
    
    # Make prediction
    print(f"\nAnalyzing audio file: {audio_file_path}")
    print("Extracting 193 features...")
    print("- 40 MFCCs")
    print("- 12 Chroma features")
    print("- 128 Mel-spectrogram features")
    print("- 7 Spectral contrast features")
    print("- 6 Tonnetz features")
    print()
    
    result = classifier.predict(audio_file_path)
    
    if result[0] is None:
        print("Error: Could not process audio file")
        return None
    
    cry_reason, confidence, probabilities = result
    
    # Display results
    print("=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)
    print(f"Predicted Cry Reason: {cry_reason}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print()
    print("Probability Distribution:")
    print("-" * 60)
    for label_id, label_name in classifier.label_mapping.items():
        prob = probabilities[label_id]
        bar = "█" * int(prob * 50)
        print(f"{label_name:15s} | {bar} {prob * 100:.2f}%")
    print("=" * 60)
    
    return cry_reason, confidence


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_cry.py <audio_file_path> [model_type]")
        print("Example: python predict_cry.py baby_cry.wav random_forest")
        print("Model types: knn, svm, decision_tree, random_forest (default), xgboost")
        sys.exit(1)
    
    audio_path = sys.argv[1]
    model_type = sys.argv[2] if len(sys.argv) > 2 else 'random_forest'
    
    predict_baby_cry(audio_path, model_type)
