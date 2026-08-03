import os
import sys
import pandas as pd
from baby_cry_classifier import BabyCryClassifier
from tqdm import tqdm

def batch_predict(audio_folder, output_csv='predictions.csv', model_type='random_forest'):
    """
    Predict cry reasons for multiple audio files in a folder
    
    Args:
        audio_folder: Path to folder containing WAV files
        output_csv: Output CSV file path
        model_type: 'knn', 'svm', 'decision_tree', 'random_forest', or 'xgboost'
    """
    # Initialize classifier
    classifier = BabyCryClassifier()
    
    # Load model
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
        print(f"Error: Model files not found. Please train the model first.")
        return None
    
    # Get all WAV files
    audio_files = [f for f in os.listdir(audio_folder) if f.endswith('.wav')]
    
    if not audio_files:
        print(f"No WAV files found in {audio_folder}")
        return None
    
    print(f"Found {len(audio_files)} audio files")
    print(f"Using {model_type} model")
    print()
    
    # Process each file
    results = []
    
    for audio_file in tqdm(audio_files, desc="Processing"):
        audio_path = os.path.join(audio_folder, audio_file)
        
        try:
            result = classifier.predict(audio_path)
            
            if result[0] is not None:
                cry_reason, confidence, probabilities = result
                
                results.append({
                    'filename': audio_file,
                    'predicted_reason': cry_reason,
                    'confidence': confidence,
                    'prob_belly_pain': probabilities[0],
                    'prob_burping': probabilities[1],
                    'prob_discomfort': probabilities[2],
                    'prob_hungry': probabilities[3],
                    'prob_tired': probabilities[4]
                })
            else:
                results.append({
                    'filename': audio_file,
                    'predicted_reason': 'ERROR',
                    'confidence': 0,
                    'prob_belly_pain': 0,
                    'prob_burping': 0,
                    'prob_discomfort': 0,
                    'prob_hungry': 0,
                    'prob_tired': 0
                })
        except Exception as e:
            print(f"\nError processing {audio_file}: {e}")
            results.append({
                'filename': audio_file,
                'predicted_reason': 'ERROR',
                'confidence': 0,
                'prob_belly_pain': 0,
                'prob_burping': 0,
                'prob_discomfort': 0,
                'prob_hungry': 0,
                'prob_tired': 0
            })
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Save to CSV
    df.to_csv(output_csv, index=False)
    
    print(f"\n{'='*60}")
    print("BATCH PREDICTION COMPLETE")
    print(f"{'='*60}")
    print(f"Total files processed: {len(audio_files)}")
    print(f"Results saved to: {output_csv}")
    print()
    
    # Summary statistics
    print("Prediction Summary:")
    print("-" * 60)
    reason_counts = df[df['predicted_reason'] != 'ERROR']['predicted_reason'].value_counts()
    for reason, count in reason_counts.items():
        percentage = (count / len(audio_files)) * 100
        print(f"{reason:15s}: {count:3d} files ({percentage:5.1f}%)")
    
    errors = len(df[df['predicted_reason'] == 'ERROR'])
    if errors > 0:
        print(f"{'Errors':15s}: {errors:3d} files ({(errors/len(audio_files))*100:5.1f}%)")
    
    print(f"\nAverage confidence: {df[df['predicted_reason'] != 'ERROR']['confidence'].mean():.2%}")
    print(f"{'='*60}")
    
    return df


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python batch_predict.py <audio_folder> [output_csv] [model_type]")
        print("Example: python batch_predict.py ./audio_samples predictions.csv random_forest")
        print("Model types: knn, svm, decision_tree, random_forest (default), xgboost")
        sys.exit(1)
    
    audio_folder = sys.argv[1]
    output_csv = sys.argv[2] if len(sys.argv) > 2 else 'predictions.csv'
    model_type = sys.argv[3] if len(sys.argv) > 3 else 'random_forest'
    
    if not os.path.isdir(audio_folder):
        print(f"Error: {audio_folder} is not a valid directory")
        sys.exit(1)
    
    batch_predict(audio_folder, output_csv, model_type)
