"""
Compare all 5 trained models on a test audio file
"""

import sys
from baby_cry_classifier import BabyCryClassifier
import os

def compare_all_models(audio_file):
    """
    Compare predictions from all 5 models
    """
    if not os.path.exists(audio_file):
        print(f"Error: Audio file not found: {audio_file}")
        return
    
    models = {
        'K-Nearest Neighbors': ('baby_cry_knn_model.pkl', 'scaler_knn.pkl'),
        'Support Vector Machine': ('baby_cry_svm_model.pkl', 'scaler_svm.pkl'),
        'Decision Tree': ('baby_cry_dt_model.pkl', 'scaler_dt.pkl'),
        'Random Forest': ('baby_cry_rf_model.pkl', 'scaler_rf.pkl'),
        'XGBoost': ('baby_cry_xgb_model.pkl', 'scaler_xgb.pkl')
    }
    
    print("=" * 80)
    print(f"COMPARING ALL MODELS ON: {audio_file}")
    print("=" * 80)
    print()
    
    results = []
    
    for model_name, (model_path, scaler_path) in models.items():
        try:
            classifier = BabyCryClassifier()
            classifier.load_model(model_path, scaler_path)
            
            cry_reason, confidence, probabilities = classifier.predict(audio_file)
            
            results.append({
                'model': model_name,
                'prediction': cry_reason,
                'confidence': confidence,
                'probabilities': probabilities
            })
            
            print(f"✓ {model_name:<25} → {cry_reason:<15} ({confidence*100:5.2f}%)")
            
        except FileNotFoundError:
            print(f"✗ {model_name:<25} → Model not found")
        except Exception as e:
            print(f"✗ {model_name:<25} → Error: {e}")
    
    if not results:
        print("\nNo models found. Please train the models first:")
        print("python baby_cry_classifier.py")
        return
    
    # Summary
    print("\n" + "=" * 80)
    print("DETAILED COMPARISON")
    print("=" * 80)
    
    # Get all unique predictions
    predictions = {}
    for result in results:
        pred = result['prediction']
        if pred not in predictions:
            predictions[pred] = []
        predictions[pred].append(result['model'])
    
    print("\nPredictions by Category:")
    print("-" * 80)
    for pred, models_list in predictions.items():
        print(f"{pred}: {', '.join(models_list)}")
    
    # Consensus
    print("\n" + "=" * 80)
    if len(predictions) == 1:
        consensus = list(predictions.keys())[0]
        print(f"🎯 CONSENSUS: All models agree → {consensus}")
    else:
        most_common = max(predictions.items(), key=lambda x: len(x[1]))
        print(f"📊 MAJORITY VOTE: {most_common[0]} ({len(most_common[1])}/{len(results)} models)")
    
    # Highest confidence
    highest_conf = max(results, key=lambda x: x['confidence'])
    print(f"⭐ HIGHEST CONFIDENCE: {highest_conf['model']} → {highest_conf['prediction']} ({highest_conf['confidence']*100:.2f}%)")
    
    # Average confidence per prediction
    print("\n" + "=" * 80)
    print("AVERAGE CONFIDENCE BY PREDICTION")
    print("=" * 80)
    
    pred_confidences = {}
    for result in results:
        pred = result['prediction']
        if pred not in pred_confidences:
            pred_confidences[pred] = []
        pred_confidences[pred].append(result['confidence'])
    
    for pred, confs in pred_confidences.items():
        avg_conf = sum(confs) / len(confs)
        print(f"{pred:<15}: {avg_conf*100:5.2f}% (from {len(confs)} model(s))")
    
    print("=" * 80)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python compare_models.py <audio_file_path>")
        print("Example: python compare_models.py baby_cry.wav")
        sys.exit(1)
    
    audio_path = sys.argv[1]
    compare_all_models(audio_path)
