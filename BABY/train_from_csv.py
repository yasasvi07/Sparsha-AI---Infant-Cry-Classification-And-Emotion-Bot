"""
Train models using pre-extracted features from CSV
This is faster and uses the existing CSV features
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
import joblib

def train_all_models():
    """Train all 5 models using CSV features"""
    
    print("Loading dataset from CSV...")
    df = pd.read_csv('donateacry-corpus_features_final.csv')
    
    # Extract features and labels
    X = df.iloc[:, 2:].values  # All columns except file path and label
    y = df.iloc[:, 1].values   # Cry_Reason column
    
    print(f"Dataset shape: {X.shape}")
    print(f"Number of samples: {len(X)}")
    print(f"Number of features: {X.shape[1]}")
    print(f"Classes: {np.unique(y)}")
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
    joblib.dump(scaler, 'scaler_csv.pkl')
    print("✓ Scaler saved\n")
    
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
        model_file = f'baby_cry_{model_name}_model.pkl'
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
    print("\nNote: These models work with CSV features, not raw audio files.")
    print("To predict from audio, use the full feature extraction version.")

if __name__ == "__main__":
    train_all_models()
