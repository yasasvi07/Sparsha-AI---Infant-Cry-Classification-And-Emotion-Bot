import numpy as np
import pandas as pd
import librosa
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
import joblib

class BabyCryClassifier:
    """
    Baby Cry Classifier using 193 audio features:
    - 40 MFCCs
    - 12 chroma features
    - 128 mel-spectrogram features
    - 7 spectral contrast features
    - 6 tonnetz features
    """
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_mapping = {
            0: 'Belly Pain',
            1: 'Burping',
            2: 'Discomfort',
            3: 'Hungry',
            4: 'Tired'
        }
    
    def extract_features(self, audio_path, sr=22050):
        """
        Extract 193 features from audio file
        """
        try:
            # Load audio file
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
    
    def train(self, csv_path, model_type='random_forest'):
        """
        Train the classifier
        
        Args:
            model_type: 'knn', 'svm', 'decision_tree', 'random_forest', or 'xgboost'
        """
        print("Loading dataset...")
        df = pd.read_csv(csv_path)
        
        # Extract features and labels
        X = df.iloc[:, 2:].values  # All columns except file path and label
        y = df.iloc[:, 1].values   # Cry_Reason column
        
        print(f"Dataset shape: {X.shape}")
        print(f"Number of samples: {len(X)}")
        print(f"Number of features: {X.shape[1]}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        print(f"\nTraining {model_type} model...")
        
        if model_type == 'knn':
            self.model = KNeighborsClassifier(
                n_neighbors=5,
                weights='distance',
                metric='euclidean',
                n_jobs=-1
            )
        elif model_type == 'svm':
            self.model = SVC(
                kernel='rbf',
                C=10,
                gamma='scale',
                probability=True,
                random_state=42
            )
        elif model_type == 'decision_tree':
            self.model = DecisionTreeClassifier(
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            )
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'xgboost':
            self.model = xgb.XGBClassifier(
                n_estimators=200,
                max_depth=10,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_accuracy = self.model.score(X_train_scaled, y_train)
        test_accuracy = self.model.score(X_test_scaled, y_test)
        
        print(f"\nTraining Accuracy: {train_accuracy:.4f}")
        print(f"Testing Accuracy: {test_accuracy:.4f}")
        
        return train_accuracy, test_accuracy
    
    def predict(self, audio_path):
        """
        Predict cry reason from audio file
        """
        if self.model is None:
            raise ValueError("Model not trained. Please train or load a model first.")
        
        # Extract features
        features = self.extract_features(audio_path)
        
        if features is None:
            return None, None
        
        # Reshape and scale
        features = features.reshape(1, -1)
        features_scaled = self.scaler.transform(features)
        
        # Predict
        prediction = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]
        
        cry_reason = self.label_mapping[prediction]
        confidence = probabilities[prediction]
        
        return cry_reason, confidence, probabilities
    
    def save_model(self, model_path='baby_cry_model.pkl', scaler_path='scaler.pkl'):
        """
        Save trained model and scaler
        """
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        print(f"Model saved to {model_path}")
        print(f"Scaler saved to {scaler_path}")
    
    def load_model(self, model_path='baby_cry_model.pkl', scaler_path='scaler.pkl'):
        """
        Load trained model and scaler
        """
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        print("Model and scaler loaded successfully")


if __name__ == "__main__":
    # Initialize classifier
    classifier = BabyCryClassifier()
    
    results = {}
    
    # Train K-Nearest Neighbors
    print("=" * 60)
    print("Training K-Nearest Neighbors Model")
    print("=" * 60)
    classifier_knn = BabyCryClassifier()
    knn_train_acc, knn_test_acc = classifier_knn.train(
        'donateacry-corpus_features_final.csv',
        model_type='knn'
    )
    classifier_knn.save_model('baby_cry_knn_model.pkl', 'scaler_knn.pkl')
    results['KNN'] = (knn_train_acc, knn_test_acc)
    
    # Train Support Vector Machine
    print("\n" + "=" * 60)
    print("Training Support Vector Machine Model")
    print("=" * 60)
    classifier_svm = BabyCryClassifier()
    svm_train_acc, svm_test_acc = classifier_svm.train(
        'donateacry-corpus_features_final.csv',
        model_type='svm'
    )
    classifier_svm.save_model('baby_cry_svm_model.pkl', 'scaler_svm.pkl')
    results['SVM'] = (svm_train_acc, svm_test_acc)
    
    # Train Decision Tree
    print("\n" + "=" * 60)
    print("Training Decision Tree Model")
    print("=" * 60)
    classifier_dt = BabyCryClassifier()
    dt_train_acc, dt_test_acc = classifier_dt.train(
        'donateacry-corpus_features_final.csv',
        model_type='decision_tree'
    )
    classifier_dt.save_model('baby_cry_dt_model.pkl', 'scaler_dt.pkl')
    results['Decision Tree'] = (dt_train_acc, dt_test_acc)
    
    # Train Random Forest
    print("\n" + "=" * 60)
    print("Training Random Forest Model")
    print("=" * 60)
    classifier_rf = BabyCryClassifier()
    rf_train_acc, rf_test_acc = classifier_rf.train(
        'donateacry-corpus_features_final.csv',
        model_type='random_forest'
    )
    classifier_rf.save_model('baby_cry_rf_model.pkl', 'scaler_rf.pkl')
    results['Random Forest'] = (rf_train_acc, rf_test_acc)
    
    # Train XGBoost
    print("\n" + "=" * 60)
    print("Training XGBoost Model")
    print("=" * 60)
    classifier_xgb = BabyCryClassifier()
    xgb_train_acc, xgb_test_acc = classifier_xgb.train(
        'donateacry-corpus_features_final.csv',
        model_type='xgboost'
    )
    classifier_xgb.save_model('baby_cry_xgb_model.pkl', 'scaler_xgb.pkl')
    results['XGBoost'] = (xgb_train_acc, xgb_test_acc)
    
    # Summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE - MODEL COMPARISON")
    print("=" * 60)
    print(f"{'Model':<20} {'Train Accuracy':<20} {'Test Accuracy':<20}")
    print("-" * 60)
    for model_name, (train_acc, test_acc) in results.items():
        print(f"{model_name:<20} {train_acc:<20.4f} {test_acc:<20.4f}")
    print("=" * 60)
    
    # Find best model
    best_model = max(results.items(), key=lambda x: x[1][1])
    print(f"\nBest Model: {best_model[0]} (Test Accuracy: {best_model[1][1]:.4f})")

