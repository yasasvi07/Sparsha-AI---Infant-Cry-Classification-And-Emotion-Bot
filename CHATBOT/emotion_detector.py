"""
Emotion Detection Module using DistilBERT
Core component for detecting emotions from user text without passing them directly to LLM
"""

from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch
from typing import Dict, List, Tuple

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    print("Warning: NumPy not available, using Python built-ins")

class EmotionDetector:
    def __init__(self):
        """Initialize DistilBERT-based emotion detector"""
        try:
            # Use DistilBERT fine-tuned for emotion classification
            model_name = "j-hartmann/emotion-english-distilroberta-base"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            
            # Create pipeline
            self.emotion_pipeline = pipeline(
                "text-classification",
                model=self.model,
                tokenizer=self.tokenizer,
                return_all_scores=True,
                device=-1  # CPU
            )
            
            print("✓ DistilBERT emotion detector initialized successfully")
            
        except Exception as e:
            print(f"Error initializing DistilBERT: {e}")
            self.emotion_pipeline = None
        
        # Emotion mapping to numeric values (for improvement calculation)
        self.emotion_values = {
            'joy': 1.0,
            'neutral': 0.0,
            'sadness': -1.0,
            'anger': -0.8,
            'fear': -0.6,
            'surprise': 0.2,
            'disgust': -0.7,
            'love': 0.8
        }
        
        # Supported emotions for this system
        self.supported_emotions = ['happy', 'sad', 'angry', 'neutral']
        
    def detect_emotion(self, text: str) -> Dict:
        """
        Detect emotion from text using DistilBERT with improved accuracy
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dict with emotion, confidence, and numeric value
        """
        try:
            if not self.emotion_pipeline:
                return self._fallback_detection(text)
            
            # Get predictions from DistilBERT
            results = self.emotion_pipeline(text)[0]
            
            # Sort by confidence
            sorted_results = sorted(results, key=lambda x: x['score'], reverse=True)
            
            # Get top 2 emotions
            best_emotion = sorted_results[0]
            second_emotion = sorted_results[1] if len(sorted_results) > 1 else None
            
            # If neutral is detected but with low confidence, check second emotion
            if best_emotion['label'].lower() == 'neutral' and best_emotion['score'] < 0.6:
                if second_emotion and second_emotion['score'] > 0.25:
                    # Use second emotion if it's significant
                    best_emotion = second_emotion
            
            # Map to our supported emotions
            mapped_emotion = self._map_emotion(best_emotion['label'])
            
            # Get numeric value for improvement calculation
            numeric_value = self.emotion_values.get(best_emotion['label'].lower(), 0.0)
            
            # Boost confidence for non-neutral emotions
            confidence = best_emotion['score']
            if mapped_emotion != 'neutral':
                confidence = min(confidence * 1.1, 1.0)
            
            return {
                'emotion': mapped_emotion,
                'confidence': confidence,
                'numeric_value': numeric_value,
                'raw_label': best_emotion['label'],
                'raw_predictions': results
            }
            
        except Exception as e:
            print(f"Error in emotion detection: {e}")
            return self._fallback_detection(text)
    
    def _map_emotion(self, detected_emotion: str) -> str:
        """Map DistilBERT emotions to our 4 supported emotions"""
        emotion_mapping = {
            'joy': 'happy',
            'happiness': 'happy',
            'sadness': 'sad',
            'anger': 'angry',
            'fear': 'sad',  # Map fear to sad for simplicity
            'surprise': 'neutral',
            'disgust': 'angry',
            'love': 'happy',
            'neutral': 'neutral'
        }
        
        return emotion_mapping.get(detected_emotion.lower(), 'neutral')
    
    def _fallback_detection(self, text: str) -> Dict:
        """Enhanced keyword-based fallback with better emotion detection"""
        text_lower = text.lower()
        
        # Enhanced keyword lists for better detection
        happy_keywords = ['happy', 'joy', 'great', 'wonderful', 'excited', 'good', 'amazing', 
                         'fantastic', 'love', 'excellent', 'perfect', 'awesome', 'glad', 'pleased',
                         'delighted', 'cheerful', 'joyful', 'thrilled', 'content', 'satisfied',
                         'khush', 'achha', 'accha', 'santosham', 'santhosham', 'magizhchi',
                         'feliz', 'contento', 'heureux', 'glucklich', 'سعيد', 'खुश']
        
        sad_keywords = ['sad', 'depressed', 'down', 'upset', 'hurt', 'unhappy', 'miserable', 'low',
                       'disappointed', 'lonely', 'blue', 'gloomy', 'heartbroken', 'crying',
                       'tears', 'sorrow', 'grief', 'melancholy', 'dejected',
                       'dukh', 'dukhi', 'udas', 'kashtam', 'badha', 'triste', 'traurig',
                       'حزين', 'दुखी', 'உடம்பு', 'బాధ']
        
        angry_keywords = ['angry', 'mad', 'furious', 'annoyed', 'irritated', 'frustrated', 'kill',
                         'rage', 'outraged', 'livid', 'enraged', 'infuriated', 'hostile',
                         'resentful', 'bitter', 'aggravated',
                         'gussa', 'gussa', 'kopam', 'kovam', 'enojo', 'enojado', 'fache',
                         'wutend', 'غاضب', 'गुस्सा']
        
        fear_keywords = ['scared', 'afraid', 'fear', 'worried', 'anxious', 'nervous', 'chasing',
                        'terrified', 'frightened', 'panic', 'stress', 'concerned', 'uneasy',
                        'dar', 'darr', 'bhay', 'bhayam', 'bayam', 'miedo', 'peur', 'angst',
                        'خائف', 'डर']
        
        # Count matches for each emotion
        happy_count = sum(1 for word in happy_keywords if word in text_lower)
        sad_count = sum(1 for word in sad_keywords if word in text_lower)
        angry_count = sum(1 for word in angry_keywords if word in text_lower)
        fear_count = sum(1 for word in fear_keywords if word in text_lower)
        
        # Determine emotion based on highest count
        counts = {
            'happy': (happy_count, 1.0),
            'sad': (sad_count, -1.0),
            'angry': (angry_count, -0.8),
            'fear': (fear_count, -0.6)
        }
        
        max_emotion = max(counts.items(), key=lambda x: x[1][0])
        
        if max_emotion[1][0] > 0:
            confidence = min(0.6 + (max_emotion[1][0] * 0.1), 0.95)
            return {
                'emotion': 'sad' if max_emotion[0] == 'fear' else max_emotion[0],
                'confidence': confidence,
                'numeric_value': max_emotion[1][1],
                'raw_label': max_emotion[0]
            }
        
        return {'emotion': 'neutral', 'confidence': 0.5, 'numeric_value': 0.0, 'raw_label': 'neutral'}
    
    def get_emotion_history_analysis(self, emotion_history: List[Dict]) -> Dict:
        """Analyze emotion history for patterns"""
        if not emotion_history:
            return {'trend': 'stable', 'average_value': 0.0}
        
        values = [e['numeric_value'] for e in emotion_history]
        
        # Calculate trend
        if len(values) >= 3:
            if NUMPY_AVAILABLE:
                recent_avg = np.mean(values[-3:])
                older_avg = np.mean(values[:-3]) if len(values) > 3 else recent_avg
            else:
                recent_avg = sum(values[-3:]) / len(values[-3:])
                older_avg = sum(values[:-3]) / len(values[:-3]) if len(values) > 3 else recent_avg
            
            if recent_avg > older_avg + 0.2:
                trend = 'improving'
            elif recent_avg < older_avg - 0.2:
                trend = 'declining'
            else:
                trend = 'stable'
        else:
            trend = 'stable'
        
        if NUMPY_AVAILABLE:
            avg_value = np.mean(values)
            recent_average = np.mean(values[-3:]) if len(values) >= 3 else np.mean(values)
        else:
            avg_value = sum(values) / len(values)
            recent_average = sum(values[-3:]) / len(values[-3:]) if len(values) >= 3 else sum(values) / len(values)
        
        return {
            'trend': trend,
            'average_value': avg_value,
            'recent_average': recent_average
        }
