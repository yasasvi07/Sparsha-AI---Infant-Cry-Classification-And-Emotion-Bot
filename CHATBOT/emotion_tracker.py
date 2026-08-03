"""
Emotion State Tracker
Maintains conversation emotion history and computes emotional patterns
"""

from collections import deque
from typing import Dict, List, Optional
import numpy as np

class EmotionStateTracker:
    def __init__(self, history_size: int = 3):
        """
        Initialize emotion state tracker
        
        Args:
            history_size: Number of recent emotions to track
        """
        self.history_size = history_size
        self.emotion_history = deque(maxlen=history_size)
        self.full_history = []  # Keep complete history for analysis
        
    def add_emotion(self, emotion_data: Dict) -> None:
        """
        Add new emotion to tracking history
        
        Args:
            emotion_data: Dict with emotion, confidence, numeric_value
        """
        self.emotion_history.append(emotion_data)
        self.full_history.append(emotion_data)
    
    def get_dominant_emotion(self) -> str:
        """Get the most frequent emotion in recent history"""
        if not self.emotion_history:
            return 'neutral'
        
        # Count emotions in recent history
        emotion_counts = {}
        for emotion_data in self.emotion_history:
            emotion = emotion_data['emotion']
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        # Return most frequent emotion
        return max(emotion_counts, key=emotion_counts.get)
    
    def get_persistent_emotion(self) -> Optional[str]:
        """Check if user has persistent emotion (same emotion for 2+ turns)"""
        if len(self.emotion_history) < 2:
            return None
        
        recent_emotions = [e['emotion'] for e in list(self.emotion_history)[-2:]]
        
        if recent_emotions[0] == recent_emotions[1]:
            return recent_emotions[0]
        
        return None
    
    def detect_emotional_stagnation(self) -> bool:
        """Detect if user is stuck in negative emotions"""
        if len(self.emotion_history) < 3:
            return False
        
        recent_values = [e['numeric_value'] for e in self.emotion_history]
        
        # Check if all recent emotions are negative
        return all(value < -0.3 for value in recent_values)
    
    def detect_emotional_escalation(self) -> bool:
        """Detect if emotions are getting more intense (negative)"""
        if len(self.emotion_history) < 3:
            return False
        
        values = [e['numeric_value'] for e in self.emotion_history]
        
        # Check if emotions are getting progressively worse
        return values[-1] < values[-2] < values[-3]
    
    def get_emotion_state_summary(self) -> Dict:
        """Get comprehensive emotion state summary"""
        if not self.emotion_history:
            return {
                'dominant_emotion': 'neutral',
                'persistent_emotion': None,
                'is_stagnant': False,
                'is_escalating': False,
                'recent_trend': 'stable',
                'average_sentiment': 0.0
            }
        
        recent_values = [e['numeric_value'] for e in self.emotion_history]
        
        # Calculate trend
        if len(recent_values) >= 2:
            if recent_values[-1] > recent_values[-2]:
                trend = 'improving'
            elif recent_values[-1] < recent_values[-2]:
                trend = 'declining'
            else:
                trend = 'stable'
        else:
            trend = 'stable'
        
        return {
            'dominant_emotion': self.get_dominant_emotion(),
            'persistent_emotion': self.get_persistent_emotion(),
            'is_stagnant': self.detect_emotional_stagnation(),
            'is_escalating': self.detect_emotional_escalation(),
            'recent_trend': trend,
            'average_sentiment': np.mean(recent_values),
            'history_length': len(self.emotion_history)
        }
    
    def get_recent_emotions(self) -> List[Dict]:
        """Get recent emotion history"""
        return list(self.emotion_history)
    
    def clear_history(self) -> None:
        """Clear emotion history (for new conversation)"""
        self.emotion_history.clear()
        self.full_history.clear()