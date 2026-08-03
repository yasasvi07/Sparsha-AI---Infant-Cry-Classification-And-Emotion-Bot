"""
Emotion Improvement Metric Calculator
Research contribution: Measures emotional improvement after each response
"""

from typing import Dict, List, Optional

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    print("Warning: NumPy not available in improvement_metric, using Python built-ins")

class EmotionImprovementMetric:
    def __init__(self):
        """Initialize improvement metric calculator"""
        self.improvement_history = []
        self.conversation_improvements = []
    
    def calculate_improvement(self, emotion_before: Dict, emotion_after: Dict) -> float:
        """
        Calculate emotion improvement (ΔEmotion)
        
        Args:
            emotion_before: Emotion data before bot response
            emotion_after: Emotion data after bot response
            
        Returns:
            Improvement score (positive = improvement, negative = decline)
        """
        value_before = emotion_before.get('numeric_value', 0.0)
        value_after = emotion_after.get('numeric_value', 0.0)
        
        # Calculate raw improvement
        delta_emotion = value_after - value_before
        
        # Store improvement data
        improvement_data = {
            'emotion_before': emotion_before['emotion'],
            'emotion_after': emotion_after['emotion'],
            'value_before': value_before,
            'value_after': value_after,
            'delta_emotion': delta_emotion,
            'confidence_before': emotion_before.get('confidence', 0.0),
            'confidence_after': emotion_after.get('confidence', 0.0)
        }
        
        self.improvement_history.append(improvement_data)
        
        return delta_emotion
    
    def get_average_improvement(self) -> float:
        """Get average emotion improvement across all interactions"""
        if not self.improvement_history:
            return 0.0
        
        improvements = [data['delta_emotion'] for data in self.improvement_history]
        
        if NUMPY_AVAILABLE:
            return np.mean(improvements)
        else:
            return sum(improvements) / len(improvements)
    
    def get_improvement_trend(self, window_size: int = 5) -> str:
        """
        Get recent improvement trend
        
        Args:
            window_size: Number of recent interactions to analyze
            
        Returns:
            Trend description
        """
        if len(self.improvement_history) < window_size:
            return "insufficient_data"
        
        recent_improvements = [
            data['delta_emotion'] 
            for data in self.improvement_history[-window_size:]
        ]
        
        if NUMPY_AVAILABLE:
            avg_improvement = np.mean(recent_improvements)
        else:
            avg_improvement = sum(recent_improvements) / len(recent_improvements)
        
        if avg_improvement > 0.2:
            return "strongly_improving"
        elif avg_improvement > 0.05:
            return "improving"
        elif avg_improvement > -0.05:
            return "stable"
        elif avg_improvement > -0.2:
            return "declining"
        else:
            return "strongly_declining"
    
    def get_improvement_by_emotion_transition(self) -> Dict:
        """Analyze improvement by emotion transition patterns"""
        transitions = {}
        
        for data in self.improvement_history:
            transition = f"{data['emotion_before']} -> {data['emotion_after']}"
            
            if transition not in transitions:
                transitions[transition] = {
                    'count': 0,
                    'total_improvement': 0.0,
                    'average_improvement': 0.0
                }
            
            transitions[transition]['count'] += 1
            transitions[transition]['total_improvement'] += data['delta_emotion']
            transitions[transition]['average_improvement'] = (
                transitions[transition]['total_improvement'] / 
                transitions[transition]['count']
            )
        
        return transitions
    
    def get_success_rate(self, threshold: float = 0.1) -> float:
        """
        Calculate success rate (percentage of interactions that improved emotion)
        
        Args:
            threshold: Minimum improvement to consider successful
            
        Returns:
            Success rate as percentage
        """
        if not self.improvement_history:
            return 0.0
        
        successful_interactions = sum(
            1 for data in self.improvement_history 
            if data['delta_emotion'] >= threshold
        )
        
        return (successful_interactions / len(self.improvement_history)) * 100
    
    def get_detailed_metrics(self) -> Dict:
        """Get comprehensive improvement metrics"""
        if not self.improvement_history:
            return {
                'total_interactions': 0,
                'average_improvement': 0.0,
                'success_rate': 0.0,
                'improvement_trend': 'no_data',
                'best_improvement': 0.0,
                'worst_improvement': 0.0
            }
        
        improvements = [data['delta_emotion'] for data in self.improvement_history]
        
        if NUMPY_AVAILABLE:
            avg_improvement = np.mean(improvements)
            std_dev = np.std(improvements)
            median_improvement = np.median(improvements)
        else:
            avg_improvement = sum(improvements) / len(improvements)
            # Calculate standard deviation manually
            mean = avg_improvement
            variance = sum((x - mean) ** 2 for x in improvements) / len(improvements)
            std_dev = variance ** 0.5
            # Calculate median manually
            sorted_improvements = sorted(improvements)
            n = len(sorted_improvements)
            median_improvement = (sorted_improvements[n//2] if n % 2 == 1 
                                 else (sorted_improvements[n//2-1] + sorted_improvements[n//2]) / 2)
        
        return {
            'total_interactions': len(self.improvement_history),
            'average_improvement': avg_improvement,
            'success_rate': self.get_success_rate(),
            'improvement_trend': self.get_improvement_trend(),
            'best_improvement': max(improvements),
            'worst_improvement': min(improvements),
            'std_deviation': std_dev,
            'median_improvement': median_improvement
        }
    
    def reset_metrics(self) -> None:
        """Reset all improvement metrics"""
        self.improvement_history.clear()
        self.conversation_improvements.clear()
    
    def export_improvement_data(self) -> List[Dict]:
        """Export improvement history for analysis"""
        return self.improvement_history.copy()