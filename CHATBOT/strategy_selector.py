"""
Response Strategy Selector
Core innovation: Select response strategy based on emotion state WITHOUT passing emotion to LLM
"""

from typing import Dict, List
from enum import Enum

class ResponseStrategy(Enum):
    EMPATHIZE = "empathize"
    ENCOURAGE = "encourage"
    CALM = "calm"
    REFRAME = "reframe"
    CELEBRATE = "celebrate"

class StrategySelector:
    def __init__(self):
        """Initialize strategy selector with rules"""
        self.strategy_rules = self._define_strategy_rules()
        self.strategy_effectiveness = {
            strategy.value: {'total_improvement': 0.0, 'count': 0, 'avg_improvement': 0.0}
            for strategy in ResponseStrategy
        }
    
    def _define_strategy_rules(self) -> Dict:
        """Define rules for strategy selection based on emotion state"""
        return {
            # Single emotion rules
            'happy': ResponseStrategy.CELEBRATE,
            'sad': ResponseStrategy.EMPATHIZE,
            'angry': ResponseStrategy.CALM,
            'neutral': ResponseStrategy.ENCOURAGE,
            
            # Persistent emotion rules (override single emotion)
            'persistent_sad': ResponseStrategy.REFRAME,
            'persistent_angry': ResponseStrategy.CALM,
            'persistent_neutral': ResponseStrategy.ENCOURAGE,
            
            # Emotional pattern rules (highest priority)
            'stagnant': ResponseStrategy.REFRAME,
            'escalating': ResponseStrategy.CALM,
            'improving': ResponseStrategy.CELEBRATE,
            'declining': ResponseStrategy.EMPATHIZE
        }
    
    def select_strategy(self, emotion_state: Dict) -> ResponseStrategy:
        """
        Select response strategy based on emotion state
        
        Args:
            emotion_state: Dict from EmotionStateTracker.get_emotion_state_summary()
            
        Returns:
            ResponseStrategy enum
        """
        # Priority 1: Handle emotional patterns (highest priority)
        if emotion_state.get('is_stagnant', False):
            return self.strategy_rules['stagnant']
        
        if emotion_state.get('is_escalating', False):
            return self.strategy_rules['escalating']
        
        # Priority 2: Handle trends
        trend = emotion_state.get('recent_trend', 'stable')
        if trend == 'improving':
            return self.strategy_rules['improving']
        elif trend == 'declining':
            return self.strategy_rules['declining']
        
        # Priority 3: Handle persistent emotions
        persistent_emotion = emotion_state.get('persistent_emotion')
        if persistent_emotion:
            rule_key = f'persistent_{persistent_emotion}'
            if rule_key in self.strategy_rules:
                return self.strategy_rules[rule_key]
        
        # Priority 4: Handle current dominant emotion
        dominant_emotion = emotion_state.get('dominant_emotion', 'neutral')
        return self.strategy_rules.get(dominant_emotion, ResponseStrategy.ENCOURAGE)
    
    def get_strategy_prompt(self, strategy: ResponseStrategy) -> str:
        """
        Convert strategy to LLM prompt WITHOUT mentioning emotions
        
        Args:
            strategy: Selected ResponseStrategy
            
        Returns:
            Prompt string for LLM
        """
        strategy_prompts = {
            ResponseStrategy.EMPATHIZE: (
                "Respond as a caring best friend who listens deeply and validates feelings. "
                "Show understanding and let them know they're not alone. Be warm and supportive."
            ),
            ResponseStrategy.ENCOURAGE: (
                "Respond as an optimistic best friend who gently motivates and inspires. "
                "Focus on possibilities and strengths. Be uplifting but not overly cheerful."
            ),
            ResponseStrategy.CALM: (
                "Respond as a calm, grounding best friend who helps bring peace and perspective. "
                "Use soothing language and help them feel more centered and relaxed."
            ),
            ResponseStrategy.REFRAME: (
                "Respond as a wise best friend who helps see situations from new angles. "
                "Gently offer different perspectives while being supportive and understanding."
            ),
            ResponseStrategy.CELEBRATE: (
                "Respond as an enthusiastic best friend who shares in their positive moments. "
                "Be genuinely happy for them and amplify their good feelings."
            )
        }
        
        return strategy_prompts[strategy]
    
    def update_strategy_effectiveness(self, strategy: ResponseStrategy, improvement: float) -> None:
        """
        Update strategy effectiveness based on emotion improvement
        
        Args:
            strategy: Strategy that was used
            improvement: Emotion improvement score (ΔEmotion)
        """
        strategy_key = strategy.value
        self.strategy_effectiveness[strategy_key]['total_improvement'] += improvement
        self.strategy_effectiveness[strategy_key]['count'] += 1
        
        # Update average
        if self.strategy_effectiveness[strategy_key]['count'] > 0:
            self.strategy_effectiveness[strategy_key]['avg_improvement'] = (
                self.strategy_effectiveness[strategy_key]['total_improvement'] / 
                self.strategy_effectiveness[strategy_key]['count']
            )
    
    def get_strategy_effectiveness_report(self) -> Dict:
        """Get effectiveness report for all strategies"""
        return {
            strategy: {
                'average_improvement': data['avg_improvement'],
                'usage_count': data['count'],
                'total_improvement': data['total_improvement']
            }
            for strategy, data in self.strategy_effectiveness.items()
        }
    
    def get_best_performing_strategy(self) -> str:
        """Get the strategy with highest average improvement"""
        if not any(data['count'] > 0 for data in self.strategy_effectiveness.values()):
            return "No data available"
        
        best_strategy = max(
            self.strategy_effectiveness.items(),
            key=lambda x: x[1]['avg_improvement'] if x[1]['count'] > 0 else -999
        )
        
        return best_strategy[0]