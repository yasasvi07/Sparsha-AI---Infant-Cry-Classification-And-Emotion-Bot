
"""
Configuration file for Emotion-Improvement Driven Chatbot
Centralized API key and settings management
"""

import os
from typing import Optional

class Config:
    """Configuration class for the chatbot system"""
    
    # Groq API Configuration
    GROQ_API_KEY: str = "" # insert your groq api here
    
    # You can also use environment variable (recommended for production)
    # GROQ_API_KEY = os.getenv("GROQ_API_KEY", "your-api-key-here")
    
    # System Settings
    EMOTION_HISTORY_SIZE: int = 3
    MAX_RESPONSE_TOKENS: int = 150
    TEMPERATURE: float = 0.7
    TOP_P: float = 0.9
    
    # Emotion Detection Settings
    EMOTION_CONFIDENCE_THRESHOLD: float = 0.5
    
    # Improvement Metric Settings
    IMPROVEMENT_THRESHOLD: float = 0.1  # Minimum improvement to consider successful
    
    @classmethod
    def validate_api_key(cls) -> bool:
        """Validate that API key is properly configured"""
        if not cls.GROQ_API_KEY or cls.GROQ_API_KEY in [
            "your-groq-api-key-here", 
            "your-api-key-here",
            "dummy-key",
            ""
        ]:
            return False
        return True
    
    @classmethod
    def get_api_key(cls) -> str:
        """Get API key with validation"""
        if not cls.validate_api_key():
            raise ValueError(
                "❌ Invalid Groq API key. Please update GROQ_API_KEY in config.py\n"
                "Get your API key from: https://console.groq.com/"
            )
        return cls.GROQ_API_KEY
    
    @classmethod
    def print_config(cls):
        """Print current configuration (without exposing API key)"""
        print("🔧 Current Configuration:")
        print(f"  API Key: {'✅ Configured' if cls.validate_api_key() else '❌ Not configured'}")
        print(f"  Emotion History Size: {cls.EMOTION_HISTORY_SIZE}")
        print(f"  Max Response Tokens: {cls.MAX_RESPONSE_TOKENS}")
        print(f"  Temperature: {cls.TEMPERATURE}")
        print(f"  Improvement Threshold: {cls.IMPROVEMENT_THRESHOLD}")
        print()

# For backward compatibility, export the API key
GROQ_API_KEY = Config.GROQ_API_KEY