"""
LLM Response Generator using Groq API
Generates responses based on strategy WITHOUT direct emotion input
"""

import requests
import json
from typing import Dict, Optional
from config import Config

class LLMGenerator:
    def __init__(self, api_key: str = None):
        """
        Initialize Groq LLM generator
        
        Args:
            api_key: Groq API key (optional, will use config if not provided)
        """
        # Use provided API key or get from config
        if api_key is None:
            self.api_key = Config.get_api_key()
        else:
            if not api_key or api_key in ["your-groq-api-key-here", "dummy-key"]:
                raise ValueError("❌ Valid Groq API key required. Please update the API key in config.py")
            self.api_key = api_key
        
        self.base_url = "https://api.groq.com/openai/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        # Base personality for the chatbot
        self.base_personality = (
            "You are a supportive best friend having a natural conversation. "
            "Keep responses concise (2-3 sentences), warm, and human-like. "
            "Avoid being overly therapeutic or clinical. "
            "Be genuine, relatable, and conversational."
        )
        
        # Test connection on initialization (but don't fail if it doesn't work)
        print("🔗 Testing Groq API connection...")
        if self.test_connection():
            print("✅ Groq API connection successful")
        else:
            print("⚠️ Initial API test failed, but will try to use API during conversation")
            print("   This might be due to network issues or API rate limits")
    
    def generate_response(
        self,
        user_message: str,
        strategy_prompt: str,
        conversation_history: list = None,
        target_language: str = "English"
    ) -> str:
        """
        Generate response using Groq API with strategy-based prompting
        
        Args:
            user_message: User's input message
            strategy_prompt: Strategy-specific prompt (from StrategySelector)
            conversation_history: Recent conversation context
            target_language: Language the assistant should respond in
            
        Returns:
            Generated response string
        """
        try:
            # Build conversation context
            messages = [
                {
                    "role": "system",
                    "content": (
                        f"{self.base_personality}\n\n{strategy_prompt}\n\n"
                        f"Respond only in {target_language}. Match the user's tone naturally. "
                        "If the user mixes languages, use the main requested response language."
                    )
                }
            ]
            
            # Add conversation history if available
            if conversation_history:
                for turn in conversation_history[-3:]:  # Last 3 turns for context
                    messages.append({"role": "user", "content": turn.get("user_message", "")})
                    messages.append({"role": "assistant", "content": turn.get("bot_response", "")})
            
            # Add current user message
            messages.append({"role": "user", "content": user_message})
            
            # Prepare API request
            payload = {
                "model": "llama-3.1-8b-instant",  # Groq's Llama 3.1 model
                "messages": messages,
                "max_tokens": Config.MAX_RESPONSE_TOKENS,
                "temperature": Config.TEMPERATURE,
                "top_p": Config.TOP_P
            }
            
            # Make API call
            response = requests.post(
                self.base_url,
                headers=self.headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"].strip()
            else:
                print(f"Groq API error: {response.status_code} - {response.text}")
                return self._fallback_response(user_message, strategy_prompt)
                
        except Exception as e:
            print(f"Error calling Groq API: {e}")
            return self._fallback_response(user_message, strategy_prompt)
    
    def _fallback_response(self, user_message: str, strategy_prompt: str) -> str:
        """
        Fallback response when API fails - Only for testing/demo purposes
        In production, this should raise an error to ensure only Grok responses are used
        
        Args:
            user_message: User's message
            strategy_prompt: Strategy prompt for context
            
        Returns:
            Error message indicating API failure
        """
        return "⚠️ Groq API unavailable. Please check your API key and internet connection. This system requires Groq API for authentic responses."
    
    def test_connection(self) -> bool:
        """Test if Groq API connection is working"""
        try:
            test_payload = {
                "model": "llama-3.1-8b-instant",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 10
            }
            
            response = requests.post(
                self.base_url,
                headers=self.headers,
                json=test_payload,
                timeout=10
            )
            
            print(f"API Response Status: {response.status_code}")
            if response.status_code != 200:
                print(f"API Response: {response.text}")
            
            return response.status_code == 200
            
        except Exception as e:
            print(f"Connection test failed: {e}")
            return False
