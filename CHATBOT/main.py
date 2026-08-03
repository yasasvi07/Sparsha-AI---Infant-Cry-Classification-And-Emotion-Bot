"""
Command Line Interface for Emotion-Improvement Driven Chatbot
Alternative to Streamlit for testing and development
"""

from chatbot import EmotionAwareChatbot
from config import Config
import json
import os

def print_welcome():
    """Print welcome message and system information"""
    print("\n" + "="*60)
    print("🤖 EMOTION-IMPROVEMENT DRIVEN BEST-FRIEND CHATBOT")
    print("="*60)
    print("Research-grade system for emotional well-being improvement")
    print("🔗 Powered by Groq API for authentic conversational responses")
    print("\nCommands:")
    print("  'quit' or 'exit' - End conversation")
    print("  'summary' - Show conversation summary")
    print("  'reset' - Reset conversation")
    print("  'export' - Export conversation data")
    print("  'config' - Show system configuration")
    print("  'help' - Show this help")
    print("="*60 + "\n")

def print_system_info(result):
    """Print system information for debugging"""
    print(f"\n[SYSTEM INFO]")
    print(f"Detected Emotion: {result['detected_emotion']} (confidence: {result['confidence']:.3f})")
    print(f"Strategy Used: {result['strategy_used']}")
    if result['improvement_score'] is not None:
        print(f"Improvement Score: {result['improvement_score']:+.3f}")
    print(f"Emotion State: {result['emotion_state']['dominant_emotion']} ({result['emotion_state']['recent_trend']})")
    print("-" * 40)

def print_summary(chatbot):
    """Print conversation summary"""
    summary = chatbot.get_conversation_summary()
    
    print("\n" + "="*50)
    print("📊 CONVERSATION SUMMARY")
    print("="*50)
    
    print(f"Total Interactions: {summary['total_turns']}")
    print(f"Average Improvement: {summary['improvement_metrics']['average_improvement']:.3f}")
    print(f"Success Rate: {summary['improvement_metrics']['success_rate']:.1f}%")
    print(f"Best Strategy: {chatbot.strategy_selector.get_best_performing_strategy()}")
    
    print("\n📈 Emotion Distribution:")
    for emotion, count in summary['emotion_distribution'].items():
        print(f"  {emotion}: {count}")
    
    print("\n🎯 Strategy Usage:")
    for strategy, count in summary['strategy_usage'].items():
        print(f"  {strategy}: {count}")
    
    print("\n🔬 Strategy Effectiveness:")
    for strategy, data in summary['strategy_effectiveness'].items():
        if data['usage_count'] > 0:
            print(f"  {strategy}: {data['average_improvement']:+.3f} (used {data['usage_count']} times)")
    
    print("="*50 + "\n")

def export_data(chatbot):
    """Export conversation data to JSON file"""
    data = chatbot.export_conversation_data()
    
    # Create exports directory if it doesn't exist
    os.makedirs('exports', exist_ok=True)
    
    # Generate filename with timestamp
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"exports/conversation_data_{timestamp}.json"
    
    # Save data
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Conversation data exported to: {filename}")

def main():
    """Main CLI application"""
    print_welcome()
    
    # Initialize chatbot using config
    try:
        chatbot = EmotionAwareChatbot()  # Will use config automatically
    except Exception as e:
        print(f"❌ Error initializing chatbot: {e}")
        print("\n💡 Make sure to:")
        print("1. Update your Groq API key in config.py")
        print("2. Check your internet connection")
        print("3. Verify your API key is valid")
        return
    
    show_system_info = False
    
    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()
            
            # Handle commands
            if user_input.lower() in ['quit', 'exit']:
                print("\n👋 Thank you for using the Emotion-Improvement Chatbot!")
                print("Take care and remember - you're doing great! 🌟")
                break
            
            elif user_input.lower() == 'summary':
                print_summary(chatbot)
                continue
            
            elif user_input.lower() == 'reset':
                chatbot.reset_conversation()
                print("✓ Conversation reset successfully!\n")
                continue
            
            elif user_input.lower() == 'export':
                export_data(chatbot)
                continue
            
            elif user_input.lower() == 'help':
                print_welcome()
                continue
            
            elif user_input.lower() == 'config':
                Config.print_config()
                continue
            
            elif user_input.lower() == 'debug':
                show_system_info = not show_system_info
                print(f"✓ System info display {'enabled' if show_system_info else 'disabled'}")
                continue
            
            elif not user_input:
                continue
            
            # Process message through chatbot
            print("\n🤔 Processing your message...")
            result = chatbot.process_message(user_input)
            
            # Display bot response
            print(f"\nBot: {result['response']}")
            
            # Show system info if enabled
            if show_system_info:
                print_system_info(result)
            
            print()  # Add spacing
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye! Take care!")
            break
        
        except Exception as e:
            print(f"\n❌ An error occurred: {e}")
            print("Please try again or type 'quit' to exit.\n")

if __name__ == "__main__":
    main()