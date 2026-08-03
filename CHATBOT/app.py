"""
Streamlit Frontend for Emotion-Improvement Driven Chatbot
Research-grade interface with emotion tracking and strategy visualization
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from chatbot import EmotionAwareChatbot
from config import Config
import json

# Page configuration
st.set_page_config(
    page_title="Emotion-Improvement Driven Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #667eea;
    }
    
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    
    .user-message {
        background-color: #e3f2fd;
        margin-left: 20%;
    }
    
    .bot-message {
        background-color: #f5f5f5;
        margin-right: 20%;
    }
    
    .strategy-badge {
        display: inline-block;
        padding: 0.25rem 0.5rem;
        border-radius: 15px;
        font-size: 0.8rem;
        font-weight: bold;
        margin: 0.25rem;
    }
    
    .empathize { background-color: #ffcdd2; color: #c62828; }
    .encourage { background-color: #c8e6c9; color: #2e7d32; }
    .calm { background-color: #bbdefb; color: #1565c0; }
    .reframe { background-color: #f8bbd9; color: #ad1457; }
    .celebrate { background-color: #fff9c4; color: #f57f17; }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chatbot' not in st.session_state:
    try:
        st.session_state.chatbot = EmotionAwareChatbot()  # Will use config automatically
    except Exception as e:
        st.error(f"❌ Failed to initialize chatbot: {e}")
        st.error("Please check your Grok API key in config.py")
        st.stop()

if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'show_system_info' not in st.session_state:
    st.session_state.show_system_info = False

if 'chat_language' not in st.session_state:
    st.session_state.chat_language = 'auto'

# Header
st.markdown("""
<div class="main-header">
    <h1>🤖 Emotion-Improvement Driven Best-Friend Chatbot</h1>
    <p>Research-grade system that improves emotional well-being through strategic responses</p>
</div>
""", unsafe_allow_html=True)

# Sidebar with system information
with st.sidebar:
    st.header("📊 System Dashboard")
    
    # Toggle system info display
    st.session_state.show_system_info = st.checkbox("Show System Information", value=st.session_state.show_system_info)

    language_options = {
        'Auto-detect': 'auto',
        'English': 'en',
        'Hindi': 'hi',
        'Tamil': 'ta',
        'Telugu': 'te',
        'Kannada': 'kn',
        'Malayalam': 'ml',
        'Spanish': 'es',
        'French': 'fr',
        'German': 'de',
        'Arabic': 'ar'
    }
    current_language_label = next(
        (label for label, code in language_options.items()
         if code == st.session_state.chat_language),
        'Auto-detect'
    )
    selected_language_label = st.selectbox(
        "Response language",
        options=list(language_options.keys()),
        index=list(language_options.keys()).index(current_language_label),
        help="Use Auto-detect to reply in the user's language, or choose a fixed language."
    )
    st.session_state.chat_language = language_options[selected_language_label]
    
    # Reset conversation button
    if st.button("🔄 Reset Conversation"):
        st.session_state.chatbot.reset_conversation()
        st.session_state.messages = []
        st.success("Conversation reset!")
        st.rerun()
    
    # Export data button
    if st.button("📥 Export Conversation Data"):
        data = st.session_state.chatbot.export_conversation_data()
        st.download_button(
            label="Download JSON",
            data=json.dumps(data, indent=2),
            file_name="conversation_data.json",
            mime="application/json"
        )
    
    # System metrics
    if st.session_state.messages:
        summary = st.session_state.chatbot.get_conversation_summary()
        
        st.subheader("📈 Performance Metrics")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Interactions", summary['total_turns'])
            st.metric("Success Rate", f"{summary['improvement_metrics']['success_rate']:.1f}%")
        
        with col2:
            st.metric("Avg Improvement", f"{summary['improvement_metrics']['average_improvement']:.3f}")
            st.metric("Best Strategy", st.session_state.chatbot.strategy_selector.get_best_performing_strategy())
        
        # Emotion distribution chart
        if summary['emotion_distribution']:
            st.subheader("🎭 Emotion Distribution")
            emotion_df = pd.DataFrame(
                list(summary['emotion_distribution'].items()),
                columns=['Emotion', 'Count']
            )
            fig = px.pie(emotion_df, values='Count', names='Emotion', 
                        title="Detected Emotions")
            st.plotly_chart(fig, use_container_width=True)
        
        # Strategy effectiveness chart
        if summary['strategy_effectiveness']:
            st.subheader("🎯 Strategy Effectiveness")
            strategy_data = []
            for strategy, data in summary['strategy_effectiveness'].items():
                if data['usage_count'] > 0:
                    strategy_data.append({
                        'Strategy': strategy.title(),
                        'Avg Improvement': data['average_improvement'],
                        'Usage Count': data['usage_count']
                    })
            
            if strategy_data:
                strategy_df = pd.DataFrame(strategy_data)
                fig = px.bar(strategy_df, x='Strategy', y='Avg Improvement',
                           title="Strategy Performance")
                st.plotly_chart(fig, use_container_width=True)

# Main chat interface
col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("💬 Chat Interface")
    
    # Display chat messages
    chat_container = st.container()
    
    with chat_container:
        for i, message in enumerate(st.session_state.messages):
            if message['role'] == 'user':
                st.markdown(f"""
                <div class="chat-message user-message">
                    <strong>You:</strong> {message['content']}
                </div>
                """, unsafe_allow_html=True)
            else:
                strategy_class = message.get('strategy', 'encourage').lower()
                st.markdown(f"""
                <div class="chat-message bot-message">
                    <strong>Bot:</strong> {message['content']}
                    <br><span class="strategy-badge {strategy_class}">Strategy: {message.get('strategy', 'Unknown').title()}</span>
                </div>
                """, unsafe_allow_html=True)
                
                if st.session_state.show_system_info and 'system_info' in message:
                    with st.expander("🔍 System Information"):
                        info = message['system_info']
                        col_a, col_b, col_c = st.columns(3)
                        with col_a:
                            st.write(f"**Detected Emotion:** {info['detected_emotion']}")
                            st.write(f"**Confidence:** {info['confidence']:.3f}")
                            st.write(f"**Detected Language:** {info.get('source_language_name', 'English')}")
                        with col_b:
                            st.write(f"**Strategy Used:** {info['strategy_used']}")
                            st.write(f"**Response Language:** {info.get('response_language_name', 'English')}")
                            if info['improvement_score'] is not None:
                                st.write(f"**Improvement:** {info['improvement_score']:.3f}")
                        with col_c:
                            st.write(f"**Emotion State:** {info['emotion_state']['dominant_emotion']}")
                            st.write(f"**Trend:** {info['emotion_state']['recent_trend']}")

with col2:
    st.subheader("🎯 Current Session")
    
    if st.session_state.messages:
        # Get latest system info
        latest_bot_message = None
        for msg in reversed(st.session_state.messages):
            if msg['role'] == 'bot' and 'system_info' in msg:
                latest_bot_message = msg
                break
        
        if latest_bot_message:
            info = latest_bot_message['system_info']
            
            # Current emotion
            st.markdown(f"""
            <div class="metric-card">
                <h4>Current Emotion</h4>
                <p style="font-size: 1.5em;">😊 {info['detected_emotion'].title()}</p>
                <p>Confidence: {info['confidence']:.1%}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Current strategy
            st.markdown(f"""
            <div class="metric-card">
                <h4>Active Strategy</h4>
                <p style="font-size: 1.2em;">{info['strategy_used'].title()}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Improvement score
            if info['improvement_score'] is not None:
                improvement_color = "green" if info['improvement_score'] > 0 else "red"
                st.markdown(f"""
                <div class="metric-card">
                    <h4>Last Improvement</h4>
                    <p style="font-size: 1.5em; color: {improvement_color};">
                        {info['improvement_score']:+.3f}
                    </p>
                </div>
                """, unsafe_allow_html=True)
    
    else:
        st.info("Start a conversation to see real-time emotion analysis!")

# Chat input - MOVED OUTSIDE OF COLUMNS
user_input = st.chat_input("Share your thoughts and feelings...")

if user_input:
    # Add user message
    st.session_state.messages.append({
        'role': 'user',
        'content': user_input
    })
    
    # Process message through chatbot
    with st.spinner("Processing your message..."):
        result = st.session_state.chatbot.process_message(
            user_input,
            language_override=st.session_state.chat_language
        )
    
    # Add bot response
    st.session_state.messages.append({
        'role': 'bot',
        'content': result['response'],
        'strategy': result['strategy_used'],
        'system_info': {
            'detected_emotion': result['detected_emotion'],
            'confidence': result['confidence'],
            'source_lang': result['source_lang'],
            'source_language_name': result['source_language_name'],
            'response_lang': result['response_lang'],
            'response_language_name': result['response_language_name'],
            'strategy_used': result['strategy_used'],
            'improvement_score': result['improvement_score'],
            'emotion_state': result['emotion_state']
        }
    })
    
    st.rerun()

# Footer with research information
st.markdown("---")
st.markdown("""
### 🔬 Research System Architecture

This chatbot implements a novel emotion-improvement driven approach:

1. **Emotion Detection**: DistilBERT analyzes user emotions
2. **State Tracking**: Monitors emotional patterns across conversation
3. **Strategy Selection**: Chooses response approach based on emotional state
4. **LLM Generation**: Groq generates responses using strategy prompts (NO direct emotion input)
5. **Improvement Measurement**: Calculates ΔEmotion after each response

**Key Innovation**: Emotions guide strategy selection but are never directly passed to the LLM, ensuring genuine conversational responses.
""")
