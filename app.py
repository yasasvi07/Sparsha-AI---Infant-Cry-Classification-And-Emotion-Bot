"""
Modern Professional Frontend for Baby Care Assistant
Clean, intuitive UI with contemporary design patterns
"""

import streamlit as st
import os
import sys
import numpy as np
import tempfile
import json
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import time

# Add both directories to path for imports
sys.path.append('BABY')
sys.path.append('CHATBOT')

# Import components
try:
    from BABY.baby_cry_classifier import BabyCryClassifier
except ImportError:
    BabyCryClassifier = None

try:
    from CHATBOT.chatbot import EmotionAwareChatbot
    from CHATBOT.config import Config
except ImportError:
    EmotionAwareChatbot = None

# Page configuration
st.set_page_config(
    page_title="Sparsha AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Modern CSS styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global Styles */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Header Styles */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2.5rem;
        border-radius: 20px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
    }
    
    .main-header h1 {
        font-size: 2.8rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .main-header p {
        font-size: 1.2rem;
        opacity: 0.9;
        margin: 0;
        font-weight: 300;
    }
    
    /* Card Styles */
    .feature-card {
        background: white;
        border-radius: 20px;
        padding: 2rem;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    
    .feature-card:hover {
        transform: translateY(-8px);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.15);
    }
    
    .feature-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, #667eea, #764ba2);
        border-radius: 20px 20px 0 0;
    }
    
    .cry-card::before {
        background: linear-gradient(90deg, #4facfe, #00f2fe);
    }
    
    .chat-card::before {
        background: linear-gradient(90deg, #43e97b, #38f9d7);
    }
    
    .feature-card h3 {
        color: #2d3748;
        font-size: 1.6rem;
        font-weight: 600;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    
    .feature-card p {
        color: #4a5568;
        margin-bottom: 1.5rem;
        line-height: 1.6;
        font-size: 1rem;
    }
    
    .feature-card ul {
        color: #4a5568;
        padding-left: 1.5rem;
        margin-bottom: 1.5rem;
    }
    
    .feature-card li {
        margin-bottom: 0.5rem;
        line-height: 1.5;
    }
    
    /* Sidebar Styles */
    .sidebar-header {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .sidebar-header h2 {
        margin: 0;
        font-size: 1.4rem;
        font-weight: 600;
    }
    
    .sidebar-header p {
        margin: 0.5rem 0 0 0;
        font-size: 0.85rem;
        opacity: 0.9;
    }
    
    /* Navigation Styles */
    .nav-container {
        background: white;
        border-radius: 15px;
        padding: 1rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
    }
    
    /* Stats Card Styles */
    .stats-card {
        background: white;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 0.75rem 0;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
        border-left: 4px solid #667eea;
        transition: all 0.3s ease;
    }
    
    .stats-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);
    }
    
    .stats-card h4 {
        color: #4a5568;
        font-size: 0.85rem;
        font-weight: 500;
        margin-bottom: 0.5rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .stats-card .value {
        color: #2d3748;
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    
    .stats-card .label {
        color: #718096;
        font-size: 0.8rem;
    }
    
    /* Chat Styles */
    .chat-container {
        background: white;
        border-radius: 20px;
        padding: 1.5rem;
        margin: 1rem 0;
        max-height: 500px;
        overflow-y: auto;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        border: 1px solid #e2e8f0;
    }
    
    .chat-message {
        padding: 1rem 1.5rem;
        border-radius: 15px;
        margin: 0.75rem 0;
        max-width: 80%;
        animation: slideIn 0.3s ease;
    }
    
    @keyframes slideIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .user-message {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        margin-left: auto;
        border-bottom-right-radius: 5px;
    }
    
    .bot-message {
        background: #f7fafc;
        color: #2d3748;
        border-bottom-left-radius: 5px;
        border: 1px solid #e2e8f0;
    }
    
    .strategy-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 500;
        margin-top: 0.5rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .empathize { background: #fed7d7; color: #c53030; }
    .encourage { background: #c6f6d5; color: #2f855a; }
    .calm { background: #bee3f8; color: #2b6cb0; }
    .reframe { background: #e9d8fd; color: #6b46c1; }
    .celebrate { background: #fefcbf; color: #d69e2e; }
    
    /* Upload Area Styles */
    .upload-area {
        background: #f7fafc;
        border: 2px dashed #cbd5e0;
        border-radius: 15px;
        padding: 2rem;
        text-align: center;
        transition: all 0.3s ease;
        margin: 1rem 0;
    }
    
    .upload-area:hover {
        border-color: #667eea;
        background: #edf2f7;
    }
    
    /* Result Card Styles */
    .result-card {
        background: white;
        border-radius: 20px;
        padding: 2rem;
        margin: 1rem 0;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        border: 1px solid #e2e8f0;
    }
    
    .result-card h3 {
        color: #2d3748;
        font-size: 1.8rem;
        margin-bottom: 1rem;
        font-weight: 600;
    }
    
    .confidence-bar {
        background: #edf2f7;
        border-radius: 10px;
        height: 12px;
        margin: 1rem 0;
        overflow: hidden;
    }
    
    .confidence-fill {
        height: 100%;
        background: linear-gradient(90deg, #667eea, #764ba2);
        border-radius: 10px;
        transition: width 0.8s ease;
    }
    
    /* Activity Feed Styles */
    .activity-feed {
        background: white;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
    }
    
    .activity-item {
        display: flex;
        align-items: center;
        gap: 1rem;
        padding: 0.75rem 0;
        border-bottom: 1px solid #e2e8f0;
        color: #4a5568;
    }
    
    .activity-item:last-child {
        border-bottom: none;
    }
    
    .activity-icon {
        width: 40px;
        height: 40px;
        border-radius: 50%;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.2rem;
    }
    
    .activity-content {
        flex: 1;
    }
    
    .activity-time {
        font-size: 0.8rem;
        color: #a0aec0;
    }
    
    /* Button Styles */
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-weight: 500;
        transition: all 0.3s ease;
        font-size: 0.95rem;
        letter-spacing: 0.3px;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);
    }
    
    .primary-button {
        background: linear-gradient(135deg, #4facfe, #00f2fe) !important;
    }
    
    .secondary-button {
        background: linear-gradient(135deg, #43e97b, #38f9d7) !important;
    }
    
    /* Progress Bar Styles */
    .stProgress > div > div {
        background: linear-gradient(90deg, #667eea, #764ba2);
        border-radius: 10px;
    }
    
    /* Selectbox Styles */
    .stSelectbox > div > div {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        color: #2d3748;
    }
    
    /* Metric Styles */
    .metric-container {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
        margin: 0.5rem 0;
        text-align: center;
        border-left: 4px solid #667eea;
    }
    
    /* Hide Streamlit Elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {display: none;}
    
    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea, #764ba2);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #5a67d8, #6b46c1);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'current_page' not in st.session_state:
    st.session_state.current_page = 'dashboard'

if ('chatbot' not in st.session_state or st.session_state.chatbot is None) and EmotionAwareChatbot:
    try:
        st.session_state.chatbot = EmotionAwareChatbot()
        st.session_state.pop('chatbot_error', None)
    except Exception as e:
        st.session_state.chatbot = None
        st.session_state.chatbot_error = str(e)

if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'show_system_info' not in st.session_state:
    st.session_state.show_system_info = False

if 'chat_language' not in st.session_state:
    st.session_state.chat_language = 'auto'

if 'recent_activities' not in st.session_state:
    st.session_state.recent_activities = []

# Sidebar navigation
with st.sidebar:
    st.markdown("""
    <div class="sidebar-header">
        <h2>🤖 Sparsha AI</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Navigation menu
    st.markdown('<div class="nav-container">', unsafe_allow_html=True)
    st.markdown("**🧭 Navigation**")
    
    nav_items = [
        ("dashboard", "🏠", "Dashboard"),
        ("baby_cry", "👶", "Cry Analyzer"),
        ("emotion_chat", "💬", "Emotion Chat"),
        ("analytics", "📊", "Analytics")
    ]
    
    for page_id, icon, label in nav_items:
        if st.button(f"{icon} {label}", key=f"nav_{page_id}", use_container_width=True):
            st.session_state.current_page = page_id
            st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Current page indicator
    page_names = {
        'dashboard': '🏠 Dashboard',
        'baby_cry': '👶 Cry Analyzer',
        'emotion_chat': '💬 Emotion Chat',
        'analytics': '📊 Analytics'
    }
    
    st.markdown("---")
    st.markdown(f"**Current:** {page_names.get(st.session_state.current_page, 'Unknown')}")

# Main content area
if st.session_state.current_page == 'dashboard':
    # Dashboard page
    st.markdown("""
    <div class="main-header">
        <h1>🤖 Sparsha AI</h1>
        <p>Your intelligent companion for understanding baby needs and providing emotional support</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature overview
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-card cry-card">
            <h3>👶 Baby Cry Analyzer</h3>
            <p>Advanced AI-powered audio analysis to understand your baby's needs</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🎵 Start Cry Analysis", key="start_cry_dash", use_container_width=True):
            st.session_state.current_page = 'baby_cry'
            st.rerun()
    
    with col2:
        st.markdown("""
        <div class="feature-card chat-card">
            <h3>💬 Emotion Support Chat</h3>
            <p>Research-grade emotion-aware chatbot for parenting support</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("💬 Start Conversation", key="start_chat_dash", use_container_width=True):
            st.session_state.current_page = 'emotion_chat'
            st.rerun()

elif st.session_state.current_page == 'baby_cry':
    # Baby Cry Analyzer page
    st.markdown("""
    <div class="main-header">
        <h1>👶 Baby Cry Analyzer</h1>
        <p>Advanced AI-powered baby cry classification and analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    @st.cache_resource
    def load_ensemble_classifiers():
        """Load KNN and XGBoost models for ensemble prediction"""
        if not BabyCryClassifier:
            return None
            
        classifiers = {}
        model_files = {
            'XGBoost': ('BABY/baby_cry_xgboost_audio.pkl', 'BABY/scaler_audio.pkl'),
            'KNN': ('BABY/baby_cry_knn_audio.pkl', 'BABY/scaler_audio.pkl')
        }
        
        for model_name, (model_path, scaler_path) in model_files.items():
            try:
                classifier = BabyCryClassifier()
                classifier.load_model(model_path, scaler_path)
                classifiers[model_name] = classifier
            except FileNotFoundError:
                st.warning(f"⚠️ {model_name} model not found at {model_path}")
                continue
        
        return classifiers if classifiers else None
    
    def ensemble_predict(classifiers, audio_path):
        """Make predictions using all three models and return the most confident result"""
        if not classifiers:
            return None, None, None, None
        
        predictions = {}
        all_results = {}
        
        # Get predictions from all available models
        for model_name, classifier in classifiers.items():
            result = classifier.predict(audio_path)
            if result[0] is not None:
                cry_reason, confidence, probabilities = result
                predictions[model_name] = {
                    'reason': cry_reason,
                    'confidence': confidence,
                    'probabilities': probabilities
                }
                all_results[model_name] = result
        
        if not predictions:
            return None, None, None, None
        
        # Find the model with highest confidence
        best_model = max(predictions.keys(), key=lambda k: predictions[k]['confidence'])
        best_prediction = predictions[best_model]
        
        return (
            best_prediction['reason'],
            best_prediction['confidence'],
            best_prediction['probabilities'],
            {
                'best_model': best_model,
                'all_predictions': predictions,
                'model_count': len(predictions)
            }
        )
    
    def render_audio_recorder(key):
        """Render microphone recording when supported by the installed Streamlit."""
        audio_input = getattr(st, "audio_input", None) or getattr(st, "experimental_audio_input", None)
        if audio_input is None:
            st.info("Recording needs Streamlit 1.40 or newer. You can still upload a WAV file.")
            return None

        return audio_input(
            "Record baby cry audio",
            key=key,
            help="Allow microphone access, record a short cry sample, then analyze it."
        )

    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Upload section
        st.markdown("""
        <div class="feature-card">
            <h3>🎙️ Audio Input</h3>
            <p>Upload an existing recording or record a new baby cry sample</p>
        </div>
        """, unsafe_allow_html=True)
        
        audio_source = None
        audio_source_name = None
        upload_tab, record_tab = st.tabs(["Upload", "Record"])

        with upload_tab:
            uploaded_file = st.file_uploader(
                "Choose a WAV audio file",
                type=['wav'],
                help="Upload a baby cry audio file in WAV format"
            )
            if uploaded_file is not None:
                audio_source = uploaded_file
                audio_source_name = uploaded_file.name

        with record_tab:
            recorded_audio = render_audio_recorder("baby_cry_recording")
            if recorded_audio is not None:
                audio_source = recorded_audio
                audio_source_name = "recorded_baby_cry.wav"

        tmp_path = None
        if audio_source is not None:
            st.audio(audio_source, format='audio/wav')
            st.caption(f"Selected audio: {audio_source_name}")

            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                tmp_file.write(audio_source.getvalue())
                tmp_path = tmp_file.name
    
    with col2:
        # Analysis section
        st.markdown("""
        <div class="feature-card">
            <h3>🔍 Analysis Results</h3>
            <p>AI-powered cry classification results will appear here</p>
        </div>
        """, unsafe_allow_html=True)
        
        if tmp_path is not None:
            if st.button("🎯 Analyze Baby Cry", type="primary", use_container_width=True):
                with st.spinner("🤖 AI is analyzing the audio... Extracting features..."):
                    # Load all classifiers
                    classifiers = load_ensemble_classifiers()
                    
                    if classifiers is None or len(classifiers) == 0:
                        st.error("❌ No models found! Please train the models first.")
                        st.info("💡 Run the baby cry classifier training script to generate XGBoost and KNN models.")
                    else:
                        # Make ensemble prediction
                        cry_reason, confidence, probabilities, ensemble_info = ensemble_predict(classifiers, tmp_path)
                        
                        if cry_reason is None:
                            st.error("❌ Error processing audio file")
                            st.info("💡 Please ensure the file is a valid WAV audio file.")
                        else:
                            # Emoji mapping
                            emoji_map = {
                                'Belly Pain': '🤕',
                                'Burping': '🍼',
                                'Discomfort': '😣',
                                'Hungry': '🍽️',
                                'Tired': '😴'
                            }
                            
                            # Tips for each cry reason
                            tips_map = {
                                'Hungry': [
                                    "🍼 Try feeding your baby - they may need milk or formula",
                                    "⏰ Check if it's been 2-3 hours since last feeding",
                                    "👶 Look for hunger cues: rooting, sucking on hands",
                                    "💡 Newborns typically feed 8-12 times per day"
                                ],
                                'Tired': [
                                    "😴 Create a calm, quiet environment for sleep",
                                    "🌙 Dim the lights and reduce stimulation",
                                    "🎵 Try gentle rocking or white noise",
                                    "⏰ Watch for sleep cues: yawning, rubbing eyes",
                                    "💤 Newborns need 14-17 hours of sleep per day"
                                ],
                                'Discomfort': [
                                    "🌡️ Check if baby is too hot or too cold",
                                    "👕 Ensure diaper is clean and clothes aren't too tight",
                                    "🛏️ Adjust baby's position for comfort",
                                    "🤗 Try skin-to-skin contact for soothing",
                                    "💡 Check for any irritants like tags or rough fabric"
                                ],
                                'Belly Pain': [
                                    "🤱 Try gentle tummy massage in clockwise circles",
                                    "🚴 Do bicycle leg movements to help with gas",
                                    "🤗 Hold baby upright against your chest",
                                    "🌡️ Apply warm compress to tummy (not too hot)",
                                    "⚠️ If pain persists or worsens, consult pediatrician"
                                ],
                                'Burping': [
                                    "🍼 Gently pat or rub baby's back",
                                    "🪑 Try different burping positions: over shoulder, sitting up, or on lap",
                                    "⏰ Burp during and after feeding",
                                    "💨 Wait a few minutes and try again if no burp",
                                    "💡 Some babies need more burping than others"
                                ]
                            }
                            
                            # Display main result
                            st.markdown(f"""
                            <div class="result-card">
                                <h3>{emoji_map.get(cry_reason, '👶')} {cry_reason}</h3>
                                <div style='font-size: 1.2rem; color: #4a5568; margin-bottom: 0.5rem;'>
                                    Confidence: {confidence * 100:.1f}%
                                </div>
                                <div class="confidence-bar">
                                    <div class="confidence-fill" style="width: {confidence * 100}%;"></div>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Display helpful tips
                            st.markdown(f"### 💡 Helpful Tips for {cry_reason}")
                            tips = tips_map.get(cry_reason, ["Comfort your baby with gentle touch and soothing voice"])
                            
                            for tip in tips:
                                st.markdown(f"""
                                <div style="background: #f7fafc; padding: 0.75rem 1rem; border-radius: 10px; 
                                            margin: 0.5rem 0; border-left: 4px solid #667eea;">
                                    {tip}
                                </div>
                                """, unsafe_allow_html=True)
                            
                            # Show model comparison in expander
                            with st.expander("🤖 Model Comparison & Detailed Analysis"):
                                st.markdown("#### Model Predictions")
                                
                                cols = st.columns(len(ensemble_info['all_predictions']))
                                for i, (model_name, pred_data) in enumerate(ensemble_info['all_predictions'].items()):
                                    with cols[i]:
                                        is_best = model_name == ensemble_info['best_model']
                                        border_color = "#667eea" if is_best else "#e2e8f0"
                                        bg_color = "#f0f4ff" if is_best else "#f7fafc"
                                        
                                        st.markdown(f"""
                                        <div style="background: {bg_color}; border: 2px solid {border_color}; 
                                                    border-radius: 10px; padding: 1rem; text-align: center; margin: 0.5rem 0;">
                                            <h4 style="margin: 0; color: #2d3748;">{model_name}</h4>
                                            <div style="font-size: 1.5rem; margin: 0.5rem 0;">
                                                {emoji_map.get(pred_data['reason'], '👶')}
                                            </div>
                                            <div style="color: #4a5568; font-weight: 500;">
                                                {pred_data['reason']}
                                            </div>
                                            <div style="color: #718096; font-size: 0.9rem;">
                                                {pred_data['confidence'] * 100:.1f}% confidence
                                            </div>
                                            {'<div style="color: #667eea; font-size: 0.8rem; font-weight: bold; margin-top: 0.5rem;">🏆 HIGHEST</div>' if is_best else ''}
                                        </div>
                                        """, unsafe_allow_html=True)
                                
                                st.markdown("---")
                                st.markdown(f"#### Probability Distribution ({ensemble_info['best_model']})")
                                
                                # Detailed probability breakdown for best model
                                best_classifier = classifiers[ensemble_info['best_model']]
                                prob_data = {}
                                for label_id, label_name in best_classifier.label_mapping.items():
                                    prob_data[f"{emoji_map.get(label_name, '👶')} {label_name}"] = probabilities[label_id] * 100
                                
                                # Create probability chart
                                fig = px.bar(
                                    x=list(prob_data.keys()),
                                    y=list(prob_data.values()),
                                    title=f"All Cry Reasons - Confidence Levels",
                                    color=list(prob_data.values()),
                                    color_continuous_scale="viridis"
                                )
                                fig.update_layout(
                                    plot_bgcolor='rgba(0,0,0,0)',
                                    paper_bgcolor='rgba(0,0,0,0)',
                                    font_color='#2d3748',
                                    showlegend=False
                                )
                                st.plotly_chart(fig, use_container_width=True)
                                
                                # Show individual probabilities
                                for label_id, label_name in best_classifier.label_mapping.items():
                                    prob = probabilities[label_id]
                                    st.metric(
                                        label=f"{emoji_map.get(label_name, '👶')} {label_name}",
                                        value=f"{prob * 100:.2f}%"
                                    )
                            
                            # Add to recent activities
                            st.session_state.recent_activities.insert(0, {
                                'type': 'cry_analysis',
                                'result': f"Cry: {cry_reason} ({ensemble_info['best_model']})",
                                'confidence': confidence,
                                'timestamp': datetime.now()
                            })
                            
                            # Keep only last 10 activities
                            if len(st.session_state.recent_activities) > 10:
                                st.session_state.recent_activities = st.session_state.recent_activities[:10]
                
                # Clean up temp file
                try:
                    os.unlink(tmp_path)
                except:
                    pass
        else:
            st.markdown("""
            <div style='text-align: center; padding: 2rem; color: #a0aec0;'>
                <div style='font-size: 3rem; margin-bottom: 1rem;'>👶</div>
                <h3 style='color: #4a5568;'>Add an audio sample</h3>
                <p>Upload a WAV file or record a baby cry sample to get started</p>
            </div>
            """, unsafe_allow_html=True)

elif st.session_state.current_page == 'emotion_chat':
    # Emotion Chat page
    st.markdown("""
    <div class="main-header">
        <h1>💬 Emotion Support Chat</h1>
        <p>Research-grade emotion-aware chatbot designed to improve your emotional well-being</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Check if chatbot is available
    if not EmotionAwareChatbot or st.session_state.chatbot is None:
        st.markdown("""
        <div class="feature-card">
            <h3>⚠️ Configuration Required</h3>
            <p>The emotion chat requires proper configuration to function.</p>
            <ul>
                <li>Ensure your Grok API key is configured in CHATBOT/config.py</li>
                <li>Check that all required dependencies are installed</li>
                <li>Verify internet connection for API calls</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        if 'chatbot_error' in st.session_state:
            st.error(f"Error details: {st.session_state.chatbot_error}")
        
        st.stop()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Chat interface
        st.markdown("### 💬 Chat Interface")
        
        st.markdown('<div class="chat-container">', unsafe_allow_html=True)
        
        if not st.session_state.messages:
            st.markdown("""
            <div style='text-align: center; padding: 2rem; color: #a0aec0;'>
                <div style='font-size: 3rem; margin-bottom: 1rem;'>🤖</div>
                <h3 style='color: #4a5568;'>Start a conversation</h3>
                <p>Share your thoughts and feelings with our AI companion</p>
            </div>
            """, unsafe_allow_html=True)
        
        for message in st.session_state.messages:
            if message['role'] == 'user':
                st.markdown(f"""
                <div class="chat-message user-message">
                    <strong>You:</strong> {message['content']}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="chat-message bot-message">
                    <strong>AI Assistant:</strong> {message['content']}
                </div>
                """, unsafe_allow_html=True)
                
                # Show detailed system info if enabled
                system_info = message.get('system_info', {})
                if st.session_state.show_system_info and system_info:
                    with st.expander("🔍 System Analysis", expanded=False):
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.write(f"**Detected Emotion:** {system_info.get('detected_emotion', 'N/A').title()}")
                            st.write(f"**Confidence:** {system_info.get('confidence', 0):.2%}")
                            st.write(f"**Detected Language:** {system_info.get('source_language_name', system_info.get('source_lang', 'N/A'))}")
                            st.write(f"**Strategy Used:** {system_info.get('strategy_used', 'N/A').title()}")
                        with col_b:
                            st.write(f"**Response Language:** {system_info.get('response_language_name', system_info.get('response_lang', 'N/A'))}")
                            if system_info.get('improvement_score') is not None:
                                improvement = system_info['improvement_score']
                                color = "green" if improvement > 0 else "red" if improvement < 0 else "gray"
                                st.markdown(f"**Improvement Score:** :{color}[{improvement:+.3f}]")
                            emotion_state = system_info.get('emotion_state', {})
                            st.write(f"**Dominant Emotion:** {emotion_state.get('dominant_emotion', 'N/A').title()}")
                            st.write(f"**Trend:** {emotion_state.get('recent_trend', 'N/A').title()}")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        # Current session stats
        st.markdown("### 📊 Session Stats")
        
        st.markdown(f"""
        <div class="stats-card">
            <h4>Messages</h4>
            <div class="value">{len(st.session_state.messages)}</div>
            <div class="label">Exchanged</div>
        </div>
        """, unsafe_allow_html=True)
        
        if st.session_state.messages:
            # Get latest emotion info
            latest_bot_message = None
            for msg in reversed(st.session_state.messages):
                if msg['role'] == 'bot' and 'system_info' in msg:
                    latest_bot_message = msg
                    break
            
            if latest_bot_message:
                info = latest_bot_message['system_info']
                
                st.markdown(f"""
                <div class="stats-card">
                    <h4>Current Emotion</h4>
                    <div class="value">😊</div>
                    <div class="label">{info['detected_emotion'].title()}</div>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(f"""
                <div class="stats-card">
                    <h4>Confidence</h4>
                    <div class="value">{info['confidence']:.0%}</div>
                    <div class="label">Detection Accuracy</div>
                </div>
                """, unsafe_allow_html=True)
        
        # Control buttons
        st.markdown("### 🎛️ Controls")
        
        if st.button("🔄 Reset Chat", use_container_width=True):
            st.session_state.chatbot.reset_conversation()
            st.session_state.messages = []
            st.success("✅ Conversation reset!")
            st.rerun()
        
        if st.button("📊 Show Analytics", use_container_width=True):
            st.session_state.current_page = 'analytics'
            st.rerun()
        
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

        # System info toggle
        st.session_state.show_system_info = st.checkbox("Show System Info", value=st.session_state.show_system_info)
    
    # Chat input
    user_input = st.chat_input("Share your thoughts and feelings...")
    
    if user_input:
        # Add user message
        st.session_state.messages.append({
            'role': 'user',
            'content': user_input
        })
        
        # Process message
        with st.spinner("🤖 AI is thinking..."):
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
                'source_lang': result.get('source_lang', st.session_state.chat_language),
                'source_language_name': result.get('source_language_name', 'Auto-detect'),
                'response_lang': result.get('response_lang', st.session_state.chat_language),
                'response_language_name': result.get('response_language_name', 'Auto-detect'),
                'strategy_used': result['strategy_used'],
                'improvement_score': result['improvement_score'],
                'emotion_state': result['emotion_state']
            }
        })
        
        # Add to recent activities
        st.session_state.recent_activities.insert(0, {
            'type': 'chat_interaction',
            'result': f"Emotion: {result['detected_emotion']}",
            'confidence': result['confidence'],
            'timestamp': datetime.now()
        })
        
        st.rerun()

elif st.session_state.current_page == 'analytics':
    # Analytics page
    st.markdown("""
    <div class="main-header">
        <h1>📊 Analytics Dashboard</h1>
        <p>Insights and performance metrics for Sparsha AI</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Create tabs for different analytics
    tab1, tab2 = st.tabs(["👶 Baby Cry Analytics", "💬 Emotion Chat Analytics"])
    
    with tab1:
        # Baby Cry Analytics
        st.markdown("### 👶 Your Baby's Cry Patterns")
        
        if st.session_state.recent_activities:
            # Filter cry analysis activities
            cry_activities = [a for a in st.session_state.recent_activities if a['type'] == 'cry_analysis']
            
            if cry_activities:
                # Most common cry reason
                cry_reasons = {}
                for activity in cry_activities:
                    reason = activity['result'].split(':')[1].strip().split('(')[0].strip()
                    cry_reasons[reason] = cry_reasons.get(reason, 0) + 1
                most_common = max(cry_reasons, key=cry_reasons.get) if cry_reasons else "N/A"
                
                # Emoji mapping
                emoji_map = {
                    'Belly Pain': '🤕',
                    'Burping': '🍼',
                    'Discomfort': '😣',
                    'Hungry': '🍽️',
                    'Tired': '😴'
                }
                
                # Key insights
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"""
                    <div class="stats-card">
                        <h4>Total Analyses</h4>
                        <div class="value">{len(cry_activities)}</div>
                        <div class="label">Times Analyzed</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class="stats-card">
                        <h4>Most Common Reason</h4>
                        <div class="value">{emoji_map.get(most_common, '👶')}</div>
                        <div class="label">{most_common}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Cry reason distribution chart
                if cry_reasons:
                    st.markdown("### 📊 What Makes Your Baby Cry?")
                    
                    # Create simple chart data
                    chart_data = pd.DataFrame({
                        'Reason': [f"{emoji_map.get(k, '👶')} {k}" for k in cry_reasons.keys()],
                        'Times': list(cry_reasons.values())
                    })
                    
                    fig = px.bar(chart_data, x='Reason', y='Times',
                               color='Times',
                               color_continuous_scale='blues',
                               text='Times')
                    fig.update_traces(textposition='outside')
                    fig.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        font_color='#2d3748',
                        showlegend=False,
                        yaxis_title="Number of Times",
                        xaxis_title=""
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Helpful insights
                    st.markdown("### 💡 Insights")
                    
                    # Get top 2 reasons
                    sorted_reasons = sorted(cry_reasons.items(), key=lambda x: x[1], reverse=True)
                    
                    if len(sorted_reasons) > 0:
                        top_reason = sorted_reasons[0][0]
                        st.info(f"**Most Frequent:** Your baby cries most often due to **{top_reason}** ({sorted_reasons[0][1]} times). Make sure to address this need promptly!")
                    
                    if len(sorted_reasons) > 1:
                        second_reason = sorted_reasons[1][0]
                        st.info(f"**Second Most Common:** **{second_reason}** is also a frequent reason ({sorted_reasons[1][1]} times). Keep an eye on this pattern!")
                
                # Recent history (simplified)
                with st.expander("📝 View Recent History"):
                    for activity in cry_activities[:5]:  # Show last 5
                        time_ago = "Just now" if (datetime.now() - activity['timestamp']).seconds < 60 else f"{(datetime.now() - activity['timestamp']).seconds // 60}m ago"
                        reason = activity['result'].split(':')[1].strip().split('(')[0].strip()
                        
                        st.markdown(f"""
                        <div style="background: #f7fafc; padding: 0.75rem 1rem; border-radius: 10px; 
                                    margin: 0.5rem 0; border-left: 4px solid #667eea;">
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <div>
                                    <strong>{emoji_map.get(reason, '👶')} {reason}</strong>
                                </div>
                                <div style="color: #a0aec0; font-size: 0.85rem;">{time_ago}</div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
            else:
                st.info("👶 No cry analysis data available yet. Start analyzing baby cries to see patterns!")
        else:
            st.info("👶 No cry analysis data available yet. Start analyzing baby cries to see patterns!")
    
    with tab2:
        # Emotion Chat Analytics
        st.markdown("### 💬 Emotion Chat Performance")
        
        if st.session_state.messages and st.session_state.chatbot:
            # Get conversation summary
            summary = st.session_state.chatbot.get_conversation_summary()
            
            # Performance metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"""
                <div class="stats-card">
                    <h4>Total Interactions</h4>
                    <div class="value">{summary['total_turns']}</div>
                    <div class="label">Conversations</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="stats-card">
                    <h4>Success Rate</h4>
                    <div class="value">{summary['improvement_metrics']['success_rate']:.0f}%</div>
                    <div class="label">Improvement</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div class="stats-card">
                    <h4>Avg Improvement</h4>
                    <div class="value">{summary['improvement_metrics']['average_improvement']:.2f}</div>
                    <div class="label">Score</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                best_strategy = st.session_state.chatbot.strategy_selector.get_best_performing_strategy()
                st.markdown(f"""
                <div class="stats-card">
                    <h4>Best Strategy</h4>
                    <div class="value">🎯</div>
                    <div class="label">{best_strategy.title()}</div>
                </div>
                """, unsafe_allow_html=True)
            
            # Charts
            col1, col2 = st.columns(2)
            
            with col1:
                # Emotion distribution
                if summary['emotion_distribution']:
                    st.markdown("### 🎭 Emotion Distribution")
                    emotion_df = pd.DataFrame(
                        list(summary['emotion_distribution'].items()),
                        columns=['Emotion', 'Count']
                    )
                    fig = px.pie(emotion_df, values='Count', names='Emotion', 
                                title="Detected Emotions",
                                color_discrete_sequence=px.colors.qualitative.Set3)
                    fig.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        font_color='#2d3748'
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Strategy effectiveness
                if summary['strategy_effectiveness']:
                    st.markdown("### 🎯 Strategy Performance")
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
                                   title="Strategy Effectiveness",
                                   color='Avg Improvement',
                                   color_continuous_scale='RdYlGn')
                        fig.update_layout(
                            plot_bgcolor='rgba(0,0,0,0)',
                            paper_bgcolor='rgba(0,0,0,0)',
                            font_color='#2d3748'
                        )
                        st.plotly_chart(fig, use_container_width=True)
            
            # Improvement over time chart
            if len(st.session_state.chatbot.conversation_history) > 1:
                st.markdown("### 📈 Emotional Improvement Over Time")
                
                improvements = []
                interactions = []
                for i, turn in enumerate(st.session_state.chatbot.conversation_history):
                    if turn.get('improvement_score') is not None:
                        improvements.append(turn['improvement_score'])
                        interactions.append(i + 1)
                
                if improvements:
                    improvement_df = pd.DataFrame({
                        'Interaction': interactions,
                        'Improvement': improvements
                    })
                    
                    fig = px.line(improvement_df, x='Interaction', y='Improvement',
                                title="Emotional Improvement Trend",
                                markers=True)
                    fig.add_hline(y=0, line_dash="dash", line_color="gray", 
                                 annotation_text="Neutral")
                    fig.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        font_color='#2d3748',
                        yaxis_title="Improvement Score",
                        xaxis_title="Interaction Number"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Show interpretation
                    avg_improvement = sum(improvements) / len(improvements)
                    if avg_improvement > 0.1:
                        st.success(f"✅ Great! Your emotional state is improving with an average score of {avg_improvement:+.3f}")
                    elif avg_improvement > 0:
                        st.info(f"📊 Your emotional state is slightly improving with an average score of {avg_improvement:+.3f}")
                    elif avg_improvement > -0.1:
                        st.warning(f"⚠️ Your emotional state is relatively stable with an average score of {avg_improvement:+.3f}")
                    else:
                        st.error(f"❌ Your emotional state needs attention with an average score of {avg_improvement:+.3f}")
            
            # Export functionality
            st.markdown("### 📥 Export Data")
            if st.button("📊 Export Chat Analytics", use_container_width=True):
                data = st.session_state.chatbot.export_conversation_data()
                st.download_button(
                    label="📥 Download JSON",
                    data=json.dumps(data, indent=2),
                    file_name=f"chat_analytics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
        else:
            st.info("💬 No chat data available yet. Start a conversation to see analytics here!")

else:
    # Fallback for unknown pages
    st.markdown(f"""
    <div class="main-header">
        <h1>� Page Not Found</h1>
        <p>The page you're looking for doesn't exist</p>
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("🏠 Back to Dashboard", use_container_width=True):
        st.session_state.current_page = 'dashboard'
        st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #a0aec0; padding: 2rem; background: white; border-radius: 15px; margin-top: 2rem;'>
    <h3 style='color: #4a5568; margin-bottom: 1rem;'>🤖 Sparsha AI</h3>
    <p style='margin-bottom: 0.5rem;'>AI-powered baby cry analysis with emotional support</p>
</div>
""", unsafe_allow_html=True)
