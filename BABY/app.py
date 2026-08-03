import streamlit as st
import os
import numpy as np
from baby_cry_classifier import BabyCryClassifier
import tempfile

st.set_page_config(
    page_title="Baby Cry Classifier",
    page_icon="👶",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #FF6B6B;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #4ECDC4;
        margin-top: 2rem;
    }
    .result-box {
        padding: 2rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_classifier(model_type):
    """Load the trained model"""
    classifier = BabyCryClassifier()
    
    model_files = {
        'K-Nearest Neighbors': ('baby_cry_knn_audio.pkl', 'scaler_audio.pkl'),
        'Support Vector Machine': ('baby_cry_svm_audio.pkl', 'scaler_audio.pkl'),
        'Decision Tree': ('baby_cry_decision_tree_audio.pkl', 'scaler_audio.pkl'),
        'Random Forest': ('baby_cry_random_forest_audio.pkl', 'scaler_audio.pkl'),
        'XGBoost': ('baby_cry_xgboost_audio.pkl', 'scaler_audio.pkl')
    }
    
    try:
        model_path, scaler_path = model_files[model_type]
        classifier.load_model(model_path, scaler_path)
        return classifier
    except FileNotFoundError:
        return None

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

def main():
    st.markdown('<h1 class="main-header">👶 Baby Cry Classifier</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    <div style='text-align: center; margin-bottom: 2rem;'>
        <p style='font-size: 1.2rem;'>
            Upload or record a baby cry audio sample to predict the reason behind the cry
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        model_type = st.selectbox(
            "Select Model",
            ["K-Nearest Neighbors", "Support Vector Machine", "Decision Tree", "Random Forest", "XGBoost"],
            index=3,  # Default to Random Forest
            help="Choose the machine learning model for prediction"
        )
        
        st.markdown("---")
        st.header("📊 Model Info")
        st.markdown("""
        **Features Used: 193**
        - 40 MFCCs
        - 12 Chroma
        - 128 Mel-spectrogram
        - 7 Spectral contrast
        - 6 Tonnetz
        
        **Cry Categories:**
        - 🤕 Belly Pain
        - 🍼 Burping
        - 😣 Discomfort
        - 🍽️ Hungry
        - 😴 Tired
        """)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<h2 class="sub-header">🎙️ Audio Input</h2>', unsafe_allow_html=True)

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
            recorded_audio = render_audio_recorder("standalone_baby_cry_recording")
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
        st.markdown('<h2 class="sub-header">🔍 Prediction</h2>', unsafe_allow_html=True)
        
        if tmp_path is not None:
            if st.button("🎯 Analyze Cry", type="primary", use_container_width=True):
                with st.spinner("Analyzing audio... Extracting 193 features..."):
                    # Load classifier
                    classifier = load_classifier(model_type)
                    
                    if classifier is None:
                        st.error("❌ Model not found! Please train the model first by running: `python baby_cry_classifier.py`")
                    else:
                        # Make prediction
                        result = classifier.predict(tmp_path)
                        
                        if result[0] is None:
                            st.error("❌ Error processing audio file")
                        else:
                            cry_reason, confidence, probabilities = result
                            
                            # Display results
                            st.markdown('<div class="result-box">', unsafe_allow_html=True)
                            
                            # Emoji mapping
                            emoji_map = {
                                'Belly Pain': '🤕',
                                'Burping': '🍼',
                                'Discomfort': '😣',
                                'Hungry': '🍽️',
                                'Tired': '😴'
                            }
                            
                            st.markdown(f"### {emoji_map.get(cry_reason, '👶')} {cry_reason}")
                            st.markdown(f"**Confidence:** {confidence * 100:.2f}%")
                            
                            # Progress bar for confidence (convert to Python float)
                            st.progress(float(confidence))
                            
                            st.markdown('</div>', unsafe_allow_html=True)
                            
                            # Probability distribution
                            st.markdown("### 📊 Probability Distribution")
                            
                            prob_data = {}
                            for label_id, label_name in classifier.label_mapping.items():
                                prob_data[f"{emoji_map.get(label_name, '👶')} {label_name}"] = probabilities[label_id] * 100
                            
                            st.bar_chart(prob_data)
                            
                            # Detailed probabilities
                            with st.expander("📈 Detailed Probabilities"):
                                for label_id, label_name in classifier.label_mapping.items():
                                    prob = probabilities[label_id]
                                    st.metric(
                                        label=f"{emoji_map.get(label_name, '👶')} {label_name}",
                                        value=f"{prob * 100:.2f}%"
                                    )
                
                # Clean up temp file
                try:
                    os.unlink(tmp_path)
                except:
                    pass
        else:
            st.info("👆 Upload a WAV file or record audio to get started")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Baby Cry Classifier | Using Machine Learning to understand baby needs</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
