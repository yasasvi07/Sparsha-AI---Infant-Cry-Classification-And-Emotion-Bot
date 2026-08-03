# Sparsha AI – Infant Cry Classification & Emotion Bot

**Sparsha AI** is an AI-powered application designed to understand infant cries and provide meaningful assistance to parents and caregivers.

The project combines **Infant Cry Classification using Machine Learning** with an **Emotion-Aware Chatbot** to create an intelligent and interactive system.

The system analyses an infant's cry to identify its likely reason and provides an interactive chatbot through which users can communicate and receive helpful responses.

---

## ✨ Features

### 👶 Infant Cry Classification

Sparsha AI analyses an infant's crying audio and predicts the possible reason behind the cry.

The system can classify cries into categories such as:

* 🍼 Hunger
* 😴 Sleepiness
* 😣 Discomfort
* 😢 Pain
* 👶 Other needs

The project explores and compares multiple Machine Learning models:

* K-Nearest Neighbours (KNN)
* XGBoost

Audio features are extracted from cry recordings and processed before being passed to the trained models.

---

### 💬 Emotion-Aware Chatbot

Sparsha AI provides an interactive, emotion-aware chatbot that analyses the user's emotional state and adapts its responses accordingly.

The chatbot includes:

* Natural-language conversation
* Emotion detection from user messages
* Emotion-aware responses
* Multi-language support
* AI-generated responses
* Context-aware response strategies

### 🧠 Response Strategies

The chatbot uses different strategies depending on the user's emotional state and conversational context.

#### ❤️ Empathize

Acknowledges and validates the user's feelings to make the conversation feel understanding and supportive.

#### 🧘 Calm

Provides reassuring and calming responses when the user appears stressed, anxious, or overwhelmed.

#### 🔄 Reframe

Helps the user look at a difficult situation from a more constructive or positive perspective.

#### 💪 Encourage

Motivates and supports the user when they feel discouraged, uncertain, or lack confidence.

#### 🎉 Celebrate

Recognises achievements, progress, and positive emotions with encouraging and enthusiastic responses.

### 🔄 Emotion-Aware Response Flow

```text
                    ┌──────────────────┐
                    │   User Message   │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ Emotion Detection│
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ Identify Emotion │
                    └────────┬─────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │ Select Strategy       │
                  └──────────┬───────────┘
                             │
          ┌──────────┬───────┼───────┬──────────┐
          ▼          ▼       ▼       ▼          ▼
      Empathize    Calm   Reframe Encourage  Celebrate
          │          │       │       │          │
          └──────────┴───────┼───────┴──────────┘
                             ▼
                  ┌──────────────────────┐
                  │ Generate Response    │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │ Supportive Reply     │
                  └──────────────────────┘
```

The chatbot therefore goes beyond simply detecting emotions by **adapting the purpose and style of its response to the user's emotional context**.

---

## 🧠 System Architecture

```text
                    ┌───────────────────────┐
                    │       User Input      │
                    └───────────┬───────────┘
                                │
                ┌───────────────┴────────────────┐
                │                                │
                ▼                                ▼
       🎙️ Infant Cry Audio                💬 Chatbot Message
                │                                │
                ▼                                ▼
       Audio Feature Extraction          Language Processing
                │                                │
                ▼                                ▼
       Feature Preprocessing               Emotion Detection
                │                                │
                ▼                                ▼
       ML Classification Model          Strategy Selection
                │                                │
                ▼                       ┌────────┴────────┐
       Cry Classification               │                 │
                │                   Empathize          Calm
                │                   Reframe           Encourage
                │                   Celebrate
                │                       │
                │                       ▼
                │                Response Generation
                │                       │
                └───────────────┬───────┘
                                ▼
                     Sparsha AI Response
```

---

## 🛠️ Technologies Used

### Machine Learning

* Python
* Scikit-learn
* XGBoost
* NumPy
* Pandas
* Librosa

### Chatbot

* Python
* Natural Language Processing
* Emotion Detection
* Language Processing
* AI/LLM-based Response Generation

### Application

* Streamlit / Flask
* HTML/CSS
* Python

### Development Tools

* Git
* GitHub
* VS Code

---

## 📂 Project Structure

```text
Sparsha-AI/
│
├── BABY/
│   ├── app.py
│   ├── baby_cry_classifier.py
│   ├── batch_predict.py
│   ├── compare_models.py
│   ├── predict_audio.py
│   ├── predict_cry.py
│   ├── train_from_audio.py
│   ├── train_from_csv.py
│   ├── requirements.txt
│   │
│   ├── README.md
│   ├── QUICKSTART.md
│   ├── PROJECT_SUMMARY.md
│   └── ...
│
├── CHATBOT/
│   ├── app.py
│   ├── chatbot.py
│   ├── emotion_detector.py
│   ├── language_support.py
│   ├── llm_generator.py
│   └── requirements.txt
│
├── app.py
├── requirements_combined.txt
├── .gitignore
└── README.md
```

---

## 🔄 How It Works

### Step 1 – Infant Cry Input

The user provides an infant cry recording through the application.

### Step 2 – Audio Processing

The audio is processed using techniques such as:

* Noise processing
* Audio segmentation
* Feature extraction

Relevant audio characteristics are extracted using libraries such as **Librosa**.

### Step 3 – Feature Extraction

The system extracts meaningful audio features from the recording.

These features are passed through the preprocessing pipeline before classification.

### Step 4 – Machine Learning Prediction

The processed features are passed to the trained classification model.

The model predicts the most likely reason for the infant's cry.

### Step 5 – Chatbot Interaction

Users can communicate with the Sparsha AI chatbot using natural language.

The chatbot analyses the user's message and determines the emotional context.

### Step 6 – Strategy Selection

Based on the detected emotion and conversation context, the chatbot selects an appropriate response strategy:

* **Empathize**
* **Calm**
* **Reframe**
* **Encourage**
* **Celebrate**

### Step 7 – Intelligent Response

The selected strategy is used to generate a context-aware and emotionally appropriate response.

---

## 📊 Machine Learning Models

The project experiments with multiple classification algorithms:

| Model   | Purpose            |
| ------- | ------------------ |
| KNN     | Cry classification |
| XGBoost | Cry classification |

The models can be evaluated and compared based on their classification performance to determine the most suitable approach.

---

## 📈 Dataset

The infant cry classification component uses infant cry audio/features for training and evaluation.

The project also supports working with extracted feature datasets in CSV format.

The pipeline can be used to:

1. Load the dataset
2. Preprocess the data
3. Extract relevant features
4. Train ML models
5. Evaluate model performance
6. Save trained models
7. Predict the category of new cry recordings

---

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone <your-github-repository-url>
cd Sparsha-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements_combined.txt
```

If the components have separate requirements files:

```bash
pip install -r BABY/requirements.txt
```

```bash
pip install -r CHATBOT/requirements.txt
```

---

## ▶️ Running the Application

Run the main application:

```bash
python app.py
```

If the application uses Streamlit:

```bash
streamlit run app.py
```

Then open the local URL displayed in the terminal.

---

## 🧪 Model Training

To train the infant cry classification models:

```bash
python BABY/train_from_audio.py
```

or:

```bash
python BABY/train_from_csv.py
```

The trained models can then be used for prediction.

---

## 🔮 Future Enhancements

* 🎙️ Real-time infant cry detection
* 📱 Android/iOS application
* ☁️ Cloud deployment
* 🧠 Deep Learning-based cry classification
* 🔊 Real-time audio streaming
* 🌍 Additional language support
* 💬 Improved conversational capabilities
* 📊 Parent-friendly analytics dashboard
* 🔔 Intelligent notifications
* 👨‍👩‍👧 Personalised recommendations based on historical cry patterns

---

## 🎯 Project Objective

The primary objective of Sparsha AI is to explore how **Machine Learning, Natural Language Processing, Emotion Detection, and conversational AI** can be combined to build an intelligent and user-friendly assistant for parents and caregivers.

