# MindCare AI - Mental Health Companion

![MindCare AI](https://img.shields.io/badge/MindCare-AI--Therapist-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28.0-red)
![Python](https://img.shields.io/badge/Python-3.8%2B-green)

A sophisticated AI-powered mental health companion that provides emotional support, mood detection, and connects users with Indian mental health resources.

## 🧠 Overview

MindCare AI is an intelligent mental health assistant that combines advanced AI technology with compassionate support. It acts as both a therapist and a friend, offering:

- **Real-time mood detection** from user conversations
- **AI-powered empathetic responses** using Gemini 2.5 Flash and Groq
- **Indian mental health resource integration**
- **Professional crisis intervention guidance**
- **Beautiful, intuitive interface** with advanced UI/UX

## ✨ Features

### 🎯 Core Functionality
- **Mood Detection**: Advanced sentiment analysis and keyword matching
- **AI Conversations**: Natural, empathetic responses using state-of-the-art AI models
- **Crisis Detection**: Automatic identification of urgent mental health situations
- **Conversation History**: Persistent chat history with mood tracking
- **Professional Resources**: Direct access to Indian mental health helplines

### 🎨 Advanced UI/UX
- **Glass Morphism Design**: Sophisticated dark theme with gradient effects
- **Collapsible Sidebar**: Insights panel with emotional analytics
- **Real-time Mood Indicators**: Visual mood tracking with confidence scores
- **Responsive Design**: Works seamlessly across all devices
- **Smooth Animations**: Professional transitions and interactions

### 🇮🇳 Indian Mental Health Integration
- **Emergency Services**: 112 (All India Emergency) and 100 (Police)
- **24/7 Helplines**: Vandrevala Foundation, KIRAN Mental Health
- **Specialized Support**: iCall Psychosocial Helpline, COOJ Mental Health
- **Regional Coverage**: Pan-India mental health resources

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- Google Gemini API key
- Groq API key (optional, for fallback)

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd mental-health-agent
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Set up environment variables**
Create a `.env` file in the root directory:
```env
# Google Gemini API Key
GOOGLE_API_KEY=your_gemini_api_key_here

# Groq API Key (fallback)
GROQ_API_KEY=your_groq_api_key_here

# Model Names
GEMINI_MODEL=gemini-2.5-flash
GROQ_MODEL=llama-3.1-8b-instant
```

4. **Run the application**
```bash
streamlit run app.py
```

## 📁 Project Structure

```
mental-health-agent/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── .env                  # Environment variables (create this)
├── mental_health_data.csv # Optional local dataset
└── README.md             # This file
```

## 🔧 Configuration

### API Keys Setup

1. **Google Gemini API**:
   - Visit [Google AI Studio](https://aistudio.google.com/)
   - Create an API key
   - Add to `.env` as `GOOGLE_API_KEY`

2. **Groq API** (Optional Fallback):
   - Visit [Groq Cloud](https://console.groq.com/)
   - Create an API key
   - Add to `.env` as `GROQ_API_KEY`

### Local Dataset (Optional)

Place your mental health dataset in the project directory with one of these names:
- `mental_health_data.csv`
- `dataset.csv`
- `data/mental_health.csv`
- `mental_health_dataset.csv`

## 🎮 How to Use

1. **Start a Conversation**:
   - Type your thoughts in the input area
   - Click "Send Message 🚀"
   - Receive empathetic AI responses

2. **View Insights**:
   - Click "📊 Open Insights Panel" to expand sidebar
   - Monitor your emotional patterns
   - Access coping strategies and resources

3. **Crisis Support**:
   - The app automatically detects crisis situations
   - Provides immediate Indian helpline numbers
   - Offers professional guidance

## 🛠️ Technical Details

### AI Models Used
- **Primary**: Gemini 2.5 Flash (Google)
- **Fallback**: Llama 3.1 8B Instant (Groq)
- **Mood Detection**: TextBlob + Custom keyword analysis

### Key Technologies
- **Frontend**: Streamlit with custom CSS
- **AI Integration**: Google Generative AI, Groq API
- **Data Processing**: Pandas, NumPy, TextBlob
- **Styling**: Advanced CSS with CSS variables

### Mood Detection Algorithm
1. **Keyword Matching**: Identifies emotional keywords
2. **Sentiment Analysis**: Uses TextBlob for polarity scoring
3. **Confidence Scoring**: Combines multiple approaches
4. **Dataset Integration**: Optional local data enhancement

## 🆘 Crisis Resources (India)

### Emergency Contacts
- **All India Emergency**: `112`
- **Police**: `100`
- **Vandrevala Foundation**: `1860-2662-345` (24/7)
- **KIRAN Mental Health**: `1800-599-0019` (24/7)
- **iCall Psychosocial**: `+91-9152987821` (Mon-Sat, 10AM-8PM)

## 🤝 Contributing

We welcome contributions to enhance MindCare AI:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

### Areas for Contribution
- Additional mental health resources
- Improved mood detection algorithms
- UI/UX enhancements
- Multilingual support
- Local dataset contributions

## ⚠️ Important Disclaimer

**MindCare AI is not a substitute for professional mental health care.** This application provides supportive listening and should not be used for:

- Clinical diagnoses
- Emergency medical situations
- Replacement for licensed therapy
- Crisis intervention without professional backup

**For emergencies, always contact licensed mental health professionals or emergency services.**

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Google Gemini AI for advanced language model capabilities
- Groq for high-performance inference
- Indian mental health organizations for their vital services
- Streamlit for the excellent web application framework

## 📞 Support

For technical issues or questions about this application, please open an issue in the GitHub repository.

For mental health support, please use the Indian helpline numbers provided within the application.

---

**Remember**: Your mental health matters. Reach out for professional help when needed. 💙