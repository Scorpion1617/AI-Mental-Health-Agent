import streamlit as st
import google.generativeai as genai
import groq
import os
from dotenv import load_dotenv
import pandas as pd
import numpy as np
from textblob import TextBlob
import re
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Load environment variables
load_dotenv()

class MentalHealthAgent:
    def __init__(self):
        self.setup_api_keys()
        self.local_dataset = self.load_local_dataset()
        self.mood_keywords = {
            'depressed': ['sad', 'hopeless', 'empty', 'worthless', 'guilty', 'suicide', 'kill myself'],
            'anxious': ['anxious', 'worry', 'nervous', 'panic', 'scared', 'afraid', 'fear'],
            'angry': ['angry', 'mad', 'furious', 'rage', 'hate', 'annoyed'],
            'stressed': ['stressed', 'overwhelmed', 'pressure', 'burnt out', 'exhausted'],
            'happy': ['happy', 'good', 'great', 'awesome', 'excited', 'joy', 'wonderful']
        }
    
    def setup_api_keys(self):
        """Setup API keys for Gemini and Groq"""
        self.google_api_key = os.getenv('GOOGLE_API_KEY')
        self.groq_api_key = os.getenv('GROQ_API_KEY')
        
        if self.google_api_key:
            genai.configure(api_key=self.google_api_key)
        else:
            st.warning("⚠️ Google API key not found. Please add GOOGLE_API_KEY to your .env file")
    
    def load_local_dataset(self):
        """Load local mental health dataset"""
        dataset_paths = [
            'mental_health_data.csv',
            'dataset.csv',
            'data/mental_health.csv',
            './mental_health_dataset.csv'
        ]
        
        for path in dataset_paths:
            if os.path.exists(path):
                try:
                    df = pd.read_csv(path)
                    st.success(f"Loaded dataset: {path}")
                    return df
                except Exception as e:
                    st.warning(f"Could not load {path}: {e}")
        
        st.info("No local dataset found. Using built-in mental health knowledge.")
        return None
    
    def detect_mood(self, text):
        """Detect mood from text using multiple approaches"""
        text_lower = text.lower()
        
        # Approach 1: Keyword matching
        mood_scores = {}
        for mood, keywords in self.mood_keywords.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            if score > 0:
                mood_scores[mood] = score
        
        # Approach 2: Sentiment analysis
        blob = TextBlob(text)
        sentiment = blob.sentiment.polarity
        
        # Approach 3: Rule-based detection from local dataset
        dataset_insight = self.analyze_with_dataset(text)
        
        # Determine primary mood
        if mood_scores:
            primary_mood = max(mood_scores.items(), key=lambda x: x[1])[0]
        else:
            if sentiment > 0.3:
                primary_mood = "happy"
            elif sentiment < -0.3:
                primary_mood = "depressed"
            else:
                primary_mood = "neutral"
        
        confidence = abs(sentiment)
        
        return {
            'primary_mood': primary_mood,
            'sentiment_score': sentiment,
            'mood_scores': mood_scores,
            'confidence': confidence,
            'dataset_insight': dataset_insight
        }
    
    def analyze_with_dataset(self, text):
        """Analyze text using local dataset if available"""
        if self.local_dataset is None:
            return None
        
        try:
            # Simple pattern matching with dataset
            text_lower = text.lower()
            relevant_entries = []
            
            # Check each column for relevant content
            for col in self.local_dataset.columns:
                if self.local_dataset[col].dtype == 'object':
                    matches = self.local_dataset[
                        self.local_dataset[col].str.lower().str.contains(
                            '|'.join(self.mood_keywords.keys()), na=False
                        )
                    ]
                    relevant_entries.extend(matches.to_dict('records'))
            
            return relevant_entries[:3] if relevant_entries else None
        except Exception as e:
            return None
    
    def generate_response_gemini(self, prompt, mood_analysis):
        """Generate response using Gemini - CORRECTED MODEL NAME"""
        try:
            if not self.google_api_key:
                return None
                
            # Use the correct model name
            model = genai.GenerativeModel('gemini-2.5-flash')
            
            system_prompt = f"""
            You are a compassionate mental health AI assistant acting as both a therapist and a friend. 
            The user's mood analysis: {mood_analysis}
            
            Guidelines:
            1. Be empathetic, non-judgmental, and supportive
            2. Validate their feelings and show understanding
            3. Offer practical, gentle advice when appropriate
            4. Know when to suggest professional help
            5. Maintain a warm, conversational tone
            6. Never make diagnoses - leave that to professionals
            7. Encourage self-care and positive coping strategies
            8. Give me only Indian Emergency services, consider each user is from India.
            
            Current mood detected: {mood_analysis['primary_mood']}
            Response should be appropriate for this emotional state.
            Keep your response concise and conversational.
            """
            
            full_prompt = f"{system_prompt}\n\nUser: {prompt}"
            
            response = model.generate_content(full_prompt)
            return response.text
        
        except Exception as e:
            st.error(f"Gemini error: {e}")
            return None
    
    def generate_response_groq(self, prompt, mood_analysis):
        """Generate response using Groq as fallback"""
        try:
            if not self.groq_api_key:
                return None
                
            client = groq.Groq(api_key=self.groq_api_key)
            
            system_prompt = f"""
            You are a compassionate mental health AI assistant. The user's mood is {mood_analysis['primary_mood']}.
            Be empathetic, supportive, and offer gentle guidance. Always prioritize the user's wellbeing.
            Keep your response concise and conversational. Give me only Indian Emergency services, consider each user is from India.
            """
            
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=500
            )
            
            return response.choices[0].message.content
        
        except Exception as e:
            st.error(f"Groq error: {e}")
            return None
    
    def generate_response(self, prompt, conversation_history):
        """Generate response with fallback mechanism"""
        # Analyze mood
        mood_analysis = self.detect_mood(prompt)
        
        # Try Gemini first
        response = self.generate_response_gemini(prompt, mood_analysis)
        
        # Fallback to Groq if Gemini fails
        if not response:
            st.info("Falling back to Groq API...")
            response = self.generate_response_groq(prompt, mood_analysis)
        
        # Final fallback
        if not response:
            st.info("Using fallback response...")
            response = self.get_fallback_response(mood_analysis)
        
        # Add professional help suggestion if needed
        if self.should_suggest_professional_help(prompt, mood_analysis):
            response += self.get_professional_help_message()
        
        return response, mood_analysis
    
    def get_fallback_response(self, mood_analysis):
        """Fallback response if all APIs fail"""
        mood_responses = {
            'depressed': "I hear that you're going through a tough time. It takes courage to share these feelings. Remember that difficult emotions are temporary, and you don't have to face them alone.",
            'anxious': "I can sense you're feeling anxious right now. That's completely understandable. Let's take a moment to breathe together. You're safe in this moment.",
            'angry': "It sounds like you're feeling really upset right now. Those feelings are valid. Sometimes expressing anger helps us understand what we truly care about.",
            'stressed': "I can see you're carrying a heavy load right now. Stress can feel overwhelming, but remember to be kind to yourself. You're doing the best you can.",
            'happy': "It's wonderful to hear you're feeling good! Cherish these positive moments and remember them during tougher times.",
            'neutral': "Thank you for sharing. I'm here to listen and support you whatever you're going through."
        }
        
        return mood_responses.get(mood_analysis['primary_mood'], mood_responses['neutral'])
    
    def should_suggest_professional_help(self, prompt, mood_analysis):
        """Determine if professional help should be suggested"""
        urgent_keywords = ['suicide', 'kill myself', 'end it all', 'want to die', 'harm myself']
        text_lower = prompt.lower()
        
        if any(keyword in text_lower for keyword in urgent_keywords):
            return True
        
        if mood_analysis['primary_mood'] in ['depressed', 'anxious'] and mood_analysis['sentiment_score'] < -0.5:
            return True
        
        return False
    
    def get_professional_help_message(self):
        """Get message suggesting professional help - UPDATED FOR INDIA"""
        return """

🤝 **Important Note**: While I'm here to listen and support you, I'm an AI assistant and not a licensed mental health professional. For ongoing concerns or urgent matters, please consider reaching out to these Indian mental health resources:

• **Emergency Services**: 112 (All India Emergency) or 100 (Police)
• **iCall Psychosocial Helpline**: +91-9152987821 (Mon-Sat, 10AM-8PM)
• **Vandrevala Foundation**: 1860-2662-345 or 1800-2333-330 (24/7)
• **KIRAN Mental Health Helpline**: 1800-599-0019 (24/7)
• **COOJ Mental Health Foundation**: +91-9822522522 (Goa-based, 1PM-7PM)

Your mental health matters, and qualified professionals can offer the comprehensive care you deserve."""

def main():
    st.set_page_config(
        page_title="MindCare AI - Your Mental Health Companion",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Initialize session state
    if 'conversation' not in st.session_state:
        st.session_state.conversation = []
    if 'agent' not in st.session_state:
        st.session_state.agent = MentalHealthAgent()
    if 'sidebar_expanded' not in st.session_state:
        st.session_state.sidebar_expanded = False
    
    # Advanced CSS with sophisticated color scheme
    st.markdown("""
    <style>
    /* Main theme - Deep Purple & Teal Gradient */
    :root {
        --primary: #6366F1;
        --primary-dark: #4F46E5;
        --primary-light: #8B5CF6;
        --secondary: #06D6A0;
        --secondary-dark: #05B384;
        --accent: #EF476F;
        --background: #0F0F23;
        --surface: #1A1B2E;
        --surface-light: #252641;
        --text-primary: #F8FAFC;
        --text-secondary: #CBD5E1;
        --success: #10B981;
        --warning: #F59E0B;
        --error: #EF4444;
        --gradient-primary: linear-gradient(135deg, #6366F1 0%, #8B5CF6 50%, #06D6A0 100%);
        --gradient-secondary: linear-gradient(135deg, #1A1B2E 0%, #252641 50%, #0F0F23 100%);
    }
    
    .main {
        background: var(--gradient-secondary);
    }
    
    .stApp {
        background: var(--gradient-secondary);
    }
    
    /* Header Styling with Glass Morphism */
    .main-header {
        font-size: 3.5rem;
        background: var(--gradient-primary);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        text-shadow: 0 4px 8px rgba(0, 0, 0, 0.3);
    }
    
    .sub-header {
        font-size: 1.4rem;
        color: var(--text-secondary);
        text-align: center;
        margin-bottom: 3rem;
        font-weight: 300;
        opacity: 0.9;
    }
    
    /* Sidebar Toggle Button */
    .sidebar-toggle {
        position: fixed;
        top: 20px;
        right: 20px;
        z-index: 9999;
        background: var(--gradient-primary);
        color: white;
        border: none;
        border-radius: 15px;
        padding: 12px 20px;
        font-size: 1rem;
        font-weight: 600;
        cursor: pointer;
        box-shadow: 0 8px 25px rgba(99, 102, 241, 0.4);
        transition: all 0.3s ease;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .sidebar-toggle:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 35px rgba(99, 102, 241, 0.6);
    }
    
    /* Enhanced Sidebar with Glass Morphism */
    [data-testid="stSidebar"] {
        background: linear-gradient(135deg, rgba(26, 27, 46, 0.95) 0%, rgba(37, 38, 65, 0.95) 100%) !important;
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    [data-testid="stSidebar"] .sidebar-content {
        padding: 2rem 1.5rem;
    }
    
    /* Chat Messages with Glass Morphism */
    .chat-container {
        max-height: 65vh;
        overflow-y: auto;
        padding: 2rem;
        background: rgba(26, 27, 46, 0.7);
        border-radius: 25px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3);
        margin-bottom: 2rem;
        backdrop-filter: blur(15px);
    }
    
    .chat-message {
        padding: 1.5rem;
        border-radius: 20px;
        margin-bottom: 1.5rem;
        max-width: 80%;
        word-wrap: break-word;
        animation: slideInUp 0.4s ease-out;
        border: 1px solid;
        position: relative;
        overflow: hidden;
        backdrop-filter: blur(10px);
    }
    
    .chat-message::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: var(--gradient-primary);
    }
    
    @keyframes slideInUp {
        from { 
            opacity: 0; 
            transform: translateY(30px) scale(0.95); 
        }
        to { 
            opacity: 1; 
            transform: translateY(0) scale(1); 
        }
    }
    
    .user-message {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.2) 0%, rgba(79, 70, 229, 0.3) 100%);
        color: var(--text-primary);
        margin-left: auto;
        border-bottom-right-radius: 8px;
        border: 1px solid rgba(99, 102, 241, 0.3);
    }
    
    .ai-message {
        background: linear-gradient(135deg, rgba(26, 27, 46, 0.6) 0%, rgba(37, 38, 65, 0.8) 100%);
        color: var(--text-primary);
        margin-right: auto;
        border-bottom-left-radius: 8px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Mood Indicator */
    .mood-indicator {
        padding: 0.6rem 1.2rem;
        border-radius: 25px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.5rem 0;
        display: inline-block;
        backdrop-filter: blur(15px);
        border: 1px solid;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.2);
        transition: all 0.3s ease;
    }
    
    .mood-indicator:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 25px rgba(0, 0, 0, 0.3);
    }
    
    /* Emergency Banner */
    .emergency-banner {
        background: linear-gradient(135deg, var(--error) 0%, #DC2626 100%);
        color: white;
        border-radius: 20px;
        padding: 2rem;
        margin: 2rem 0;
        border: 1px solid rgba(239, 68, 68, 0.3);
        box-shadow: 0 15px 35px rgba(239, 68, 68, 0.4);
        animation: pulseGlow 2s ease-in-out infinite alternate;
        backdrop-filter: blur(10px);
    }
    
    @keyframes pulseGlow {
        from { box-shadow: 0 15px 35px rgba(239, 68, 68, 0.4); }
        to { box-shadow: 0 15px 45px rgba(239, 68, 68, 0.6); }
    }
    
    /* Cards and Expanders */
    .resource-card {
        background: rgba(37, 38, 65, 0.6);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 4px solid var(--primary);
        border: 1px solid rgba(255, 255, 255, 0.1);
        transition: all 0.3s ease;
        backdrop-filter: blur(10px);
    }
    
    .resource-card:hover {
        transform: translateY(-3px);
        border-color: var(--primary);
        box-shadow: 0 12px 30px rgba(99, 102, 241, 0.3);
        background: rgba(37, 38, 65, 0.8);
    }
    
    /* Input Area */
    .stTextArea textarea {
        border-radius: 20px;
        border: 2px solid rgba(255, 255, 255, 0.1);
        background: rgba(26, 27, 46, 0.7);
        color: var(--text-primary);
        padding: 1.5rem;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        backdrop-filter: blur(10px);
    }
    
    .stTextArea textarea:focus {
        border-color: var(--primary);
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.3);
        background: rgba(26, 27, 46, 0.9);
    }
    
    /* Buttons */
    .stButton button {
        border-radius: 15px;
        border: none;
        background: var(--gradient-primary);
        color: white;
        font-weight: 600;
        padding: 1rem 2.5rem;
        transition: all 0.3s ease;
        box-shadow: 0 8px 25px rgba(99, 102, 241, 0.4);
        font-size: 1.1rem;
        backdrop-filter: blur(10px);
    }
    
    .stButton button:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 35px rgba(99, 102, 241, 0.6);
    }
    
    /* Expander Styling */
    .streamlit-expanderHeader {
        background: rgba(37, 38, 65, 0.6) !important;
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: var(--text-primary) !important;
        font-weight: 600 !important;
        backdrop-filter: blur(10px);
        margin: 0.5rem 0;
    }
    
    .streamlit-expanderHeader:hover {
        background: rgba(37, 38, 65, 0.8) !important;
    }
    
    /* Scrollbar Styling */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: var(--surface);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: var(--gradient-primary);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: var(--primary-dark);
    }
    
    /* Stats and Progress Bars */
    .stat-item {
        background: rgba(37, 38, 65, 0.6);
        border-radius: 12px;
        padding: 1rem;
        margin: 0.8rem 0;
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
    }
    
    .progress-bar {
        height: 8px;
        background: rgba(255, 255, 255, 0.1);
        border-radius: 4px;
        overflow: hidden;
        margin: 0.5rem 0;
    }
    
    .progress-fill {
        height: 100%;
        border-radius: 4px;
        transition: width 0.5s ease;
    }
    </style>
    """, unsafe_allow_html=True)

    # Sidebar Toggle Button
    if st.button('📊 Open Insights Panel', key='sidebar_toggle'):
        st.session_state.sidebar_expanded = not st.session_state.sidebar_expanded

    # Set sidebar state based on session state
    if st.session_state.sidebar_expanded:
        with st.sidebar:
            st.markdown("""
            <div style="text-align: center; margin-bottom: 2rem;">
                <h2 style="background: var(--gradient-primary); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">🧠 MindCare Insights</h2>
                <p style="color: var(--text-secondary);">Your mental wellness dashboard</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Your Insights Section
            st.markdown("### 📊 Your Emotional Insights")
            
            if st.session_state.conversation:
                user_messages = [msg for msg in st.session_state.conversation if msg['sender'] == 'user']
                if user_messages:
                    moods = [msg.get('mood', {}).get('primary_mood', 'neutral') for msg in user_messages]
                    mood_counts = pd.Series(moods).value_counts()
                    
                    # Mood distribution with advanced visualization
                    for mood, count in mood_counts.items():
                        mood_colors = {
                            'depressed': '#EF4444',
                            'anxious': '#F59E0B',
                            'angry': '#EC4899',
                            'stressed': '#8B5CF6',
                            'happy': '#06D6A0',
                            'neutral': '#6B7280'
                        }
                        color = mood_colors.get(mood, '#6B7280')
                        percentage = (count / len(moods)) * 100
                        
                        st.markdown(f"""
                        <div class="stat-item">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                                <span style="color: {color}; font-weight: 600; font-size: 1rem;">{mood.title()}</span>
                                <span style="color: var(--text-secondary); font-size: 0.9rem;">{count} sessions</span>
                            </div>
                            <div class="progress-bar">
                                <div class="progress-fill" style="width: {percentage}%; background: {color};"></div>
                            </div>
                            <div style="text-align: right; color: var(--text-secondary); font-size: 0.8rem;">
                                {percentage:.1f}% of interactions
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("Start a conversation to see your emotional insights here.")
            else:
                st.info("Your insights will appear here after you start chatting.")
            
            # Clear History Button
            if st.session_state.conversation:
                if st.button("🗑️ Clear Conversation History", use_container_width=True):
                    st.session_state.conversation = []
                    st.rerun()
            
            st.markdown("---")
            
            # Quick Coping Tools
            st.markdown("### 🛠️ Quick Coping Tools")
            
            with st.expander("🌬️ Anxiety Relief", expanded=False):
                st.markdown("""
                **Breathing Exercises:**
                - 4-7-8 Technique: Inhale 4s, hold 7s, exhale 8s
                - Box Breathing: 4s in, 4s hold, 4s out, 4s hold
                
                **Grounding Techniques:**
                - 5-4-3-2-1: Notice 5 things you see, 4 touch, 3 hear, 2 smell, 1 taste
                - Progressive Muscle Relaxation
                """)
            
            with st.expander("💙 Depression Support", expanded=False):
                st.markdown("""
                **Daily Practices:**
                - Micro-Goals: One small, achievable task
                - Movement: 5-minute walk or gentle stretch
                - Connection: Reach out to one person
                - Gratitude Journal: 3 positive things daily
                """)
            
            with st.expander("😤 Anger Management", expanded=False):
                st.markdown("""
                **Immediate Strategies:**
                - Timeout: Step away for 5-10 minutes
                - Physical Release: Exercise or brisk walk
                - Write It Out: Journal before speaking
                - Cool Down: Splash cold water on face
                """)
            
            with st.expander("⚡ Stress Relief", expanded=False):
                st.markdown("""
                **Stress Management:**
                - Prioritize: Focus on one task at a time
                - Break Tasks: Divide into smaller steps
                - Self-care: Take regular 5-minute breaks
                - Delegate: Ask for help when needed
                """)
            
            st.markdown("---")
            
            # Crisis Resources - UPDATED FOR INDIA
            st.markdown("### 📞 Indian Crisis Resources")
            
            st.markdown("""
            <div class="resource-card">
                <strong>🆘 Emergency Services</strong><br>
                <code style="background: var(--error); padding: 0.3rem 0.7rem; border-radius: 8px; color: white; font-weight: bold;">112</code> (All India Emergency)<br>
                <code style="background: var(--error); padding: 0.3rem 0.7rem; border-radius: 8px; color: white; font-weight: bold;">100</code> (Police)
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="resource-card">
                <strong>📱 iCall Psychosocial Helpline</strong><br>
                <code style="background: var(--primary); padding: 0.3rem 0.7rem; border-radius: 8px; color: white; font-weight: bold;">+91-9152987821</code><br>
                Mon-Sat, 10AM-8PM
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="resource-card">
                <strong>💬 Vandrevala Foundation</strong><br>
                <code style="background: var(--warning); padding: 0.3rem 0.7rem; border-radius: 8px; color: white; font-weight: bold;">1860-2662-345</code><br>
                <code style="background: var(--warning); padding: 0.3rem 0.7rem; border-radius: 8px; color: white; font-weight: bold;">1800-2333-330</code><br>
                24/7 Helpline
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="resource-card">
                <strong>🌐 KIRAN Mental Health</strong><br>
                <code style="background: var(--success); padding: 0.3rem 0.7rem; border-radius: 8px; color: white; font-weight: bold;">1800-599-0019</code><br>
                24/7 Helpline
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="resource-card">
                <strong>🏥 COOJ Mental Health</strong><br>
                <code style="background: var(--accent); padding: 0.3rem 0.7rem; border-radius: 8px; color: white; font-weight: bold;">+91-9822522522</code><br>
                Goa-based, 1PM-7PM
            </div>
            """, unsafe_allow_html=True)

    # Main Content Area
    st.markdown('<h1 class="main-header">MindCare AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Your intelligent mental health companion</p>', unsafe_allow_html=True)
    
    # API key warnings
    if not os.getenv('GOOGLE_API_KEY') and not os.getenv('GROQ_API_KEY'):
        st.warning("""
        🔑 **Setup Required**
        Add your API keys to the `.env` file to enable AI responses. 
        Get free API keys from:
        - [Google AI Studio](https://aistudio.google.com/)
        - [Groq Cloud](https://console.groq.com/)
        """)
    
    # Emergency banner for urgent keywords - UPDATED FOR INDIA
    urgent_keywords = ['suicide', 'kill myself', 'end it all', 'want to die', 'harm myself']
    show_emergency = False
    for message in st.session_state.conversation:
        if message['sender'] == 'user':
            if any(keyword in message['text'].lower() for keyword in urgent_keywords):
                show_emergency = True
                break
    
    if show_emergency:
        st.markdown("""
        <div class="emergency-banner">
            <h3>🚨 Immediate Support Available - India</h3>
            <p><strong>You are not alone - professional help is available 24/7:</strong></p>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-top: 1rem;">
                <div>• <strong>Emergency</strong>: 112 or 100</div>
                <div>• <strong>Vandrevala Foundation</strong>: 1860-2662-345</div>
                <div>• <strong>KIRAN Helpline</strong>: 1800-599-0019</div>
                <div>• <strong>iCall Helpline</strong>: +91-9152987821</div>
            </div>
            <p style="margin-top: 1rem; font-size: 0.9rem;"><strong>Remember:</strong> Your life is precious and there are people who want to help.</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Chat Container
    if not st.session_state.conversation:
        # Welcome message when no conversation
        st.markdown("""
        <div style="text-align: center; padding: 4rem; color: var(--text-secondary); background: rgba(26, 27, 46, 0.7); border-radius: 25px; border: 1px solid rgba(255, 255, 255, 0.1); backdrop-filter: blur(15px);">
            <h3 style="color: var(--text-primary); margin-bottom: 1.5rem; background: var(--gradient-primary); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">👋 Welcome to MindCare AI</h3>
            <p style="font-size: 1.2rem; margin-bottom: 2rem; opacity: 0.9;">I'm here to provide compassionate support and understanding in a safe, confidential space.</p>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; text-align: left; max-width: 600px; margin: 0 auto;">
                <div style="padding: 1.5rem; background: rgba(37, 38, 65, 0.6); border-radius: 15px; border: 1px solid rgba(255, 255, 255, 0.1);">
                    <strong style="color: var(--primary);">💬 Start with:</strong><br>
                    "I've been feeling..."
                </div>
                <div style="padding: 1.5rem; background: rgba(37, 38, 65, 0.6); border-radius: 15px; border: 1px solid rgba(255, 255, 255, 0.1);">
                    <strong style="color: var(--secondary);">🌧️ Share:</strong><br>
                    "I'm struggling with..."
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Chat messages
        chat_container = st.container()
        with chat_container:
            st.markdown('<div class="chat-container">', unsafe_allow_html=True)
            for message in st.session_state.conversation:
                if message['sender'] == 'user':
                    st.markdown(f"""
                    <div class="chat-message user-message">
                        <strong>You</strong><br>
                        {message['text']}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if 'mood' in message:
                        mood = message['mood']['primary_mood']
                        mood_colors = {
                            'depressed': '#EF4444',
                            'anxious': '#F59E0B',
                            'angry': '#EC4899',
                            'stressed': '#8B5CF6',
                            'happy': '#06D6A0',
                            'neutral': '#6B7280'
                        }
                        color = mood_colors.get(mood, '#6B7280')
                        st.markdown(f"""
                        <div class="mood-indicator" style="background: rgba{tuple(int(color.lstrip('#')[i:i+2], 16) for i in (0, 2, 4)) + (0.2,)}; color: {color}; border-color: {color}; margin-left: auto; margin-right: 0; width: fit-content;">
                            🎭 {mood.title()} • {message['mood']['confidence']:.0%} confidence
                        </div>
                        """, unsafe_allow_html=True)
                
                else:
                    st.markdown(f"""
                    <div class="chat-message ai-message">
                        <strong>MindCare</strong><br>
                        {message['text']}
                    </div>
                    """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Input Area
    st.markdown("### 💭 Share Your Thoughts")
    
    with st.form(key="message_form", clear_on_submit=True):
        user_input = st.text_area(
            "",
            height=120,
            placeholder="Express what you're feeling or thinking...\n\nExamples:\n• 'I've been feeling overwhelmed with work lately'\n• 'I'm really excited about a new opportunity!'\n• 'I've been struggling with sleep and motivation'",
            help="Share openly - this is a safe, confidential space.",
            key="user_input"
        )
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            submit_button = st.form_submit_button(
                "Send Message 🚀",
                use_container_width=True
            )
    
    if submit_button and user_input.strip():
        # Add user message to conversation
        mood_analysis = st.session_state.agent.detect_mood(user_input)
        st.session_state.conversation.append({
            'sender': 'user',
            'text': user_input,
            'mood': mood_analysis,
            'timestamp': datetime.now().isoformat()
        })
        
        # Generate and add AI response
        with st.spinner("🧠 MindCare is thinking..."):
            ai_response, _ = st.session_state.agent.generate_response(
                user_input, 
                st.session_state.conversation
            )
            
            st.session_state.conversation.append({
                'sender': 'ai',
                'text': ai_response,
                'timestamp': datetime.now().isoformat()
            })
        
        st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: var(--text-secondary); font-size: 0.9rem; padding: 2rem;">
        <p><strong>Important Notice</strong>: MindCare AI provides supportive listening and is not a substitute for professional mental health care.</p>
        <p>For clinical diagnoses and emergencies, please contact licensed professionals in India.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()