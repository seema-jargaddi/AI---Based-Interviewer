import streamlit as st
import pandas as pd
import pyttsx3
import speech_recognition as sr
from sentence_transformers import SentenceTransformer, util

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("VoiceInterviewerdata/questions.csv")

# -----------------------------
# Initialize AI speech engine
# -----------------------------
engine = pyttsx3.init()

def ask_question(question):
    """AI speaks the question"""
    engine.say(question)
    engine.runAndWait()

def listen_answer():
    """Capture user voice and convert to text"""
    r = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("🎤 Please answer now...")
        audio = r.listen(source)
    try:
        text = r.recognize_google(audio)
        st.success("✅ Your answer captured!")
        return text
    except:
        st.error("⚠️ Could not understand audio")
        return ""

# -----------------------------
# Load semantic model
# -----------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')

def evaluate_answer(candidate_text, expected_keywords, example_answer=""):
    """Evaluate answer based on keywords and semantic similarity"""
    # Keyword matching
    keyword_score = sum(1 for kw in expected_keywords.split(',') if kw.strip().lower() in candidate_text.lower())
    
    # Semantic similarity
    similarity = 0
    if example_answer:
        candidate_emb = model.encode(candidate_text, convert_to_tensor=True)
        example_emb = model.encode(example_answer, convert_to_tensor=True)
        similarity = util.pytorch_cos_sim(candidate_emb, example_emb).item()
    
    # Combine keyword and semantic scores
    score = 0.5*keyword_score + 0.5*similarity*5
    return round(score, 2)

# -----------------------------
# Streamlit web page
# -----------------------------
st.title("🎤 Voice-Based Intelligent Interviewer")

question_type = st.selectbox("Select Interview Type", ["HR", "Technical"])

if st.button("Ask Question"):
    # Random question based on type
    q_row = df[df['question_type']==question_type].sample(1).iloc[0]
    ask_question(q_row['question'])
    answer = listen_answer()
    score = evaluate_answer(answer, q_row['expected_keywords'], q_row['example_answer'])
    
    st.subheader("💬 AI Question:")
    st.write(q_row['question'])
    st.subheader("📝 Your Answer:")
    st.write(answer)
    st.subheader("🏆 Score:")
    st.write(score, "/5")