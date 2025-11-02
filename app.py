# ============================================
# app.py – Resume Classification Streamlit App
# ============================================

import streamlit as st
import joblib
import pandas as pd

# ===============================
# Page Configuration (must be 1st)
# ===============================
st.set_page_config(
    page_title="Resume Job Role Classifier 💼",
    page_icon="💼",
    layout="centered"
)

# ===============================
# Load Model & TF-IDF Vectorizer
# ===============================
@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load("resume_model.pkl")
        vectorizer = joblib.load("tfidf_vectorizer.pkl")
        return model, vectorizer
    except Exception as e:
        st.error(f"⚠️ Error loading model or vectorizer: {e}")
        st.stop()

model, vectorizer = load_artifacts()

# ===============================
# App Header
# ===============================
st.markdown("""
<div style='text-align:center;'>
    <h1 style='color:#0077b6;'>💼 Resume Job Role Classifier</h1>
    <p style='font-size:16px;'>Paste your resume text below and let AI predict the most suitable job role for you.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ===============================
# Input Area
# ===============================
resume_text = st.text_area(
    "📄 Paste Resume Text Here",
    height=200,
    placeholder="Example: Python, Machine Learning, SQL, Data Analysis..."
)

# ===============================
# Prediction Button
# ===============================
if st.button("🔍 Predict Job Role"):
    if resume_text.strip() == "":
        st.warning("⚠️ Please enter some text from a resume.")
    else:
        try:
            # Vectorize input
            resume_vec = vectorizer.transform([resume_text])
            prediction = model.predict(resume_vec)[0]

            st.success(f"🎯 **Predicted Job Role:** {prediction}")

            # Helpful suggestions
            st.markdown("---")
            st.markdown("""
            <div style='background-color:#e3f2fd; padding:12px; border-radius:10px;'>
                <b>💡 Tips to Improve Resume Classification:</b><br>
                • Include technical skills (e.g., Python, React, Power BI, AWS).<br>
                • Mention key tools, frameworks, and projects.<br>
                • Tailor your resume for specific job roles to improve accuracy.<br>
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"⚠️ Error making prediction: {e}")

# ===============================
# Footer
# ===============================
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:gray; font-size:13px;'>
Built using <b>Streamlit</b> & <b>Scikit-learn</b> — AI Resume Role Prediction App 💼
</div>
""", unsafe_allow_html=True)
