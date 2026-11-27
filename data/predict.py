
import streamlit as st
import joblib
from pathlib import Path

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
model = joblib.load(BASE_DIR / "model.pkl")
vectorizer = joblib.load(BASE_DIR / "vectorizer.pkl")

# Page configuration
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #10172a, #202044);
    color: white;
}

h1, h2, h3, p, label {
    color: white !important;
}

.hero {
    text-align: center;
    padding: 35px 10px;
}

.hero h1 {
    font-size: 42px;
    font-weight: 800;
    color: #c4b5fd !important;
}

.hero p {
    font-size: 17px;
    color: #cbd5e1 !important;
}

.info-card {
    background: #252b45;
    padding: 22px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #41476a;
}

.result {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    margin-top: 20px;
}

.fake {
    background: #542b3b;
    border: 1px solid #fb7185;
    color: #fecdd3;
}

.real {
    background: #164e40;
    border: 1px solid #34d399;
    color: #a7f3d0;
}

.stButton button {
    background: #8b5cf6;
    color: white;
    border-radius: 10px;
    border: none;
    width: 100%;
    height: 48px;
    font-size: 18px;
    font-weight: bold;
}

.stButton button:hover {
    background: #7c3aed;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("📰 NewsGuard AI")
    st.write("---")
    st.subheader("About Project")
    st.write(
        "An AI-based Machine Learning system "
        "that predicts whether a news article "
        "is Fake or Real."
    )

    st.write("---")
    st.subheader("Technologies Used")
    st.write("🐍 Python")
    st.write("🤖 Machine Learning")
    st.write("📊 Scikit-learn")
    st.write("🌐 Streamlit")
    st.write("🧠 TF-IDF Vectorizer")

    st.write("---")
    st.caption("Fake News Detection System | 2026")

# Main heading
st.markdown("""
<div class="hero">
    <h1>📰 NewsGuard AI</h1>
    <p>Smart Fake News Detection Using Machine Learning</p>
    <p>Check whether a news article is Fake or Real.</p>
</div>
""", unsafe_allow_html=True)

# Information cards
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h3>🤖 AI Powered</h3>
        <p>Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>⚡ Fast Results</h3>
        <p>Instant Prediction</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h3>🎯 Smart Analysis</h3>
        <p>Fake / Real Classification</p>
    </div>
    """, unsafe_allow_html=True)

st.write("")
st.write("")

# News input
st.subheader("🔍 Analyse Your News")

news = st.text_area(
    "Paste your news article below:",
    height=180,
    placeholder="Enter or paste your news article here..."
)

# Prediction


# Prediction
if st.button("🚀 Check News"):

    if news.strip() == "":
        st.warning("Please enter a news article first.")

    else:
        # Convert text into numerical features
        vectorized_text = vectorizer.transform([news])

        # Predict news
        prediction = model.predict(vectorized_text)[0]

        # Display result
        if prediction == 0:
            st.error("🚨 This News is FAKE")
        elif prediction == 1:
            st.success("✅ This News is REAL")

        # Prediction confidence
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(vectorized_text)[0]
            confidence = max(probabilities) * 100

            st.subheader("📊 Prediction Confidence")
            st.progress(int(confidence))
            st.write(f"Confidence: {confidence:.2f}%")


