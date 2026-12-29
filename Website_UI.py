import pickle
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent


# --- Page Configuration ---
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_model_and_vectorizer():
    """Load the saved model and vectorizer once, not on every rerun."""
    with open(BASE_DIR / "fake_news_model.sav", "rb") as model_file:
        model = pickle.load(model_file)
    with open(BASE_DIR / "vectorizer.sav", "rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)
    return model, vectorizer


# --- Load Model and Vectorizer ---
try:
    model, vectorizer = load_model_and_vectorizer()
except FileNotFoundError:
    st.error("❌ Model or vectorizer file not found. Make sure .sav files are in the correct folder.")
    st.stop()
except Exception:
    st.error("❌ The model files could not be loaded. They may be corrupt or saved with a different library version.")
    st.stop()

# --- Sidebar ---
st.sidebar.title("📰 About")
st.sidebar.info(
    """
    This Fake News Detection app predicts whether a news title is **Real** or **Fake**.

    - Built with Python, Streamlit, and Machine Learning

    Enter one full news headline (at least three words, up to 500
    characters). The model was trained on headlines, so a full article
    or a single word will not give a reliable result.
    """
)

# --- Main Title ---
st.markdown("<h1 style='text-align: center; color: #2E86C1;'>📰 Fake News Detection System</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align: center;'>Enter a news title below and the model will predict if it is Real or Fake.</p>",
    unsafe_allow_html=True
)

# --- Input Area ---
news_title = st.text_area(
    "Enter News Title",
    height=150,
    placeholder="Paste a news headline here...",
    # The model was trained on headlines, not full articles, so keep
    # the input headline-sized instead of accepting a pasted article.
    max_chars=500,
)
word_count = len(news_title.split())
st.caption(f"{word_count} word{'s' if word_count != 1 else ''} entered. Headlines work best — the model was trained on news titles, not full articles.")

# --- Predict Button ---
if st.button("Predict"):
    cleaned_title = news_title.strip()
    if cleaned_title == "":
        st.warning("⚠️ Please enter a news title before predicting.")
    elif not any(character.isalpha() for character in cleaned_title):
        # Numbers or symbols alone contain no headline text to judge.
        st.warning("⚠️ Please enter a news headline using words, not only numbers or symbols.")
    elif len(cleaned_title.split()) < 3:
        # The model was trained on full headlines, so one or two
        # words give it almost nothing to judge.
        st.warning("⚠️ Please enter a full news headline (at least three words).")
    else:
        with st.spinner("Predicting..."):
            try:
                # Transform input and predict
                transformed_text = vectorizer.transform([cleaned_title])
                prediction = model.predict(transformed_text)

                # Display result
                if prediction[0] == 1:
                    st.success("✅ This is Real News")
                else:
                    st.error("❌ This is Fake News")

                # Show confidence when the model supports probabilities
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(transformed_text)[0]
                    classes = list(model.classes_)
                    if prediction[0] in classes:
                        confidence = probabilities[classes.index(prediction[0])]
                        st.caption(f"Model confidence: {confidence:.1%}")
            except Exception:
                st.error("Prediction failed. Please try a different news title.")

