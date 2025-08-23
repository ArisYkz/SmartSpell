"""
deploy.py
Streamlit web app to deploy the best text classification model (Pipeline).
"""

import os
import sys
import joblib
import streamlit as st

# ✅ Ensure project root is in sys.path for unpickling custom classes (e.g., TextCleaner)
sys.path.append(os.path.abspath("."))

# Paths
MODEL_DIR = "part2_text_classification/models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.joblib")

# ✅ Load the pipeline (vectorizer + classifier together)
if os.path.exists(BEST_MODEL_PATH):
    pipeline = joblib.load(BEST_MODEL_PATH)
    model_name = "Best Model (Pipeline)"
else:
    # Fallback: tuned Logistic Regression
    fallback_model = os.path.join(MODEL_DIR, "LogisticRegression_tuned.joblib")
    if os.path.exists(fallback_model):
        pipeline = joblib.load(fallback_model)
        model_name = "Logistic Regression (Tuned Pipeline)"
    else:
        raise FileNotFoundError("No deployable pipeline model found! Please run train.py or tune.py first.")

# ========================
# Streamlit UI
# ========================

st.title("📝 Text Classification Demo")
st.write(f"Using **{model_name}** for prediction.")

user_input = st.text_area("Enter text to classify:", height=150)

if st.button("Predict"):
    clean_text = user_input.strip()

    if not clean_text:
        st.warning("⚠️ Please enter some text.")
    else:
        # ✅ Pass raw text directly to pipeline
        try:
            prediction = pipeline.predict([clean_text])[0]

            if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
                probs = pipeline.predict_proba([clean_text])[0]
                confidence = max(probs)
                st.success(f"Prediction: **{prediction}** (Confidence: {confidence:.2f})")
            else:
                st.success(f"Prediction: **{prediction}**")
        except Exception as e:
            st.error(f"⚠️ Error during prediction: {e}")
