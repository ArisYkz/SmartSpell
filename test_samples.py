"""
test_samples.py
Quick test of the best trained pipeline model with sample messages.
"""

import joblib
import os

MODEL_PATH = "part2_text_classification/models/best_model.joblib"

# Load best pipeline
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("best_model.joblib not found! Run train.py or tune.py first.")

pipeline = joblib.load(MODEL_PATH)

# Test messages (mix of spam & ham)
test_messages = [
    "Free entry in a weekly competition!!!",       # spam
    "Win $1000 cash now!!!",                       # spam
    "URGENT! You have won a 1 week FREE holiday",  # spam
    "See you tomorrow at lunch",                   # ham
    "Are you coming to the party tonight?",        # ham
    "Ok I will call you later",                    # ham
    "Congratulations, claim your prize now!",      # spam
    "Hey, are we still on for the meeting?",       # ham
]

print("🔍 Testing best_model.joblib on sample messages:\n")
for msg in test_messages:
    pred = pipeline.predict([msg])[0]
    print(f"Message: {msg}\n → Prediction: {pred}\n")
