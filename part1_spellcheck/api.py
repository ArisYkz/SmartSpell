"""
api.py
Flask API for spell checker system with strategy selection.
"""

from flask import Flask, request, jsonify
from part1_spellcheck.strategies import STRATEGIES
from part1_spellcheck.corpus_loader import load_dictionary, load_corpus
from part1_spellcheck.ngram_model import BigramModel

app = Flask(__name__)

# ✅ Load real dictionary & bigram model
freq_dict = load_dictionary("data/dictionary.pkl")
tokens = load_corpus("data/corpus.txt")
bigram = BigramModel(tokens)


@app.route("/spellcheck", methods=["POST"])
def spellcheck():
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field"}), 400

    text = data["text"].strip()
    strategy_name = data.get("strategy", "Hybrid")
    if strategy_name not in STRATEGIES:
        return jsonify({"error": f"Invalid strategy. Choose from {list(STRATEGIES.keys())}"}), 400

    # Initialize chosen strategy
    strategy = STRATEGIES[strategy_name](freq_dict, bigram)

    words = text.split()
    response = []
    for i, word in enumerate(words):
        if word.lower() not in freq_dict:
            prev_word = words[i - 1].lower() if i > 0 else None
            suggestions = strategy.suggest(word.lower(), prev_word, top_k=5)
            response.append({
                "word": word,
                "correct": False,
                "suggestions": [{"candidate": s[0], "score": s[1]} for s in suggestions]
            })
        else:
            response.append({"word": word, "correct": True, "suggestions": []})

    return jsonify({
        "text": text,
        "strategy": strategy_name,
        "results": response
    })


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Spell Checker API running",
        "available_strategies": list(STRATEGIES.keys())
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
