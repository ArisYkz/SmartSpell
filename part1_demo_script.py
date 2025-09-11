"""
part1_demo_script.py
Demo script to showcase Part 1 spell checker functionality.
Run this to generate evaluation scenarios for screenshots.
"""

import sys
import os
sys.path.append(os.path.abspath("."))

from part1_spellcheck.spell_checker import SpellChecker
from part1_spellcheck.strategies import STRATEGIES
from part1_spellcheck.corpus_loader import load_dictionary, load_corpus
from part1_spellcheck.ngram_model import BigramModel

def demo_spell_checker():
    """Demonstrate spell checker functionality with examples for screenshots."""
    
    print("🚀 Part 1 Spell Checker Demo")
    print("=" * 50)
    
    try:
        # Load dictionary and corpus
        print("📖 Loading dictionary and corpus...")
        freq_dict = load_dictionary("data/dictionary.pkl")
        tokens = load_corpus("data/corpus.txt") 
        bigram = BigramModel(tokens)
        
        print(f"✅ Dictionary loaded: {len(freq_dict)} words")
        print(f"✅ Corpus loaded: {len(tokens)} tokens")
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        print("📝 Using mock data for demo...")
        
        # Create mock data for demo
        freq_dict = {
            'the': 1000, 'cat': 50, 'dog': 45, 'run': 30, 'fast': 25,
            'giraffe': 10, 'elephant': 8, 'animal': 20, 'jump': 15,
            'over': 35, 'under': 20, 'bridge': 12, 'water': 18
        }
        tokens = ['the', 'cat', 'run', 'fast', 'the', 'dog', 'jump', 'over', 'the', 'giraffe']
        bigram = BigramModel(tokens)
    
    # Initialize spell checker
    spellchecker = SpellChecker(freq_dict, bigram)
    
    # Demo scenarios for screenshots
    demo_scenarios = [
        {
            "name": "Basic Error Detection",
            "text": "The girafee run fast",
            "description": "Shows red highlighting of misspelled word 'girafee'"
        },
        {
            "name": "Multiple Errors", 
            "text": "The elefant jumpd ovr the bridg",
            "description": "Multiple misspelled words: elefant, jumpd, ovr, bridg"
        },
        {
            "name": "Context-Aware Suggestions",
            "text": "The cat is runing fast",
            "description": "Context helps suggest 'running' over other candidates"
        }
    ]
    
    print("\n📸 Demo Scenarios for Screenshots:")
    print("=" * 50)
    
    for i, scenario in enumerate(demo_scenarios, 1):
        print(f"\n{i}. {scenario['name']}")
        print(f"   Input: '{scenario['text']}'")
        print(f"   Purpose: {scenario['description']}")
        
        # Check each word
        results = spellchecker.check_text(scenario['text'])
        misspelled_words = []
        
        for j, (word, is_correct) in enumerate(results):
            if not is_correct:
                misspelled_words.append(word)
                prev_word = results[j-1][0] if j > 0 else None
                suggestions = spellchecker.suggest(word, prev_word, top_k=5)
                
                print(f"   ❌ '{word}' -> Suggestions: {[s[0] for s in suggestions[:3]]}")
        
        if not misspelled_words:
            print("   ✅ All words correct!")
    
    print("\n🎯 Strategy Comparison Demo:")
    print("=" * 50)
    
    test_word = "girafee"
    prev_word = "the"
    
    for strategy_name, strategy_class in STRATEGIES.items():
        strategy = strategy_class(freq_dict, bigram)
        suggestions = strategy.suggest(test_word, prev_word, top_k=3)
        
        print(f"\n📊 {strategy_name} Strategy:")
        print(f"   Word: '{test_word}' (previous: '{prev_word}')")
        
        if suggestions:
            for rank, (candidate, score) in enumerate(suggestions, 1):
                print(f"   {rank}. {candidate} (score: {score:.4f})")
        else:
            print("   No suggestions found")
    
    print("\n📋 Dictionary Search Demo:")
    print("=" * 50)
    
    search_terms = ["giraffe", "girafee", "elephant", "xyz123"]
    
    for term in search_terms:
        if term in freq_dict:
            freq = freq_dict[term]
            print(f"✅ '{term}' found (frequency: {freq})")
        else:
            print(f"❌ '{term}' NOT found in dictionary")
    
    print("\n🎨 GUI Features to Screenshot:")
    print("=" * 50)
    print("1. 📝 Text Editor with Error Highlighting")
    print("   - Type: 'The girafee run fast'")
    print("   - Click 'Check Spelling'")
    print("   - 'girafee' should appear in red")
    
    print("\n2. 💡 Suggestion List")
    print("   - Click on red 'girafee' word")
    print("   - Suggestions should appear in right panel:")
    print("     • giraffe")
    print("     • giraff") 
    print("     • graffiti")
    
    print("\n3. 🔍 Dictionary Search")
    print("   - Type 'giraffe' in search box")
    print("   - Should show: 'giraffe' found (freq X)")
    print("   - Type 'xyz123' in search box")
    print("   - Should show: 'xyz123' NOT found")
    
    print("\n4. 📚 Corpus Word List")
    print("   - Right panel shows partial word list")
    print("   - Demonstrates dictionary contents")
    
    print("\n5. ⚙️ Strategy Dropdown")
    print("   - Switch between: Edit Distance, Bigram, Hybrid")
    print("   - Show different suggestion rankings")
    
    print("\n📸 Screenshot Checklist:")
    print("=" * 30)
    print("□ Main GUI with all panels visible")
    print("□ Text with red error highlighting")
    print("□ Suggestion list populated")
    print("□ Dictionary search results")
    print("□ Strategy dropdown selection")
    print("□ Corpus word list display")
    
    print("\n🚀 To run GUI for screenshots:")
    print("python part1_spellcheck/gui.py")

if __name__ == "__main__":
    demo_spell_checker()