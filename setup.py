#!/usr/bin/env python3
"""
setup.py
Automated setup script for the complete NLP System (Part 1 + Part 2)
Run this script to set up everything needed for both spell checker and text classification.
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔧 {description}...")
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ {description} completed successfully!")
            return True
        else:
            print(f"❌ {description} failed!")
            print(f"Error: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ {description} failed with exception: {e}")
        return False


def setup_part1_corpus():
    """Create a basic corpus for Part 1 spell checker if it doesn't exist."""
    corpus_path = Path("data/corpus.txt")
    
    # Create data directory if it doesn't exist
    corpus_path.parent.mkdir(exist_ok=True)
    
    if corpus_path.exists() and corpus_path.stat().st_size > 0:
        print("✅ Part 1 corpus already exists")
        return True
    
    print("🔧 Creating basic corpus for Part 1 spell checker...")
    
    # Create a basic English corpus for spell checking
    basic_corpus = """
    the quick brown fox jumps over the lazy dog
    artificial intelligence machine learning natural language processing
    computer science data analysis text classification spell checking
    python programming software development web application
    neural networks deep learning algorithm optimization
    database management system user interface design
    information retrieval search engine recommendation system
    statistical analysis probability distribution hypothesis testing
    linear algebra calculus discrete mathematics
    object oriented programming functional programming
    version control git repository collaboration
    testing debugging error handling exception management
    performance optimization memory management
    security authentication authorization encryption
    network communication protocol client server architecture
    """
    
    try:
        with open(corpus_path, 'w', encoding='utf-8') as f:
            f.write(basic_corpus.strip())
        print("✅ Part 1 corpus created successfully!")
        return True
    except Exception as e:
        print(f"❌ Failed to create Part 1 corpus: {e}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor}.{version.micro} is not compatible")
        print("Please upgrade to Python 3.8 or higher")
        return False


def main():
    """Main setup function."""
    print("🚀 Complete NLP System Setup (Part 1 + Part 2)")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Install Python packages
    if not run_command("pip install -r requirements.txt", "Installing Python packages"):
        print("💡 Tip: Try using 'pip3' instead of 'pip' if you have multiple Python versions")
        return False
    
    # Download NLTK data
    nltk_command = 'python -c "import nltk; nltk.download(\'stopwords\'); nltk.download(\'wordnet\')"'
    if not run_command(nltk_command, "Downloading NLTK data"):
        return False
    
    # Setup Part 1 (Spell Checker)
    print("\n🔤 Setting up Part 1: Spell Checker")
    print("-" * 30)
    if not setup_part1_corpus():
        return False
    
    # Generate dictionary for Part 1
    if not run_command("python -m part1_spellcheck.corpus_loader", "Generating spell checker dictionary"):
        print("⚠️ Warning: Could not generate Part 1 dictionary")
    
    # Setup Part 2 (Text Classification)
    print("\n📄 Setting up Part 2: Text Classification")
    print("-" * 30)
    
    # Register models
    if os.path.exists("register_models.py"):
        if not run_command("python register_models.py", "Registering existing models"):
            return False
    else:
        print("⚠️ register_models.py not found - you may need to train models first")
    
    # Check if models exist
    models_dir = Path("part2_text_classification/models")
    if models_dir.exists() and list(models_dir.glob("*.joblib")):
        print("✅ Pre-trained models found!")
    else:
        print("⚠️ No pre-trained models found")
        print("💡 You can train models by running: python -m part2_text_classification.train")
    
    print("\n🎉 Setup completed successfully!")
    print("\n🔤 Part 1 - Spell Checker:")
    print("   GUI: python -m part1_spellcheck.gui")
    print("   API: python -m part1_spellcheck.api (then visit http://localhost:5000)")
    
    print("\n📄 Part 2 - Text Classification:")
    print("   Web App: python part2_text_classification/app.py")
    print("   Then open: http://localhost:5000")
    
    return True


if __name__ == "__main__":
    success = main()
    if not success:
        print("\n❌ Setup failed! Please check the errors above.")
        sys.exit(1)
    else:
        print("\n✅ Ready to use!")
        sys.exit(0)