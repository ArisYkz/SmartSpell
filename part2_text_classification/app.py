"""
app.py
Flask web application for multi-classifier text classification.
Provides dropdown selection between different classifiers and Best Model option.
"""

from flask import Flask, render_template, request, jsonify, redirect, url_for
import os
import sys
import traceback
from typing import Dict, Any, List
import json

# Add project root to path
sys.path.append(os.path.abspath("."))

from part2_text_classification.repository import ModelRepository
from part2_text_classification.context import ClassificationContext

app = Flask(__name__)
app.secret_key = 'nlp_project_secret_key'

# Initialize repository and context
repo = ModelRepository()
context = ClassificationContext()

# Load available models - only LogisticRegression and SVM
available_models = {}
try:
    model_list = repo.list_models()
    allowed_strategies = ['LogisticRegression', 'SVM']
    
    for model in model_list:
        if model['file_exists'] and model['strategy_name'] in allowed_strategies:
            model_id = model['model_id']
            available_models[model_id] = {
                'strategy_name': model['strategy_name'],
                'model_type': model['model_type'],
                'supports_probability': model.get('supports_probability', False),
                'performance': {k: v for k, v in model.items() 
                             if k in ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']}
            }
except Exception as e:
    print(f"Warning: Could not load models from repository: {e}")

@app.route('/')
def index():
    """Main page with classifier selection and text input."""
    return render_template('index.html', 
                         available_models=available_models)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests."""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        model_choice = data.get('model')
        
        if not text:
            return jsonify({'error': 'Please enter some text to classify.'}), 400
        
        if not model_choice or model_choice not in available_models:
            return jsonify({'error': f'Please select a valid model.'}), 400
        
        # Load selected model
        model_info = available_models[model_choice]
        try:
            strategy = repo.load_model(model_info['strategy_name'], model_info['model_type'])
            model_name = model_choice
        except Exception as e:
            return jsonify({'error': f'Could not load model {model_choice}: {str(e)}'}), 500
        
        # Make prediction
        try:
            prediction = strategy.predict([text])[0]
            
            result = {
                'prediction': prediction,
                'model_used': model_name,
                'text': text
            }
            
            # Add probability if supported
            if model_info.get('supports_probability', False):
                try:
                    probabilities = strategy.predict_proba([text])[0]
                    confidence = max(probabilities)
                    
                    # Get class labels (assuming binary classification: ham/spam)
                    classes = ['ham', 'spam']
                    prob_dict = {classes[i]: float(probabilities[i]) for i in range(len(probabilities))}
                    
                    result.update({
                        'confidence': float(confidence),
                        'probabilities': prob_dict
                    })
                except Exception as e:
                    print(f"Error getting probabilities: {e}")
            
            return jsonify(result)
            
        except Exception as e:
            return jsonify({'error': f'Prediction failed: {str(e)}'}), 500
            
    except Exception as e:
        return jsonify({'error': f'Request processing failed: {str(e)}'}), 500

@app.route('/compare', methods=['POST'])
def compare_models():
    """Compare predictions from available models - DISABLED."""
    return jsonify({'error': 'Model comparison feature has been disabled.'}), 400

@app.route('/models')
def list_models():
    """API endpoint to list all available models."""
    try:
        models = repo.list_models()
        return jsonify({
            'models': models,
            'available_models': available_models
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/performance')
def model_performance():
    """Show model performance comparison page."""
    try:
        performance_data = repo.get_performance_summary()
        return render_template('performance.html', 
                             performance_data=performance_data.to_dict('records') if not performance_data.empty else [])
    except Exception as e:
        return render_template('performance.html', 
                             performance_data=[],
                             error=str(e))

@app.errorhandler(404)
def not_found(error):
    return render_template('error.html', 
                         error_code=404,
                         error_message="Page not found"), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('error.html',
                         error_code=500,
                         error_message="Internal server error"), 500

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    templates_dir = os.path.join(os.path.dirname(__file__), 'templates')
    if not os.path.exists(templates_dir):
        os.makedirs(templates_dir)
        print(f"Created templates directory: {templates_dir}")
        print("Please create HTML templates in the templates directory.")
    
    print("Available models:")
    for model_id, info in available_models.items():
        print(f"  - {model_id}: {info['strategy_name']} ({info['model_type']})")
    
    print("\nStarting Flask application...")
    print("Visit http://localhost:5000 to use the classifier")
    
    app.run(debug=True, host='0.0.0.0', port=5000)