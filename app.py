from flask import Flask, request, jsonify, render_template
import os
import pickle
import numpy as np
import sys
# Add src to path for importing data_processing
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from data_processing import extract_features

app = Flask(__name__, template_folder='app/templates', static_folder='app/static')

# Load the trained model and scaler
model_path = os.path.join(os.path.dirname(__file__), 'models', 'rf_fatigue_model.pkl')
scaler_path = os.path.join(os.path.dirname(__file__), 'models', 'scaler.pkl')

if os.path.exists(model_path) and os.path.exists(scaler_path):
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    print("Model and scaler loaded successfully.")
else:
    model = None
    scaler = None
    print("Warning: Model or scaler not found. Please train the model first.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({'error': 'Model not loaded.'}), 500

    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided.'}), 400

    audio_file = request.files['audio']
    if audio_file.filename == '':
        return jsonify({'error': 'No selected file.'}), 400

    # Save temporary audio file
    temp_path = os.path.join(os.path.dirname(__file__), 'temp_audio.wav')
    audio_file.save(temp_path)

    try:
        # Extract features
        features = extract_features(temp_path)
        if features is None:
            return jsonify({'error': 'Failed to extract features from audio.'}), 400

        # Scale features
        features_scaled = scaler.transform(features.reshape(1, -1))

        # Predict
        prediction_num = model.predict(features_scaled)[0]
        
        # 0 = not_fatigued, 1 = fatigued
        classes = {0: "Not Fatigued", 1: "Fatigued"}
        result = classes.get(prediction_num, "Unknown")
        
        return jsonify({'prediction': result})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        # Clean up temporary file
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.route('/shutdown', methods=['POST'])
def shutdown():
    import os
    # Exits the Application completely.
    # Note: Werkzeug shutdown function is deprecated in newer versions, os._exit forcefully shuts it down.
    os._exit(0)
    return jsonify({'status': 'shutting down'})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
