
import os
import io
import pickle
import numpy as np
from flask import Flask, request, jsonify
from PIL import Image
import tensorflow as tf

app = Flask(__name__)

# Define the filename for the pickled model
pickle_filename = 'cnn_model.pkl'

# Load the model
try:
    with open(pickle_filename, 'rb') as file:
        model = pickle.load(file)
    print(f"Model loaded successfully from {pickle_filename}")
except FileNotFoundError:
    print(f"Error: {pickle_filename} not found. Please ensure the model file is in the same directory.")
    model = None # Set model to None to handle errors later
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Assuming these were defined during training
CLASSES = ['bacterial_leaf_blight', 'bacterial_leaf_streak',
           'bacterial_panicle_blight', 'blast', 'brown_spot', 'dead_heart',
           'downy_mildew', 'hispa', 'normal', 'tungro']
IMG_SIZE = (224, 224)

@app.route('/')
def home():
    return 'Paddy Disease Classification API is running!'

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Server configuration issue.'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file:
        try:
            img = Image.open(io.BytesIO(file.read()))
            img = img.convert('RGB').resize(IMG_SIZE)
            x = np.expand_dims(np.asarray(img, dtype='float32') / 255.0, axis=0)

            prob = model.predict(x, verbose=0)[0]
            top_idx = int(np.argmax(prob))
            predicted_class = CLASSES[top_idx]
            confidence = float(prob[top_idx])

            response = {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'probabilities': {class_name: float(p) for class_name, p in zip(CLASSES, prob)}
            }
            return jsonify(response)
        except Exception as e:
            return jsonify({'error': f'Error processing image: {e}'}), 500

if __name__ == '__main__':
    # Use host='0.0.0.0' for external access, debug=True for development
    app.run(debug=True, host='0.0.0.0', port=5000)
