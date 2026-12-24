
# Local development API, REUSED from Noob Dev MP3.
# Changed for this assessment: loads the portable .keras model instead of a pickle
# (unpickling can run arbitrary code), and debug / public binding are off by default.
# The cloud deployment does NOT use this file - see app/ and deploy/.
import os
import io
import numpy as np
from flask import Flask, request, jsonify
from PIL import Image
import tensorflow as tf

app = Flask(__name__)

MODEL_PATH = os.environ.get(
    'MODEL_PATH',
    os.path.join(os.path.dirname(__file__), '..', 'src', 'Notebook', 'best_cnn.keras'))

# Load the model
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Model loaded successfully from {MODEL_PATH}")
except FileNotFoundError:
    print(f"Error: {MODEL_PATH} not found.")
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
    app.run(debug=os.environ.get('FLASK_DEBUG') == '1',
            host=os.environ.get('HOST', '127.0.0.1'), port=5000)
