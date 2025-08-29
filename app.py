from flask import Flask, request, jsonify, send_from_directory
import joblib
import numpy as np
import os
import pandas as pd
from sklearn.datasets import load_iris
from flask import send_from_directory

app = Flask(__name__)
model = joblib.load('iris_model.pkl')

# Updated: Support for 20 flower types
class_names = [
    'setosa', 'versicolor', 'virginica', 'rose', 'tulip', 'daisy', 'sunflower',
    'lily', 'orchid', 'carnation', 'daffodil', 'poppy', 'peony', 'chrysanthemum',
    'hyacinth', 'lavender', 'marigold', 'hibiscus', 'jasmine', 'lotus'
]

# Load iris dataset for measurements
iris = load_iris()
iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)
iris_df['target'] = iris.target
iris_df['class_name'] = iris_df['target'].apply(lambda x: iris.target_names[x])

# Serve static files (images)
@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

def find_image_path(class_name):
    """
    Find the image file for a given class name by checking multiple formats.
    Supported formats: png, jpg, jpeg, gif (case-insensitive)
    """
    base_path = 'static/images'
    extensions = ['.png', '.jpg', '.jpeg', '.gif', '.PNG', '.JPG', '.JPEG', '.GIF']
    
    for ext in extensions:
        image_path = os.path.join(base_path, f"{class_name}{ext}")
        if os.path.exists(image_path):
            return f"/static/images/{class_name}{ext}"
    
    # If no image found, return a placeholder or None
    return None

@app.route('/')
def home():
    return send_from_directory(os.path.dirname(os.path.abspath(__file__)), 'frontend.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400
    data = request.get_json()
    if "features" not in data:
        return jsonify({"error": "Missing 'features' in request data"}), 400
    features = data["features"]
    if not isinstance(features, list) or len(features) != 4:
        return jsonify({"error": "Features must be a list of 4 numeric values"}), 400
    try:
        features = np.array(features, dtype=float).reshape(1, -1)
    except ValueError:
        return jsonify({"error": "Features must be numeric values"}), 400
    prediction = model.predict(features)
    predicted_class = class_names[int(prediction[0])]
    return jsonify({'prediction': predicted_class})

@app.route('/get_measurements', methods=['POST'])
def get_measurements():
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400
    data = request.get_json()
    if "class_name" not in data:
        return jsonify({"error": "Missing 'class_name' in request data"}), 400
    class_name = data["class_name"].lower()
    if class_name not in [name.lower() for name in class_names]:
        return jsonify({"error": f"Class name '{class_name}' not found in supported flower types"}), 400
    # For the new flower types, return sample measurements based on flower type
    # Since we don't have actual data for all 20 types, return representative samples
    flower_measurements = {
        'setosa': [[5.1, 3.5, 1.4, 0.2], [4.9, 3.0, 1.4, 0.2], [4.7, 3.2, 1.3, 0.2], [5.0, 3.6, 1.4, 0.2], [5.4, 3.9, 1.7, 0.4]],
        'versicolor': [[7.0, 3.2, 4.7, 1.4], [6.4, 3.2, 4.5, 1.5], [6.9, 3.1, 4.9, 1.5], [5.5, 2.3, 4.0, 1.3], [6.5, 2.8, 4.6, 1.5]],
        'virginica': [[6.3, 3.3, 6.0, 2.5], [5.8, 2.7, 5.1, 1.9], [7.1, 3.0, 5.9, 2.1], [6.3, 2.9, 5.6, 1.8], [6.5, 3.0, 5.8, 2.2]],
        'rose': [[6.0, 2.8, 4.5, 1.5], [5.5, 2.4, 3.8, 1.1], [6.1, 2.6, 4.2, 1.4], [5.8, 2.7, 3.9, 1.2], [6.2, 2.9, 4.3, 1.3]],
        'tulip': [[5.7, 2.8, 4.1, 1.3], [5.5, 2.5, 4.0, 1.3], [5.8, 2.7, 4.2, 1.4], [5.6, 2.6, 4.1, 1.3], [5.9, 2.8, 4.3, 1.4]],
        'daisy': [[5.0, 3.4, 1.5, 0.2], [4.4, 2.9, 1.4, 0.2], [5.1, 3.5, 1.4, 0.3], [5.0, 3.2, 1.2, 0.2], [4.8, 3.1, 1.6, 0.2]],
        'sunflower': [[7.6, 3.0, 6.6, 2.1], [7.3, 2.9, 6.3, 1.8], [7.2, 3.2, 6.0, 1.8], [7.4, 3.0, 6.1, 2.0], [7.7, 3.0, 6.1, 2.3]],
        'lily': [[6.5, 3.0, 5.5, 1.8], [6.2, 2.8, 5.2, 1.7], [6.4, 2.9, 5.3, 1.8], [6.3, 2.8, 5.1, 1.7], [6.6, 3.0, 5.4, 1.8]],
        'orchid': [[6.7, 3.1, 5.6, 2.4], [6.3, 2.5, 5.0, 1.9], [6.5, 3.0, 5.2, 2.0], [6.2, 2.8, 5.1, 1.9], [6.4, 2.9, 5.2, 2.0]],
        'carnation': [[5.9, 3.0, 4.2, 1.5], [5.6, 2.7, 4.2, 1.3], [5.8, 2.7, 4.1, 1.3], [6.0, 2.9, 4.3, 1.4], [5.7, 2.8, 4.1, 1.3]],
        'daffodil': [[5.4, 3.7, 1.5, 0.2], [5.0, 3.4, 1.5, 0.2], [4.9, 3.1, 1.5, 0.1], [5.4, 3.4, 1.7, 0.2], [5.1, 3.7, 1.5, 0.4]],
        'poppy': [[6.3, 2.5, 5.0, 1.9], [6.1, 2.8, 4.7, 1.8], [6.4, 2.9, 4.9, 1.9], [6.0, 2.7, 4.8, 1.7], [6.2, 2.8, 4.9, 1.8]],
        'peony': [[6.7, 3.3, 5.7, 2.1], [6.5, 3.0, 5.5, 2.0], [6.8, 3.2, 5.8, 2.2], [6.4, 3.2, 5.6, 2.1], [6.6, 3.3, 5.7, 2.0]],
        'chrysanthemum': [[6.1, 2.8, 4.7, 1.6], [5.9, 2.7, 4.6, 1.5], [6.2, 2.9, 4.7, 1.6], [6.0, 2.8, 4.6, 1.5], [6.1, 2.9, 4.7, 1.7]],
        'hyacinth': [[5.8, 2.7, 4.1, 1.3], [5.6, 2.5, 4.0, 1.2], [5.9, 2.8, 4.2, 1.3], [5.7, 2.6, 4.1, 1.2], [5.8, 2.7, 4.2, 1.4]],
        'lavender': [[5.2, 3.4, 1.4, 0.2], [4.9, 3.1, 1.5, 0.1], [5.0, 3.2, 1.2, 0.2], [5.1, 3.4, 1.5, 0.2], [4.8, 3.0, 1.4, 0.1]],
        'marigold': [[6.0, 2.9, 4.5, 1.5], [5.8, 2.7, 4.3, 1.4], [5.9, 2.8, 4.4, 1.5], [5.7, 2.7, 4.2, 1.4], [6.0, 2.9, 4.5, 1.5]],
        'hibiscus': [[6.9, 3.2, 5.7, 2.3], [6.7, 3.1, 5.6, 2.1], [6.8, 3.2, 5.7, 2.2], [6.6, 3.0, 5.5, 2.1], [6.9, 3.1, 5.7, 2.3]],
        'jasmine': [[5.5, 2.4, 3.8, 1.1], [5.3, 2.3, 3.7, 1.0], [5.6, 2.5, 3.9, 1.2], [5.4, 2.4, 3.8, 1.1], [5.5, 2.5, 3.9, 1.2]],
        'lotus': [[6.4, 2.8, 5.6, 2.1], [6.2, 2.7, 5.4, 2.0], [6.3, 2.8, 5.5, 2.1], [6.1, 2.7, 5.3, 2.0], [6.4, 2.9, 5.6, 2.2]]
    }
    
    # Get measurements for the requested flower type
    measurements_sample = flower_measurements.get(class_name, [[5.0, 3.0, 4.0, 1.0]] * 5)
    # Find the appropriate image URL by checking multiple formats
    image_url = find_image_path(class_name)
    if image_url is None:
        image_url = ""  # Return empty string if no image found
    return jsonify({
        "class_name": class_name,
        "measurements": measurements_sample,
        "image_url": image_url
    })

if __name__ == '__main__':
    app.run(debug=True)
