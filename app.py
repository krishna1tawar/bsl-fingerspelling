from flask import Flask, request, render_template
import os
import numpy as np
import tensorflow as tf
from PIL import Image

app = Flask(__name__)
model = tf.keras.models.load_model('model/bsl_fingerspelling_model.h5')

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

class_labels = [chr(i) for i in range(65, 91)]  # A-Z

def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((64, 64))
    image_array = np.array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return "No file uploaded"

    file = request.files['image']
    if file.filename == '':
        return "No file selected"

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    img = preprocess_image(filepath)
    predictions = model.predict(img)
    predicted_class = class_labels[np.argmax(predictions)]

    return render_template('result.html', image_url=filepath, prediction=predicted_class)

if __name__ == '__main__':
    app.run(debug=True)