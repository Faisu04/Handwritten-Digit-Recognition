from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import os, io, base64
import cv2

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'

# Load trained model
model = tf.keras.models.load_model('mnist_cnn_highacc.h5')

# Preprocess single digit
def preprocess_digit(img):
    img = ImageOps.invert(img) if np.mean(img) > 127 else img
    img = img.resize((28,28))
    img = np.array(img)/255.0
    img = img.reshape(28,28,1)
    return img

# Segment multi-digit image
def segment_digits(image):
    # Convert to grayscale if not already
    img = np.array(image.convert('L'))
    _, thresh = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    digits = []
    for cnt in sorted(contours, key=lambda c: cv2.boundingRect(c)[0]):  # Left to right
        x,y,w,h = cv2.boundingRect(cnt)
        digit_img = thresh[y:y+h, x:x+w]
        digit_img = cv2.resize(digit_img, (28,28))
        digit_img = digit_img/255.0
        digit_img = digit_img.reshape(28,28,1)
        digits.append(digit_img)
    return digits

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.form.get('canvasImage')
    if data:
        # Canvas base64
        image_data = base64.b64decode(data.split(',')[1])
        image = Image.open(io.BytesIO(image_data)).convert('L')
    else:
        # File upload
        file = request.files.get('file')
        if not file:
            return jsonify({'error': 'No image provided'})
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        image = Image.open(filepath).convert('L')

    # Segment digits
    digits = segment_digits(image)
    if not digits:
        return jsonify({'error': 'No digits found'})

    # Predict each digit
    predictions = [str(np.argmax(model.predict(d.reshape(1,28,28,1)))) for d in digits]
    number = ''.join(predictions)
    return jsonify({'prediction': number})

if __name__ == '__main__':
    os.makedirs('uploads', exist_ok=True)
    app.run(debug=True)
