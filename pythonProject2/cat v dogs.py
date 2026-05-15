import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import cv2
from flask import Flask, request, render_template_string

# Settings
IMG_SIZE = (64, 64)  # Increased resolution from 32x32
MODEL_PATH = 'cat_dog_model.h5'

# ==============================
# MODEL MANAGEMENT (Train Once)
# ==============================
if os.path.exists(MODEL_PATH):
    print("--- Loading existing model ---")
    model = tf.keras.models.load_model(MODEL_PATH)
else:
    print("--- Training new model (this will only happen once) ---")
    # Using CIFAR-10 again here for the sake of a runnable script,
    # but with higher epochs and saving logic.
    # For Kaggle data, you'd use flow_from_directory()
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    train_filter = np.where((y_train == 3) | (y_train == 5))[0]
    x_train, y_train = x_train[train_filter] / 255.0, (y_train[train_filter] == 5).astype(int)

    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=(32, 32, 3)),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, epochs=10)  # More epochs for better accuracy
    model.save(MODEL_PATH)

# ==============================
# ENHANCED FLASK WEB APP
# ==============================
app = Flask(__name__)

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>VisionAI | Cat vs Dog</title>
    <style>
        body{ background:#0f172a; font-family:'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; display:flex; justify-content:center; align-items:center; height:100vh; margin:0; color:white; }
        .card{ background:#1e293b; padding:40px; border-radius:20px; text-align:center; width:450px; box-shadow:0 20px 50px rgba(0,0,0,0.5); border: 1px solid #334155; }
        .preview-box { width: 100%; height: 200px; border: 2px dashed #475569; border-radius: 10px; margin: 20px 0; display: flex; align-items: center; justify-content: center; overflow: hidden; }
        #preview { max-width: 100%; max-height: 100%; display: none; transition: transform 0.3s; }
        #preview:hover { transform: scale(1.05); }
        input[type="file"] { display: none; }
        .custom-file-upload { background: #334155; border: 1px solid #475569; padding: 10px 20px; border-radius: 8px; cursor: pointer; display: inline-block; margin-bottom: 20px; transition: 0.3s; }
        .custom-file-upload:hover { background: #475569; }
        button{ background:linear-gradient(135deg, #3b82f6, #2563eb); border:none; padding:15px 30px; border-radius:10px; color:white; font-size:18px; font-weight:bold; cursor:pointer; width: 100%; box-shadow: 0 4px 15px rgba(37, 99, 235, 0.4); }
        .result{ margin-top:25px; padding: 15px; border-radius: 10px; background: rgba(16, 185, 129, 0.1); border: 1px solid #10b981; font-size:20px; color: #34d399; animation: fadeIn 0.5s; }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
    </style>
</head>
<body>
    <div class="card">
        <h1 style="margin-top:0;">🔍 VisionAI</h1>
        <p style="color: #94a3b8;">Upload a photo to identify the pet</p>

        <form method="POST" enctype="multipart/form-data" id="uploadForm">
            <label class="custom-file-upload">
                <input type="file" name="image" id="imageInput" accept="image/*" required>
                Choose Image
            </label>
            <div class="preview-box">
                <span id="placeholderText" style="color: #64748b;">No image selected</span>
                <img id="preview" src="">
            </div>
            <button type="submit" id="predictBtn">Analyze Pattern</button>
        </form>

        {% if prediction %}
            <div class="result">{{prediction}}</div>
        {% endif %}
    </div>

    <script>
        const imageInput = document.getElementById('imageInput');
        const preview = document.getElementById('preview');
        const placeholder = document.getElementById('placeholderText');

        imageInput.onchange = evt => {
            const [file] = imageInput.files;
            if (file) {
                preview.src = URL.createObjectURL(file);
                preview.style.display = 'block';
                placeholder.style.display = 'none';
            }
        }
    </script>
</body>
</html>
"""


def predict_image(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # The current model uses 32x32, if you retrain with higher res, change this:
    img = cv2.resize(img, (32, 32))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    prediction_score = model.predict(img)[0][0]

    if prediction_score > 0.5:
        return f"Detected: Dog 🐶 ({prediction_score * 100:.1f}%)"
    else:
        return f"Detected: Cat 🐱 ({(1 - prediction_score) * 100:.1f}%)"


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        file = request.files["image"]
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
        prediction = predict_image(img)
    return render_template_string(HTML_PAGE, prediction=prediction)


if __name__ == "__main__":
    app.run(debug=False, port=5000)