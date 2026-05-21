from flask import Flask, request, jsonify, render_template
import numpy as np
import os
import io
import base64

app = Flask(__name__)

# Tenta importar tensorflow; se não tiver, usa modo demo
try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing import image as keras_image
    MODEL_PATH = "pneumonia_model.h5"
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print("✅ Modelo carregado com sucesso!")
        MODEL_LOADED = True
    else:
        print("⚠️  Arquivo pneumonia_model.h5 não encontrado. Rodando em modo demo.")
        model = None
        MODEL_LOADED = False
except ImportError:
    print("⚠️  TensorFlow não instalado. Rodando em modo demo.")
    model = None
    MODEL_LOADED = False

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "Nenhum arquivo enviado"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Arquivo inválido"}), 400

    try:
        img_bytes = file.read()

        if MODEL_LOADED and model is not None:
            # Previsão real com o modelo
            from PIL import Image
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            img = img.resize((224, 224))
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            prediction = model.predict(img_array)
            score = float(prediction[0][0])

            result = "NORMAL" if score > 0.5 else "PNEUMONIA"
            confidence = score if score > 0.5 else 1 - score
            confidence_pct = round(confidence * 100, 1)
        else:
            # Modo demo: resultado simulado para testes de interface
            import random
            score = random.uniform(0.1, 0.9)
            result = "NORMAL" if score > 0.5 else "PNEUMONIA"
            confidence = score if score > 0.5 else 1 - score
            confidence_pct = round(confidence * 100, 1)

        img_b64 = base64.b64encode(img_bytes).decode("utf-8")

        return jsonify({
            "result": result,
            "confidence": confidence_pct,
            "score": round(score, 4),
            "model_loaded": MODEL_LOADED,
            "image_b64": img_b64
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)

    
