from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import os
import cv2
import uuid

from heat import generate_heatmap                 # Analysis heatmap
from predict import generate_prediction_heatmap   # Prediction heatmap

# ------------------ APP SETUP ------------------
app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)

# ------------------ DIRECTORIES ------------------
UPLOAD_DIR = "static/uploads"
RESULT_DIR = "static/results"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# ------------------ LOAD YOLO MODELS ------------------
# Place models here:
# models/oil_seg/best.pt
# models/plastic_det/best.pt

oil_model = YOLO("models/oil_seg/best.pt")          # Oil spill segmentation
plastic_model = YOLO("models/plastic_det/best.pt")  # Plastic detection

# ------------------ LANDING PAGE ------------------
@app.route("/")
def landing():
    return render_template("landing.html")

# ------------------ DASHBOARD ------------------
@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/app")
def index():
    return render_template("index.html")



# ------------------ ANALYSIS HEATMAP ------------------
@app.route("/generate-heatmap", methods=["POST"])
def generate_heatmap_api():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data received"}), 400

        region = data.get("region")
        year = data.get("year")

        if not region or not year:
            return jsonify({"error": "Missing region or year"}), 400

        year = int(year)

        file_path, confidence, severity_data = generate_heatmap(region, year)

        return jsonify({
            "map_url": f"/static/{file_path}",
            "confidence": confidence,
            "severity_data": severity_data
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ------------------ PREDICTION HEATMAP ------------------
@app.route("/predict-heatmap", methods=["POST"])
def predict_heatmap_api():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data received"}), 400

        waterbody_choice = data.get("waterbody")
        if not waterbody_choice:
            return jsonify({"error": "Missing waterbody choice"}), 400

        file_path = generate_prediction_heatmap(waterbody_choice)

        return jsonify({"map_url": f"/static/{file_path}"})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ------------------ DETECTION (OIL OR PLASTIC) ------------------
@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files or "mode" not in request.form:
        return jsonify({"error": "Missing image or detection mode"}), 400

    mode = request.form["mode"]   # "oil" or "plastic"
    image_file = request.files["image"]

    filename = f"{uuid.uuid4().hex}.png"
    input_path = os.path.join(UPLOAD_DIR, filename)
    output_path = os.path.join(RESULT_DIR, filename)

    image_file.save(input_path)
    image = cv2.imread(input_path)

    # -------- PLASTIC DETECTION --------
    if mode == "plastic":
        results = plastic_model(input_path, conf=0.3)
        image = results[0].plot(img=image)

        plastic_count = len(results[0].boxes) if results[0].boxes else 0
        cv2.imwrite(output_path, image)

        return jsonify({
            "annotated_image": f"/static/results/{filename}",
            "plastic_count": plastic_count,
            "oil_detected": False
        })

    # -------- OIL SEGMENTATION --------
    elif mode == "oil":
        results = oil_model(input_path, conf=0.3)

        if results[0].masks is not None:
            image = results[0].plot()

        cv2.imwrite(output_path, image)

        return jsonify({
            "annotated_image": f"/static/results/{filename}",
            "oil_detected": results[0].masks is not None,
            "plastic_count": 0
        })

    else:
        return jsonify({"error": "Invalid detection mode"}), 400

# ------------------ RUN APP ------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)

