from flask import Flask, request, jsonify, Blueprint
from apps.services.anomaly_detector import train_anomaly_detector, predict_anomaly
from werkzeug.utils import secure_filename
import os 

app = Flask(__name__)
anomaly_bp = Blueprint('anomaly', __name__)


UPLOAD_FOLDER = "./uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@anomaly_bp.route('/train', methods=['POST'])
def train():
    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request"}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if not file.filename.endswith('.csv'):
        return jsonify({"error": "Only CSV files are supported"}), 400

    try:
        filename = secure_filename(file.filename)
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(file_path)

        report, matrix = train_anomaly_detector(file_path)

        return jsonify({
            "message": "Model trained and saved successfully.",
            "classification_report": report,
            "confusion_matrix": matrix.tolist()
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@anomaly_bp.route('/predict', methods=['POST'])
def predict():
    data = request.json
    text = data.get("text")
    if not text:
        return jsonify({"error": "text is required"}), 400
    try:
        prediction = predict_anomaly(text)
        return jsonify({
            "input": text,
            "prediction": prediction
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


