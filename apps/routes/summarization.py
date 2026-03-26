from flask import Flask, request, jsonify, Blueprint
import os
from apps.services.summary import load_model



MODEL_NAME = "sshleifer/distilbart-cnn-12-6"
MODEL_DIR = "./summarization_model"

summary_bp = Blueprint('summarization', __name__)


# Route to summarize text
@summary_bp.route("/sum_text", methods=["POST"])
def summarize():
    try:
        data = request.get_json()
        text = data.get("text", "")
        if not text.strip():
            return jsonify({"error": "No input text provided"}), 400

        summarizer = load_model()
        summary = summarizer(text, max_length=130, min_length=30, do_sample=False)
        return jsonify({"summary": summary[0]["summary_text"]})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    


