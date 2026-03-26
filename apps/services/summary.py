from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import os


MODEL_NAME = "sshleifer/distilbart-cnn-12-6"
MODEL_DIR = "./summarization_model"


def download_and_save_model():
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR, exist_ok=True)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        tokenizer.save_pretrained(MODEL_DIR)
        model.save_pretrained(MODEL_DIR)
        print("✅ Model and tokenizer downloaded and saved locally.")


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)
    return pipeline("summarization", model=model, tokenizer=tokenizer)

