"""Load the 4 saved model files and predict SMS / email spam and phishing.

Model files (from the Colab notebook) live in the models folder:

    sms_classical.pkl            sms_distilbert/
    sms_classical_info.json      sms_distilbert_info.json
    email_classical.pkl          email_distilbert/
    email_classical_info.json    email_distilbert_info.json

The task ("sms" or "email") picks the model pair. SMS models never score
email, and email models never score SMS.
"""

import json
import os

import joblib

from preprocess import clean_text

MODELS_DIR = os.environ.get("MODELS_DIR", "models")
DEFAULT_THRESHOLD = 0.5
DEFAULT_MAX_LEN = 256
SPAM_LABEL = "Spam/Phishing"
HAM_LABEL = "Legitimate"


class ModelMissingError(FileNotFoundError):
    """A model file is missing, or the libraries to load it are not installed."""


def _read_info(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _label(probability, threshold):
    return SPAM_LABEL if probability >= threshold else HAM_LABEL


class Predictor:
    """Holds the models for both tasks and predicts one message at a time."""

    def __init__(self, models_dir=MODELS_DIR, device=None):
        self.models_dir = models_dir
        self.device = device
        self._classical = {}    # task -> (pipeline, info)
        self._distilbert = {}   # task -> (tokenizer, model, info, device, torch)

    # ------------------------------------------------------------------ load
    def classical(self, task):
        """Return the fitted sklearn pipeline and its info dict for one task."""
        if task not in self._classical:
            path = os.path.join(self.models_dir, f"{task}_classical.pkl")
            if not os.path.exists(path):
                raise ModelMissingError(
                    f"Classical model file not found: {path}. "
                    "Unzip sms_email_models.zip into the models folder."
                )
            pipe = joblib.load(path)
            info = _read_info(os.path.join(self.models_dir, f"{task}_classical_info.json"))
            self._classical[task] = (pipe, info)
        return self._classical[task]

    def distilbert(self, task):
        """Return tokenizer, model, info, device and the torch module for one task."""
        if task not in self._distilbert:
            path = os.path.join(self.models_dir, f"{task}_distilbert")
            if not os.path.isdir(path):
                raise ModelMissingError(
                    f"DistilBERT folder not found: {path}. "
                    "Unzip sms_email_models.zip into the models folder."
                )
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError as exc:
                raise ModelMissingError(
                    "DistilBERT needs the packages torch and transformers. "
                    "Run: pip install -r requirements.txt"
                ) from exc
            tokenizer = AutoTokenizer.from_pretrained(path)
            model = AutoModelForSequenceClassification.from_pretrained(path)
            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            model.eval()
            info = _read_info(os.path.join(self.models_dir, f"{task}_distilbert_info.json"))
            self._distilbert[task] = (tokenizer, model, info, device, torch)
        return self._distilbert[task]

    # --------------------------------------------------------------- predict
    def predict_classical(self, task, text):
        """Score one message with the classical model. Returns a result dict."""
        pipe, info = self.classical(task)
        threshold = float(info.get("threshold", DEFAULT_THRESHOLD))
        probability = float(pipe.predict_proba([clean_text(text)])[0, 1])
        return {
            "model_name": info.get("model_name", type(pipe).__name__),
            "label": _label(probability, threshold),
            "probability": probability,
            "threshold": threshold,
        }

    def predict_distilbert(self, task, text):
        """Score one message with DistilBERT. Returns a result dict."""
        tokenizer, model, info, device, torch = self.distilbert(task)
        threshold = float(info.get("threshold", DEFAULT_THRESHOLD))
        max_len = int(info.get("max_len", DEFAULT_MAX_LEN))
        encoded = tokenizer(clean_text(text), truncation=True, max_length=max_len,
                            return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**encoded).logits
            probability = float(torch.softmax(logits, dim=-1)[0, 1].cpu())
        return {
            "model_name": info.get("model_name", "distilbert-base-uncased (fine-tuned)"),
            "label": _label(probability, threshold),
            "probability": probability,
            "threshold": threshold,
        }

    def predict(self, task, text):
        """Run both models on one message.

        Returns a dict:
            task, text, classical (dict or None), distilbert (dict or None),
            errors ({model_type: message}), agree (bool or None)
        A missing model does not stop the other model from running.
        """
        result = {"task": task, "text": text, "errors": {}}
        for key, func in (("classical", self.predict_classical),
                          ("distilbert", self.predict_distilbert)):
            try:
                result[key] = func(task, text)
            except ModelMissingError as exc:
                result[key] = None
                result["errors"][key] = str(exc)

        classical, distilbert = result["classical"], result["distilbert"]
        if classical and distilbert:
            result["agree"] = classical["label"] == distilbert["label"]
        else:
            result["agree"] = None
        return result
