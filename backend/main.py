import io
import json
import os
 
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel
 
MODEL_PATH = os.environ.get("MODEL_PATH", "plant_disease_cnn.keras")
CLASS_NAMES_PATH = os.environ.get("CLASS_NAMES_PATH", "class_names.json")
IMG_SIZE = (128, 128)  # must match training IMG_SIZE
TOP_K = 3
CONFIDENCE_WARN_THRESHOLD = 0.60  # below this, warn the user the result is uncertain
 

app = FastAPI(
    title="Plant Disease Detection API",
    description="Upload a leaf image and get a disease prediction.",
    version="1.0.0",
)
 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
 
model = None
class_names = []
 
 
@app.on_event("startup")
def load_model():
    """Load the model once at startup rather than per-request (much faster)."""
    global model, class_names
 
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            f"Model file not found at '{MODEL_PATH}'. "
            "Download it from your Kaggle notebook's Output tab and place it here."
        )
    if not os.path.exists(CLASS_NAMES_PATH):
        raise RuntimeError(
            f"class_names.json not found at '{CLASS_NAMES_PATH}'. "
            "Download it from your Kaggle notebook's Output tab and place it here."
        )
 
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_NAMES_PATH) as f:
        class_names = json.load(f)
 
    print(f"Model loaded. {len(class_names)} classes available.")
 
class Prediction(BaseModel):
    class_name: str
    confidence: float
 
 
class PredictResponse(BaseModel):
    top_prediction: Prediction
    top_k: list[Prediction]
    is_confident: bool
 
 
def preprocess_image(file_bytes: bytes) -> np.ndarray:
    """Convert raw uploaded bytes into a model-ready batch of shape (1, H, W, 3)."""
    try:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the uploaded file as an image.")
 
    img = img.resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)  # add batch dimension -> (1, H, W, 3)
    return arr
 
 
def format_class_name(raw_name: str) -> str:
    """Turn 'Tomato___Early_blight' into 'Tomato - Early blight' for display."""
    return raw_name.replace("___", " - ").replace("_", " ")
 
 
# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}
 
 
@app.get("/classes")
def get_classes():
    return {"num_classes": len(class_names), "classes": class_names}
 
 
@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
 
    allowed_types = {"image/jpeg", "image/png", "image/webp"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. Please upload a JPEG, PNG, or WebP image.",
        )
 
    file_bytes = await file.read()
    img_array = preprocess_image(file_bytes)
 
    preds = model.predict(img_array, verbose=0)[0]  # shape: (num_classes,)
 
    top_indices = np.argsort(preds)[-TOP_K:][::-1]
    top_k = [
        Prediction(class_name=format_class_name(class_names[i]), confidence=float(preds[i]))
        for i in top_indices
    ]
 
    top_prediction = top_k[0]
    is_confident = top_prediction.confidence >= CONFIDENCE_WARN_THRESHOLD
 
    return PredictResponse(
        top_prediction=top_prediction,
        top_k=top_k,
        is_confident=is_confident,
    )
 