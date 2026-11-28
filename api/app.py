import os
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_fastapi_instrumentator import Instrumentator

app = FastAPI(
    title="API de Classification de Texte - IMDB",
    version="1.0.0",
    description="API FastAPI pour la classification des avis IMDB (Projet MLOps)"
)

# Instrumentation Prometheus pour l'exposition de /metrics
Instrumentator().instrument(app).expose(app, endpoint="/metrics")

# Chargement du modèle entraîné (géré par DVC dans models/model.pkl)
MODEL_PATH = os.path.join("models", "model.pkl")
model = None

try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print(f"Modèle chargé avec succès depuis {MODEL_PATH}")
    else:
        print(f"AVERTISSEMENT: Le fichier modèle {MODEL_PATH} est introuvable.")
except Exception as e:
    print(f"Erreur lors du chargement du modèle: {e}")

class ReviewRequest(BaseModel):
    text: str

@app.get("/")
def read_root():
    return {"message": "Bienvenue sur l'API de classification de texte (IMDB) !"}

@app.get("/health")
def health_check():
    model_loaded = model is not None
    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "model_path": MODEL_PATH
    }

@app.post("/predict")
def predict(review: ReviewRequest):
    if not review.text or not review.text.strip():
        raise HTTPException(status_code=400, detail="Le texte ne peut pas être vide.")
    
    if model is None:
        raise HTTPException(
            status_code=503, 
            detail="Modèle non disponible. Veuillez vérifier que le modèle est présent (dvc pull)."
        )
    
    try:
        # Prédiction avec le modèle chargé
        prediction = model.predict([review.text])[0]
        
        # Calcul de la confiance si disponible
        confidence = 1.0
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba([review.text])[0]
            confidence = float(max(probs))
            
        # Mapping des labels IMDB (0 = Négatif, 1 = Positif)
        label_mapping = {0: "Négatif", 1: "Positif"}
        predicted_category = label_mapping.get(prediction, str(prediction))
        
        return {
            "text": review.text,
            "predicted_category": predicted_category,
            "prediction_raw": int(prediction),
            "confidence": round(confidence, 4)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la prédiction: {str(e)}")