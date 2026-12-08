
import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

# -------------------------
# 1. Load models
# -------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(
    "disease_classifier.pth",
    map_location=device,
    weights_only=False
)

id2label = checkpoint["id2label"]

multilingual_model = SentenceTransformer(
    checkpoint["transformer_model"],
    device=str(device)
)

# -------------------------
# 2. Classifier architecture
# -------------------------

class DiseaseClassifier(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.network(x)

classifier = DiseaseClassifier(
    input_size=checkpoint["input_size"],
    num_classes=checkpoint["num_classes"]
).to(device)

classifier.load_state_dict(checkpoint["model_state_dict"])
classifier.eval()

# -------------------------
# 3. Create API
# -------------------------

app = FastAPI(title="Symptom Disease Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

class SymptomRequest(BaseModel):
    symptoms: str

@app.get("/")
def home():
    return {"message": "Symptom Disease Prediction API is running"}

@app.post("/predict")
def predict_disease(request: SymptomRequest):

    symptoms = request.symptoms.strip()

    if not symptoms:
        return {"error": "Please enter symptoms"}

    embedding = multilingual_model.encode(
        [symptoms],
        normalize_embeddings=True
    )

    input_tensor = torch.tensor(
        embedding,
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():
        outputs = classifier(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_class = torch.max(
            probabilities, dim=1
        )

    disease = id2label[predicted_class.item()]

    return {
        "predicted_disease": disease,
        "confidence": round(confidence.item() * 100, 2),
        "disclaimer": "Experimental prediction, not a medical diagnosis."
    }
