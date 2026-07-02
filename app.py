"""
app.py  —  Medicine Recommendation System
==========================================
Flask web application:
  POST /predict   →  accepts selected symptoms, returns disease + recommendations
  GET  /          →  serves the main UI
  GET  /api/symptoms  →  returns full symptom list as JSON
"""

import os, pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app     = Flask(__name__)
BASE    = os.path.dirname(os.path.abspath(__file__))
DATA    = os.path.join(BASE, "datasets")
MODELS  = os.path.join(BASE, "models")

# ── Load ML artefacts ──────────────────────────────────────────────────────────
def _pkl(name):
    with open(os.path.join(MODELS, name), "rb") as f:
        return pickle.load(f)

svc_model       = _pkl("svc_model.pkl")
label_encoder   = _pkl("label_encoder.pkl")
symptom_columns = _pkl("symptom_columns.pkl")     # list[str], len=132

# ── Load knowledge-base CSVs ───────────────────────────────────────────────────
desc_df  = pd.read_csv(os.path.join(DATA, "description.csv"))
prec_df  = pd.read_csv(os.path.join(DATA, "precautions.csv"))
meds_df  = pd.read_csv(os.path.join(DATA, "medications.csv"))
diet_df  = pd.read_csv(os.path.join(DATA, "diets.csv"))
work_df  = pd.read_csv(os.path.join(DATA, "workout.csv"))
sev_df   = pd.read_csv(os.path.join(DATA, "symptom_severity.csv"))

# ── Helpers ────────────────────────────────────────────────────────────────────
def symptoms_to_vector(selected: list) -> np.ndarray:
    """Convert list of symptom strings → binary feature vector."""
    vec = np.zeros(len(symptom_columns), dtype=int)
    for s in selected:
        clean = s.strip().lower().replace(" ", "_")
        if clean in symptom_columns:
            vec[symptom_columns.index(clean)] = 1
    return vec.reshape(1, -1)

def get_disease_info(disease: str) -> dict:
    def first_val(df, col):
        r = df[df["Disease"] == disease]
        return r[col].values[0] if not r.empty else ""

    # Description
    description = first_val(desc_df, "Description") or "No description available."

    # Precautions
    prec_row = prec_df[prec_df["Disease"] == disease]
    precautions = []
    if not prec_row.empty:
        for i in range(1, 5):
            v = prec_row.get(f"Precaution_{i}", pd.Series([None])).values[0]
            if pd.notna(v) and str(v).strip():
                precautions.append(str(v).strip().capitalize())

    # Medications
    meds_val = first_val(meds_df, "Medication")
    medications = [m.strip() for m in str(meds_val).split(",") if m.strip()] if meds_val else []

    # Diet
    diet_val = first_val(diet_df, "Diet")
    diet = [d.strip() for d in str(diet_val).split(",") if d.strip()] if diet_val else []

    # Workout
    workout = first_val(work_df, "Workout") or "Light exercise as tolerated."

    return dict(disease=disease, description=description,
                precautions=precautions, medications=medications,
                diet=diet, workout=workout)

def severity_score(selected: list) -> int:
    total = 0
    for s in selected:
        clean = s.strip().lower().replace(" ", "_")
        r = sev_df[sev_df["Symptom"] == clean]
        if not r.empty:
            total += int(r["Severity"].values[0])
    return total

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    symptoms = sorted([s.replace("_", " ").title() for s in symptom_columns])
    return render_template("index.html", symptoms=symptoms)


@app.route("/predict", methods=["POST"])
def predict():
    data     = request.get_json(force=True)
    selected = data.get("symptoms", [])

    if not selected:
        return jsonify({"error": "Please select at least one symptom."}), 400

    vec      = symptoms_to_vector(selected)
    pred_idx = svc_model.predict(vec)[0]
    disease  = label_encoder.inverse_transform([pred_idx])[0]

    proba      = svc_model.predict_proba(vec)[0]
    confidence = float(round(proba[pred_idx] * 100, 1))

    top3_idx     = np.argsort(proba)[::-1][:3]
    alternatives = [
        {"disease": label_encoder.inverse_transform([i])[0],
         "prob":    float(round(proba[i] * 100, 1))}
        for i in top3_idx
    ]

    info      = get_disease_info(disease)
    sev_score = severity_score(selected)
    sev_label = "High" if sev_score >= 20 else ("Moderate" if sev_score >= 10 else "Low")

    return jsonify({
        **info,
        "confidence":     confidence,
        "severity_score": sev_score,
        "severity_label": sev_label,
        "alternatives":   alternatives,
    })


@app.route("/api/symptoms")
def api_symptoms():
    return jsonify({"symptoms": sorted(symptom_columns)})


if __name__ == "__main__":
    print("🚀  MediPredict running at http://127.0.0.1:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
