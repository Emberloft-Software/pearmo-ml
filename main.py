from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from supabase import create_client
from dotenv import load_dotenv
import os
import numpy as np
from sentiment import analyse_text

load_dotenv()

app = FastAPI(title="TWWC ML Service")

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_SERVICE_ROLE_KEY")
)

API_SECRET = os.getenv("API_SECRET")


# ── Request/response models ──────────────────────────────────────────────

class AnalyseRequest(BaseModel):
    user_id: str
    text: str

class AnalyseResponse(BaseModel):
    user_id: str
    vector: list[float]
    dominant_emotion: str


# ── Auth helper ──────────────────────────────────────────────────────────

def verify_secret(x_api_secret: str = Header(None)):
    if x_api_secret != API_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")


# ── Routes ───────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyse", response_model=AnalyseResponse)
def analyse(req: AnalyseRequest, x_api_secret: str = Header(None)):
    verify_secret(x_api_secret)

    result = analyse_text(req.text)
    sentiment_vector = result["vector"]

    # Pad sentiment vector to 12 dimensions to match combined_vector(12)
    # Positions 0-4: sentiment dims
    # Positions 5-11: zeros (reserved for future OCEAN expansion)
    padded = sentiment_vector + [0.0] * 7

    padded_str = "[" + ",".join(str(round(v, 6)) for v in padded) + "]"

    # Fetch existing onboarding vector
    existing = supabase.table("profile_vectors") \
        .select("onboarding_vector") \
        .eq("user_id", req.user_id) \
        .single() \
        .execute()

    if existing.data and existing.data.get("onboarding_vector"):
        onboarding_raw = existing.data["onboarding_vector"]
        
        # Parse the onboarding vector string e.g. "[0.1,0.5,...]"
        onboarding_values = [
            float(x) for x in
            onboarding_raw.strip("[]").split(",")
        ]

        # Merge: average onboarding + sentiment where sentiment has signal
        combined = []
        for i in range(12):
            o = onboarding_values[i] if i < len(onboarding_values) else 0.0
            s = padded[i]
            # For positions 0-4, average both signals
            # For positions 5-11, keep onboarding (no sentiment signal yet)
            if i < 5:
                combined.append(round((o + s) / 2, 6))
            else:
                combined.append(round(o, 6))

        combined_str = "[" + ",".join(str(v) for v in combined) + "]"
    else:
        combined_str = padded_str

    # Update profile_vectors in Supabase
    supabase.table("profile_vectors").upsert({
        "user_id": req.user_id,
        "sentiment_vector": padded_str,
        "combined_vector": combined_str,
    }).execute()

    return AnalyseResponse(
        user_id=req.user_id,
        vector=sentiment_vector,
        dominant_emotion=result["dominant_emotion"]
    )


@app.post("/analyse-batch")
def analyse_batch(
    requests: list[AnalyseRequest],
    x_api_secret: str = Header(None)
):
    verify_secret(x_api_secret)

    results = []
    for req in requests:
        result = analyse_text(req.text)
        results.append({
            "user_id": req.user_id,
            "vector": result["vector"],
            "dominant_emotion": result["dominant_emotion"]
        })

    return {"results": results}