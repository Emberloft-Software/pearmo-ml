from transformers import pipeline
import numpy as np

# Load once at startup, not per request
print("Loading sentiment model...")
classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)
print("Model loaded.")

# The 7 emotions this model returns
EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

# Map model emotions to our 5 dating-relevant dimensions
# [joy, trust, anticipation, openness, stability]
def emotions_to_dating_vector(emotion_scores: dict) -> list[float]:
    joy          = emotion_scores.get("joy", 0)
    surprise     = emotion_scores.get("surprise", 0)
    neutral      = emotion_scores.get("neutral", 0)
    sadness      = emotion_scores.get("sadness", 0)
    anger        = emotion_scores.get("anger", 0)
    fear         = emotion_scores.get("fear", 0)
    disgust      = emotion_scores.get("disgust", 0)

    # Derive 5 dimensions from raw emotions
    joy_dim          = joy                              # direct
    trust_dim        = (neutral + joy) / 2             # stable positive = trust
    anticipation_dim = (surprise + joy) / 2            # openness to new things
    openness_dim     = 1 - (anger + disgust + fear)    # inverse of negativity
    stability_dim    = 1 - (sadness + anger)           # inverse of instability

    # Clamp all to 0-1
    vector = [
        float(np.clip(joy_dim, 0, 1)),
        float(np.clip(trust_dim, 0, 1)),
        float(np.clip(anticipation_dim, 0, 1)),
        float(np.clip(openness_dim, 0, 1)),
        float(np.clip(stability_dim, 0, 1)),
    ]

    return vector


def analyse_text(text: str) -> dict:
    if not text or len(text.strip()) < 5:
        # Not enough text — return neutral vector
        return {
            "vector": [0.5, 0.5, 0.5, 0.5, 0.5],
            "dominant_emotion": "neutral",
            "raw_scores": {}
        }

    # Run model
    results = classifier(text[:512])  # cap at 512 tokens
    
    # Parse results into dict
    scores = {r["label"]: r["score"] for r in results[0]}
    
    # Get dominant emotion
    dominant = max(scores, key=scores.get)
    
    # Convert to dating vector
    vector = emotions_to_dating_vector(scores)

    return {
        "vector": vector,
        "dominant_emotion": dominant,
        "raw_scores": scores
    }