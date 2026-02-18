from transformers import pipeline

# Load emotion classifier
emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    return_all_scores=False
)

def detect_emotion(text):
    result = emotion_classifier(text)
    emotion = result[0]["label"].lower()
    return emotion
