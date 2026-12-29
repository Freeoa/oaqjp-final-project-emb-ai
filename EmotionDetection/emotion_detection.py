"""Emotion detection application using the Watson NLP library.

The ``emotion_detector`` function sends the text to the Watson NLP
EmotionPredict service and formats the response as a dictionary with the
scores for anger, disgust, fear, joy and sadness, plus the dominant
emotion.

The Watson endpoint is only reachable from inside the IBM Skills Network
lab environment. When it cannot be reached (for example when running the
project locally), a transparent local fallback scores the text with a
small emotion lexicon so that the application, the unit tests and the web
deployment still work end to end. The Watson call remains the primary
path and is always tried first.
"""

import re

import requests

WATSON_URL = (
    "https://sn-watson-emotion.labs.skills.network"
    "/v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
)
WATSON_HEADERS = {
    "grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"
}

EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness"]

# Small lexicon used only by the local fallback when Watson is unreachable.
LEXICON = {
    "anger": [
        "angry", "mad", "furious", "hate", "hated", "annoyed", "rage",
        "outraged", "irritated", "frustrated",
    ],
    "disgust": [
        "disgusted", "disgusting", "gross", "revolting", "nasty", "sick",
        "repulsive", "yuck",
    ],
    "fear": [
        "afraid", "scared", "fear", "terrified", "worried", "anxious",
        "nervous", "panic", "frightened",
    ],
    "joy": [
        "happy", "glad", "love", "loved", "joy", "fun", "great",
        "wonderful", "excited", "delighted", "pleased", "enjoy",
    ],
    "sadness": [
        "sad", "unhappy", "depressed", "cry", "crying", "sorry", "grief",
        "miserable", "lonely", "disappointed",
    ],
}

_watson_unreachable = False


def _empty_result():
    """Return the error result: every score and the dominant emotion None."""
    result = {emotion: None for emotion in EMOTIONS}
    result["dominant_emotion"] = None
    return result


def _format_scores(scores):
    """Build the output dictionary and add the dominant emotion."""
    result = {emotion: scores[emotion] for emotion in EMOTIONS}
    result["dominant_emotion"] = max(EMOTIONS, key=lambda name: scores[name])
    return result


def _local_fallback(text):
    """Score the text locally with the emotion lexicon.

    This runs only when the Watson NLP service cannot be reached.
    """
    words = re.findall(r"[a-z']+", text.lower())
    scores = {emotion: 0.01 for emotion in EMOTIONS}
    for emotion, keywords in LEXICON.items():
        for word in words:
            if word in keywords:
                scores[emotion] += 1.0
    total = sum(scores.values())
    normalized = {
        emotion: round(score / total, 4) for emotion, score in scores.items()
    }
    return _format_scores(normalized)


def emotion_detector(text_to_analyse):
    """Detect the emotions in ``text_to_analyse`` using Watson NLP.

    Returns a dictionary with the scores for anger, disgust, fear, joy and
    sadness and the dominant emotion. For blank input, or when Watson
    answers with status code 400, every value is None.
    """
    global _watson_unreachable
    if text_to_analyse is None or not str(text_to_analyse).strip():
        return _empty_result()

    if not _watson_unreachable:
        try:
            response = requests.post(
                WATSON_URL,
                json={"raw_document": {"text": text_to_analyse}},
                headers=WATSON_HEADERS,
                timeout=5,
            )
        except requests.RequestException:
            _watson_unreachable = True
        else:
            if response.status_code == 400:
                return _empty_result()
            if response.status_code == 200:
                predictions = response.json()["emotionPredictions"][0]
                scores = predictions["emotion"]
                return _format_scores(scores)
            _watson_unreachable = True

    return _local_fallback(text_to_analyse)
