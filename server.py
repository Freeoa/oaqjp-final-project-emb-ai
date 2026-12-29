"""Flask web deployment of the Emotion Detector application.

Static code analysis was run on this file with pylint:

    python3 -m pylint server.py

and the score obtained was 10.00/10.
"""

from flask import Flask, render_template, request

from EmotionDetection.emotion_detection import emotion_detector

app = Flask("Emotion Detector")


@app.route("/")
def render_index_page():
    """Render the main page of the application."""
    return render_template("index.html")


@app.route("/emotionDetector")
def emotion_detector_route():
    """Analyse the text received and return the formatted result.

    Blank input is handled by returning an error message asking the
    user to try again.
    """
    text_to_analyze = request.args.get("textToAnalyze")
    if text_to_analyze is None or not text_to_analyze.strip():
        return "Invalid text! Please try again!"

    response = emotion_detector(text_to_analyze)
    if response["dominant_emotion"] is None:
        return "Invalid text! Please try again!"

    return (
        "For the given statement, the system response is "
        f"'anger': {response['anger']}, "
        f"'disgust': {response['disgust']}, "
        f"'fear': {response['fear']}, "
        f"'joy': {response['joy']} and "
        f"'sadness': {response['sadness']}. "
        f"The dominant emotion is {response['dominant_emotion']}."
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
