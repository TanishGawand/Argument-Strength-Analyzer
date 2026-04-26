from flask import Flask, request, jsonify
from flask_cors import CORS
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
import random
import re
import requests
import json

nltk.download('punkt')

app = Flask(__name__)
CORS(app)

# --------------------------
# Preprocessing
# --------------------------
def preprocess(text):
    sentences = sent_tokenize(text)
    words = word_tokenize(text.lower())
    return sentences, words


# --------------------------
# Claim Detection
# --------------------------
def detect_claim(sentences):
    if len(sentences) > 0:
        return 1
    return 0


# --------------------------
# Evidence Detection
# --------------------------
def detect_evidence(text):
    text = text.lower()
    score = 0

    if any(pattern in text for pattern in [
        "studies show", "research shows", "according to",
        "data shows", "data indicates",
        "reports indicate", "statistics show"
    ]):
        score += 0.7

    if any(word in text for word in [
        "study", "research", "data", "report", "statistics"
    ]):
        score += 0.3

    if any(char.isdigit() for char in text):
        score += 0.3

    return min(score, 1.0)


# --------------------------
# Reasoning Detection
# --------------------------
def detect_reasoning(text):
    text = text.lower()
    score = 0

    if any(word in text for word in ["because", "therefore", "thus", "hence", "as a result"]):
        score += 0.6

    if any(pattern in text for pattern in [
        "which allows", "which leads to", "leading to",
        "leads to", "results in", "thereby",
        "so that", "enables", "enable",
        "as", "because", "due to"
    ]):
        score += 0.5

    if " as " in text and any(verb in text for verb in ["reduces", "increases", "improves", "allows", "enables"]):
        score += 0.4

    action_verbs = ["reduces", "increases", "improves", "allows", "enables", "enable", "leads"]
    if sum(v in text for v in action_verbs) >= 2:
        score += 0.2

    return min(score, 1.0)


# --------------------------
# Vulnerability
# --------------------------
def detect_vulnerability(words):
    return 1 if any(word in ["always", "never", "everyone", "all"] for word in words) else 0

#---------------------------
# Strength Labels
#---------------------------
def get_strength_label(score):
    if score < 0.4:
        return "Weak"
    elif score < 0.7:
        return "Moderate"
    else:
        return "Strong"


def analyze_with_ai(text):
    prompt = f"""
You are an expert evaluator.

Analyze the argument using Claim-Evidence-Reasoning.

Return ONLY valid JSON.

Format:
{{
  "claim": 0-1,
  "evidence": 0-1,
  "reasoning": 0-1,
  "feedback": ["short, professional suggestions"]
}}

Rules:
- Always return JSON
- No explanation
- No text before or after JSON
- Keep feedback simple and clear

Argument:
{text}
"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "mistral",
                "prompt": prompt,
                "stream": False
            }
        )

        output = response.json()["response"]

        match = re.search(r"\{[\s\S]*\}", output)

        if match:
            try:
                return json.loads(match.group())
            except:
                return None
        return None

    except Exception as e:
        print("AI ERROR:", e)
        return None

# --------------------------
# Analyze Point
# --------------------------
def analyze_point(text):
    ai_result = analyze_with_ai(text)

    if ai_result:
        claim = ai_result.get("claim", 0)
        evidence = ai_result.get("evidence", 0)
        reasoning = ai_result.get("reasoning", 0)
        feedback = ai_result.get("feedback", [])
    else:
        sentences, words = preprocess(text)
        claim = detect_claim(sentences)
        evidence = detect_evidence(text)
        reasoning = detect_reasoning(text)
        feedback = []

        if evidence < 0.5:
            feedback.append("Add supporting evidence.")
        if reasoning < 0.5:
            feedback.append("Explain the reasoning clearly.")
        if claim < 0.5:
            feedback.append("Clarify the main claim.")

        if not feedback:
            feedback.append("Basic heuristic evaluation applied.")

    score = (claim * 0.3) + (evidence * 0.4) + (reasoning * 0.3)
    score = max(0, min(score, 0.95))

    strength = get_strength_label(score)

    return {
        "text": text,
        "claim": round(claim, 2),
        "evidence": round(evidence, 2),
        "reasoning": round(reasoning, 2),
        "score": round(score, 2),
        "strength": strength,
        "feedback": feedback
    }

# --------------------------
# API Endpoint
# --------------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.json
    topic = data.get("topic", "")
    points = data.get("points", [])

    results = []
    total = 0

    for p in points:
        if p.strip() == "":
            continue
        res = analyze_point(p)
        results.append(res)
        total += res["score"]

    avg = total / len(results) if results else 0
    overall_strength = get_strength_label(avg)
    
    return jsonify({
        "topic": topic,
        "results": results,
        "average_score": round(avg, 2),
        "overall_strength": overall_strength
    })


if __name__ == "__main__":
    app.run(debug=True)