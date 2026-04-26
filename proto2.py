# proto1.py (FINAL - production ready argument analyzer module)

from pydoc import text

from pydoc import text

from flask import Flask, request, jsonify
from flask_cors import CORS
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
import requests
import json
import re
import time

nltk.download('punkt')

app = Flask(__name__)
CORS(app)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3"


# --------------------------
# Preprocessing
# --------------------------
def preprocess(text):
    if not text or not text.strip():
        return [], []
    sentences = sent_tokenize(text)
    words = word_tokenize(text.lower())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    return sentences, words


# --------------------------
# Chunking (IMPORTANT)
# --------------------------
def chunk_text(text, max_len=500):
    sentences = sent_tokenize(text)
    chunks, current = [], ""

    for s in sentences:
        if len(current) + len(s) < max_len:
            current += " " + s
        else:
            if current:
                chunks.append(current.strip())
            current = s

    if current:
        chunks.append(current.strip())

    return chunks


# --------------------------
# Rule-based scoring
# --------------------------
def detect_claim(sentences):
    return 1 if len(sentences) > 0 else 0


def detect_evidence(text):
    text = text.lower()
    score = 0

    if any(p in text for p in [
        "studies show", "research shows", "according to",
        "data shows", "data indicates", "reports indicate",
        "statistics show"
    ]):
        score += 0.7

    if any(k in text for k in ["study", "research", "data", "report", "statistics"]):
        score += 0.3

    if any(c.isdigit() for c in text):
        score += 0.3

    return min(score, 1.0)


def detect_reasoning(text):
    text = text.lower()
    score = 0

    if any(w in text for w in ["because", "therefore", "thus", "hence", "as a result",
                               "allows","helps","improves","leads to"]):
        score += 0.6

    if any(p in text for p in [
        "which allows", "which leads to", "leads to",
        "results in", "thereby", "so that", "enables", "due to"
    ]):
        score += 0.5

    return min(score, 1.0)


def get_strength_label(score,evidence):
    if evidence < 0.3:
        return "Weak (Lacks evidence)"
    if score < 0.4:
        return "Weak"
    elif score < 0.7:
        return "Moderate"
    return "Strong"


# --------------------------
# WHY WEAK (Improved)
# --------------------------
def generate_why(claim, evidence, reasoning):
    reasons = []
    if claim < 0.4:
        reasons.append("Unclear or missing claim")
    if evidence < 0.4:
        reasons.append("Lacks supporting evidence")
    if reasoning < 0.4:
        reasons.append("Weak logical reasoning")
    return ", ".join(reasons) if reasons else "Well-supported argument"


# --------------------------
# LLM Call
# --------------------------
def query_llm(sentence):
    prompt = f"""
Return ONLY numbers between 0 and 1.

Format:
{{
  "claim": number,
  "evidence": number,
  "reasoning": number,
  "suggestion": "short"
}}

DO NOT return text for claim/evidence/reasoning.

Sentence:
"{sentence}"
"""

    try:
        res = requests.post(
            OLLAMA_URL,
            json={"model": MODEL, "prompt": prompt, "stream": False},
            timeout=20
        )

        output = res.json().get("response", "")
        match = re.search(r"\{.*\}", output, re.DOTALL)

        if match:
            return json.loads(match.group())

    except Exception:
        return None

    return None


# --------------------------
# Retry wrapper
# --------------------------
def safe_llm_call(sentence, retries=2):
    for _ in range(retries):
        res = query_llm(sentence)
        if res:
            return res
        time.sleep(1)
    return None

def safe_float(value):
    try:
        return float(value)
    except:
        return 0.0

# --------------------------
# Sentence Analysis
# --------------------------
def analyze_sentence(sentence):
    llm = safe_llm_call(sentence)

    if llm:
        if not isinstance(llm.get("claim"), (int, float)):
            llm=None
        claim = safe_float(llm.get("claim", 0))
        evidence = safe_float(llm.get("evidence", 0))
        reasoning = safe_float(llm.get("reasoning", 0))
        suggestion = llm.get("suggestion", "")
    else:
        sentences, words = preprocess(sentence)
        claim = detect_claim(sentences)
        evidence = detect_evidence(sentence)
        reasoning = detect_reasoning(sentence)

        suggestion = "Add evidence and improve reasoning."

    score = (0.3 * claim) + (0.4 * evidence) + (0.3 * reasoning)
    score = max(0, min(score, 1))

    return {
        "sentence": sentence,
        "claim": round(claim, 2),
        "evidence": round(evidence, 2),
        "reasoning": round(reasoning, 2),
        "score": round(score, 2),
        "strength": get_strength_label(score,evidence),
        "why": generate_why(claim, evidence, reasoning),
        "suggestion": suggestion
    }


# --------------------------
# Full Analysis Pipeline
# --------------------------
def analyze_text(text):
    MAX_SENTENCES = 20  # limit for speed

    chunks = chunk_text(text)
    results = []
    total_processed = 0

    for chunk in chunks:
        sentences, _ = preprocess(chunk)

        for s in sentences:
            if total_processed >= MAX_SENTENCES:
                break

            results.append(analyze_sentence(s))
            total_processed += 1

        if total_processed >= MAX_SENTENCES:
            break

    if not results:
        return {
            "results": [],
            "average_score": 0,
            "overall_strength": "Weak",
            "weakest_points": []
        }

    # sort by importance (low score OR high impact)
    results_sorted = sorted(results, key=lambda x: x["score"])

    top_results = results_sorted[:10]  # show only top 10
    avg = sum(r["score"] for r in results) / len(results)

    weakest = sorted(results, key=lambda x: x["score"])[:5]
    avg_evidence = sum(r["evidence"] for r in results) / len(results)
    return {
        "results": top_results,
        "all_results_count": len(results),
        "average_score": round(avg, 2),
        "overall_strength": get_strength_label(avg, avg_evidence),
        "weakest_points": weakest
    }

# --------------------------
# API
# --------------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.json
    text = data.get("text", "")

    if not text.strip():
        return jsonify({"error": "Empty input"}), 400

    result = analyze_text(text)
    return jsonify(result)


# --------------------------
# PDF Upload
# --------------------------
@app.route("/upload", methods=["POST"])
def upload():
    import fitz  # PyMuPDF

    file = request.files.get("file")

    if not file:
        return jsonify({"error": "No file"}), 400

    try:
        pdf = fitz.open(stream=file.read(), filetype="pdf")
        text = ""

        for page in pdf:
            text += page.get_text()

        return jsonify({"text": text})

    except Exception:
        return jsonify({"error": "PDF processing failed"}), 500


if __name__ == "__main__":
    app.run(debug=True)