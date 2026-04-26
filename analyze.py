# =========================================
# FINAL ARGUMENT STRENGTH ANALYZER BACKEND
# =========================================

import spacy
from flask import Flask, request, jsonify
from flask_cors import CORS
import pdfplumber

# -------------------------
# INIT
# -------------------------
app = Flask(__name__)
CORS(app)

nlp = spacy.load("en_core_web_sm")


# -------------------------
# PDF TEXT EXTRACTION
# -------------------------
def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text


# -------------------------
# CLAIM EXTRACTION (IMPROVED)
# -------------------------
def extract_claims(text):
    doc = nlp(text)
    claims = []

    for sent in doc.sents:
        s = sent.text.strip()
        s_lower = s.lower()

        if len(s.split()) < 12:
            continue

        if any(x in s_lower for x in [
            "doi", "copyright", "@",
            "index terms", "keywords",
            "introduction", "references",
            "abstract", "corresponding author",
            "creative commons", "license", "acknowledgments",
            "https", "www.", "arxiv", "fig.", "table"
        ]):
            continue

        if "?" in s:
            continue

        claims.append(s)

    return claims[:10]


# -------------------------
# CLAIM ANALYSIS
# -------------------------
def analyze_claim(claim):
    issues = []
    c = claim.lower()

    if any(w in c for w in ["various", "important", "range", "several"]):
        issues.append("vague")

    if not any(char.isdigit() for char in claim):
        issues.append("lack_of_evidence")

    if "review" in c or "papers" in c:
        issues.append("weak_analysis")

    if "effortless" in c:
        issues.append("oversimplification")

    return issues


# -------------------------
# CLASSIFICATION
# -------------------------
def classify_claim(issues):

    if "weak_analysis" in issues:
        return "weak"

    if "lack_of_evidence" in issues and len(issues) > 1:
        return "weak"

    if "lack_of_evidence" in issues:
        return "moderate"

    if len(issues) == 0:
        return "strong"

    return "moderate"


# -------------------------
# NOTE GENERATION (HUMAN-LIKE)
# -------------------------
def generate_note(issues):

    notes = []

    if "lack_of_evidence" in issues:
        notes.append("lacks supporting data or citations")

    if "vague" in issues:
        notes.append("uses vague or generic wording")

    if "weak_analysis" in issues:
        notes.append("lacks critical comparison")

    if "oversimplification" in issues:
        notes.append("oversimplifies a complex concept")

    if not notes:
        return "Clear and well-supported claim."

    return " and ".join(notes).capitalize()


# -------------------------
# SUGGESTIONS
# -------------------------
def generate_suggestion(status, issues):

    if status == "strong":
        return "No improvement needed."

    if "lack_of_evidence" in issues:
        return "Include supporting data, experiments, or citations."

    if "vague" in issues:
        return "Use precise and domain-specific language."

    if "weak_analysis" in issues:
        return "Add comparative or critical analysis."

    if "oversimplification" in issues:
        return "Provide a more rigorous and detailed explanation."

    return "Clarify and strengthen this claim."


# -------------------------
# METRICS
# -------------------------
def compute_metrics(results):

    strong = sum(1 for r in results if r["status"] == "strong")
    weak = sum(1 for r in results if r["status"] == "weak")

    return {
        "argument_flow": min(90, 60 + strong * 3),
        "evidence_strength": max(50, 55 + strong * 4 - weak * 3),
        "methodology": max(50, 60 + strong * 2 - weak * 2),
        "novelty": 65,
        "thesis_clarity": min(90, 60 + strong * 3)
    }


# -------------------------
# SCORE (IMPROVED)
# -------------------------
def compute_score(results):

    score = 0

    for r in results:
        if r["status"] == "strong":
            score += 2
        elif r["status"] == "moderate":
            score += 1
        elif r["status"] == "weak":
            score += 0.3

    total = len(results)

    return int((score / (2 * total)) * 100) if total else 0


# -------------------------
# MAIN ANALYSIS PIPELINE
# -------------------------
def analyze_paper(text):

    claims = extract_claims(text)
    results = []

    for claim in claims:

        issues = analyze_claim(claim)
        status = classify_claim(issues)

        results.append({
            "claim": claim,
            "status": status,
            "severity": "high" if len(issues) > 1 else "low",
            "issue_type": ", ".join(issues) if issues else "none",
            "note": generate_note(issues),
            "suggestion": generate_suggestion(status, issues),
            "issues_list": issues
        })

    # SORT (weak → strong)
    results = sorted(results, key=lambda x: {
        "weak": 0,
        "moderate": 1,
        "strong": 2
    }[x["status"]])

    # STRONG / WEAK POINTS
    strong_points = []
    weak_points = []

    for r in results:

        if r["status"] == "strong":
            strong_points.append(
                f"The claim is clear and supported: {r['claim']}"
            )

        elif r["status"] == "weak":
            weak_points.append(
                f"{r['claim']} → Weak because {r['note']}"
            )

    # IMPROVEMENTS
    improvements = list(set([
        generate_suggestion(r["status"], r["issues_list"])
        for r in results if r["status"] != "strong"
    ]))[:5]

    # METRICS + SCORE
    metrics = compute_metrics(results)
    score = compute_score(results)

    verdict = "STRONG" if score >= 75 else "MODERATE" if score >= 60 else "WEAK"

    # SUMMARY
    if score >= 75:
        summary = "The paper demonstrates strong argument quality with clear structure and supporting evidence."
    elif score >= 60:
        summary = "The paper shows moderate argument strength with good structure but lacks consistent evidence and critical depth."
    else:
        summary = "The paper has weak argument strength with insufficient evidence and limited analytical depth."

    return {
        "score": score,
        "verdict": verdict,
        "summary": summary,
        "metrics": metrics,
        "strong_points": strong_points[:5],
        "weak_points": weak_points[:5],
        "improvements": improvements,
        "issues": results
    }


# -------------------------
# API
# -------------------------
@app.route("/analyze", methods=["POST"])
def analyze():

    try:
        if 'file' in request.files:
            text = extract_text_from_pdf(request.files['file'])
        else:
            text = request.get_json().get("text", "")

        return jsonify(analyze_paper(text))

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# -------------------------
# RUN SERVER
# -------------------------
if __name__ == "__main__":
    app.run(debug=True)