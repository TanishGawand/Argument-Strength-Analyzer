"""
Argument Strength Analyzer v2
==============================
Upload a research paper PDF and get a fair, academically accurate
argument strength evaluation.

Improvements over v1:
  - Detects paper type (Experimental / Literature Review / Theoretical)
  - Filters metadata, copyright, DOIs, author lines, section headers
  - Literature-review-aware scoring (citations count as strong evidence)
  - Reasoning detected via synthesis/comparison, not just connectors
  - No over-penalization of background/descriptive academic sentences
  - Balanced "other" ratio — does not unfairly drag down the final score

Requirements:
    pip install pymupdf nltk rich
"""

from pydoc import text
import re
import sys
import json
import textwrap
from pathlib import Path

try:
    import fitz
except ImportError:
    sys.exit("Missing dependency: pip install pymupdf")

try:
    import nltk
    nltk.download("punkt",     quiet=True)
    nltk.download("punkt_tab", quiet=True)
    from nltk.tokenize import sent_tokenize
except ImportError:
    sys.exit("Missing dependency: pip install nltk")

try:
    from rich.console import Console
    from rich.panel   import Panel
    from rich.table   import Table
    from rich         import box as rbox
    HAS_RICH = True
except ImportError:
    HAS_RICH = False


# ══════════════════════════════════════════════════════════════════════════════
# 1. METADATA / NON-ARGUMENTATIVE FILTERS
# ══════════════════════════════════════════════════════════════════════════════

METADATA_PATTERNS = [
    re.compile(r"^\s*(abstract|introduction|conclusion[s]?|references?|"
               r"acknowledgements?|appendix|keywords?|related work|"
               r"background|methodology|results?|discussion|"
               r"future work|limitations?)\s*$", re.I),
    re.compile(r"\b(doi|arxiv|issn|isbn|©|copyright|all rights reserved|"
               r"creative commons|cc by|licensed under)\b", re.I),
    re.compile(r"^[\w\s\.\-]+@[\w\.\-]+\.[a-z]{2,}$", re.I),          # email
    re.compile(r"^https?://\S+$"),                                       # bare URL
    re.compile(r"^\s*\d+\s*$"),                                          # lone page number
    re.compile(r"^(fig(ure)?|table|appendix)\s*\d+", re.I),             # fig/table captions
    re.compile(r"^\s*[\[\(]?\d+[\]\)]?\s*$"),                            # lone citation key
    re.compile(r"^(received|accepted|published|volume|issue|pages?|"
               r"journal|conference|proceedings|springer|elsevier|ieee)\b", re.I),
]

def is_metadata(sentence: str) -> bool:
    s = sentence.strip().lower()

    if len(s) < 15:
        return True

    for pat in METADATA_PATTERNS:
        if pat.search(s):
            return True

    # 🔥 additional metadata filters
    if "accepted for publication" in s:
        return True
    if "corresponding author" in s:
        return True
    if "e-mail" in s:
        return True
    if "abstract" in s and len(s) < 200:
        return True

    return False


# ══════════════════════════════════════════════════════════════════════════════
# 2. PAPER-TYPE DETECTION
# ══════════════════════════════════════════════════════════════════════════════

SURVEY_SIGNALS = [
    r"\b(literature review|survey|systematic review|scoping review|"
    r"review of|existing (work|literature|approaches|methods)|"
    r"prior (work|studies|research)|previous (work|studies|research)|"
    r"overview of|summarize[sd]? (existing|prior|previous)|"
    r"comprehensive review|mapping study)\b",
]

EXPERIMENTAL_SIGNALS = [
    r"\b(experiment|dataset|baseline|benchmark|ablation|"
    r"training|test(ing)?|validation|accuracy|precision|recall|f1|"
    r"performance|evaluation|metric[s]?|ground.?truth|"
    r"p\s*[<=>]\s*0\.\d+|n\s*=\s*\d+|statistically significant)\b",
]

THEORETICAL_SIGNALS = [
    r"\b(theorem|proof|lemma|proposition|conjecture|formal(ly)?|"
    r"definition|axiom|corollary|we prove|we show that|it can be shown)\b",
]

def detect_paper_type(text: str) -> str:
    text_lower = text[:15000]   # sample first ~15000 chars for speed
    survey_score = sum(1 for p in SURVEY_SIGNALS      if re.search(p, text_lower, re.I))
    exp_score    = sum(1 for p in EXPERIMENTAL_SIGNALS if re.search(p, text_lower, re.I))
    theo_score   = sum(1 for p in THEORETICAL_SIGNALS  if re.search(p, text_lower, re.I))
    scores = {"Literature Review": survey_score,
              "Experimental":      exp_score,
              "Theoretical":       theo_score}
    return max(scores, key=scores.get)


# ══════════════════════════════════════════════════════════════════════════════
# 3. SIGNAL LEXICONS
# ══════════════════════════════════════════════════════════════════════════════

CLAIM_PATTERNS = [
    re.compile(r"\bwe (argue|propose|claim|contend|suggest|demonstrate|show|"
               r"find|assert|hypothesize|present|introduce|develop|extend)\b", re.I),
    re.compile(r"\bthis (paper|study|research|work|article|thesis|chapter) "
               r"(argues?|proposes?|claims?|shows?|demonstrates?|presents?|"
               r"investigates?|examines?|explores?|contributes?|addresses?)\b", re.I),
    re.compile(r"\bit is (argued|claimed|proposed|suggested|hypothesized|"
               r"evident|clear|shown) (that|by)\b", re.I),
    re.compile(r"\bour (hypothesis|claim|argument|position|thesis|"
               r"contribution|approach|model|framework|method)\b", re.I),
    re.compile(r"\bthe (aim|purpose|goal|objective|contribution) (of this|of the) "
               r"(paper|study|research|work|article)\b", re.I),
    re.compile(r"\bwe (believe|maintain|hold|conclude|find) that\b", re.I),
    re.compile(r"\b(results?|findings?|analysis|experiments?) (indicate[s]?|"
               r"show[s]?|suggest[s]?|demonstrate[s]?|reveal[s]?|confirm[s]?)\b", re.I),
    re.compile(r"\bthe (main|central|key|primary|core|principal) "
               r"(claim|thesis|argument|contribution|finding|result)\b", re.I),
    re.compile(r"\bin (this|our) (paper|study|work|research|article|chapter)\b", re.I),
    re.compile(r"\bwe (investigate|examine|analyze|analyse|explore|evaluate|assess|"
               r"compare|study|address|tackle|solve)\b", re.I),
    re.compile(r"\bthis (approach|method|framework|model|system|technique) "
               r"(achieves?|outperforms?|enables?|improves?|provides?)\b", re.I),
    re.compile(r"\bthe (proposed|presented|described|introduced) "
               r"(method|approach|model|framework|system)\b", re.I),
     re.compile(r"\bthis paper (provides|presents|offers|gives|introduces|reviews|surveys)\b", re.I),
    re.compile(r"\bwe (review|survey|analyze|analyse|examine|explore|evaluate)\b", re.I),
    re.compile(r"\bthis study (aims to|seeks to|focuses on)\b", re.I),
    re.compile(r"\bthe (paper|study|work) (focuses on|addresses|covers)\b", re.I),
    re.compile(r"\b(is|are|can be|should be|must be) (important|significant|effective|useful|critical)\b", re.I),
]

# Evidence: extended to treat inline citations and lit-review summaries as evidence
EVIDENCE_PATTERNS = [
    re.compile(r"\[\d+[\d,\s\-]*\]"),                      # [1], [1,2], [1-3]
    re.compile(r"\(\s*[A-Z][a-z]+[\w\s,\.&]+\d{4}\s*\)"), # (Author, 2020)
    re.compile(r"\bet al\."),
    re.compile(r"\baccording to\b", re.I),
    re.compile(r"\b(results?|findings?|data|analysis|experiments?) "
               r"(show[s]?|indicate[s]?|suggest[s]?|demonstrate[s]?|"
               r"reveal[s]?|confirm[s]?|support[s]?)\b", re.I),
    re.compile(r"\bfor (example|instance)\b", re.I),
    re.compile(r"\bsuch as\b", re.I),
    re.compile(r"\bas (shown|demonstrated|reported|found|noted|cited|"
               r"illustrated|observed|discussed) (in|by)\b", re.I),
    re.compile(r"\b\d+(\.\d+)?%\b"),
    re.compile(r"\bp\s*[<=>]\s*0\.\d+", re.I),
    re.compile(r"\b(table|figure|fig\.?|appendix)\s*\d+\b", re.I),
    re.compile(r"\b(experiment[s]?|dataset[s]?|corpus|survey|sample|"
               r"participants?|subjects?|respondents?)\b", re.I),
    re.compile(r"\b(measured|quantified|observed|recorded|collected|gathered)\b", re.I),
    re.compile(r"\bn\s*=\s*\d+", re.I),
    re.compile(r"\b(statistically significant|confidence interval|"
               r"p-value|effect size|mean|median|standard deviation)\b", re.I),
    re.compile(r"\b(case study|case studies|empirical(ly)?)\b", re.I),
    re.compile(r"\b(prior|previous|existing) (work|studies?|research|literature|"
               r"approaches?|methods?|systems?)\b", re.I),   # lit-review evidence
    re.compile(r"\b(proposed by|introduced by|developed by|presented by)\b", re.I),
]

# Reasoning: extended — includes synthesis, comparison, interpretation
# (no longer requires explicit connectors like "therefore")
REASONING_PATTERNS = [
    re.compile(r"\btherefore\b", re.I),
    re.compile(r"\bthus\b", re.I),
    re.compile(r"\bhence\b", re.I),
    re.compile(r"\bconsequently\b", re.I),
    re.compile(r"\bas a result\b", re.I),
    re.compile(r"\bthis (means|implies|suggests|indicates|demonstrates|shows) that\b", re.I),
    re.compile(r"\bbecause\b", re.I),
    re.compile(r"\bsince\b", re.I),
    re.compile(r"\bgiven that\b", re.I),
    re.compile(r"\bit follows that\b", re.I),
    re.compile(r"\bif .{5,80} then\b", re.I),
    re.compile(r"\bin (conclusion|summary|contrast|comparison|addition)\b", re.I),
    re.compile(r"\bfurthermore\b", re.I),
    re.compile(r"\bmoreover\b", re.I),
    re.compile(r"\bhowever\b", re.I),
    re.compile(r"\bnevertheless\b", re.I),
    re.compile(r"\bdue to\b", re.I),
    re.compile(r"\bwhich (means|implies|suggests|enables|allows)\b", re.I),
    re.compile(r"\bas a consequence\b", re.I),
    # synthesis / comparison patterns (important for lit reviews)
    re.compile(r"\bin contrast (to|with)\b", re.I),
    re.compile(r"\bcompared (to|with)\b", re.I),
    re.compile(r"\bunlike\b", re.I),
    re.compile(r"\bwhile .{5,80} (however|whereas|yet)\b", re.I),
    re.compile(r"\bwhereas\b", re.I),
    re.compile(r"\bthis (approach|method|model) (differs?|extends?|"
               r"improves?|addresses?|overcomes?)\b", re.I),
    re.compile(r"\bthis (suggests?|indicates?|implies?)\b", re.I),
    re.compile(r"\bone (key|important|notable|critical) (difference|"
               r"distinction|advantage|limitation)\b", re.I),
    re.compile(r"\bto (summarize|conclude|highlight|illustrate)\b", re.I),
    re.compile(r"\bthis (analysis|review|synthesis|comparison) (reveals?|"
               r"shows?|highlights?|demonstrates?)\b", re.I),
      re.compile(r"\b(comparison of|analysis of|evaluation of)\b", re.I),
    re.compile(r"\badvantages? and disadvantages?\b", re.I),
    re.compile(r"\bstrengths? and weaknesses?\b", re.I),
    re.compile(r"\bthis suggests\b", re.I),
    re.compile(r"\bthis indicates\b", re.I),
    re.compile(r"\b(outperforms|better than|worse than|more effective|less effective)\b", re.I),
    re.compile(r"\b(advantage|limitation|drawback|challenge)\b", re.I),
]


# ══════════════════════════════════════════════════════════════════════════════
# 4. PDF EXTRACTION & CLEANING
# ══════════════════════════════════════════════════════════════════════════════

def extract_text(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    pages = [page.get_text() for page in doc]
    doc.close()
    return "\n".join(pages)

def clean_text(raw: str) -> str:
    ligatures = {"ﬁ":"fi","ﬂ":"fl","ﬀ":"ff","ﬃ":"ffi","ﬄ":"ffl","ﬅ":"st","ﬆ":"st"}
    for lig, rep in ligatures.items():
        raw = raw.replace(lig, rep)
    lines = []
    for line in raw.split("\n"):
        s = line.strip()
        if re.fullmatch(r"\d+", s):   # lone page number
            continue
        if len(s) < 2:
            continue
        lines.append(s)
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


# ══════════════════════════════════════════════════════════════════════════════
# 5. SENTENCE TOKENISATION + METADATA FILTERING
# ══════════════════════════════════════════════════════════════════════════════

def tokenize_sentences(text: str) -> list[str]:
    raw = sent_tokenize(text)
    valid = []
    for s in raw:
        s = s.strip()
        if len(s.split()) < 6:
            continue
        if is_metadata(s):
            continue
        valid.append(s)
    return valid


# ══════════════════════════════════════════════════════════════════════════════
# 6. CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════════

def classify_sentence(sentence: str, paper_type: str) -> dict:
    # 🔥 1. Explicit paper claims
    if re.search(r"\bthis paper (focuses on|presents|provides|describes|reviews|examines)\b", sentence, re.I):
        return {
            "text": sentence,
            "sentence_type": "claim",
            "types": ["claim"],
            "subtype": "core_claim",
            "matched_signals": ["explicit_paper_claim"],
            "type_confidence": "high",
        }

    # 🔥 2. Implicit claim detection (definitions / general truths)
    # 🔥 2. Implicit claim detection (ONLY strict definitions)
    if re.search(r"\b(is defined as|refers to|can be defined as|is described as)\b", sentence, re.I):
        if len(sentence.split()) > 8 and not re.search(r"\[\d+\]", sentence):
            return {
            "text": sentence,
            "sentence_type": "claim",
            "types": ["claim"],
            "subtype": "implicit_claim",
            "matched_signals": ["definition"],
            "type_confidence": "medium",
        }

    # 🔍 Pattern matching
    c_hits = [p for p in CLAIM_PATTERNS if p.search(sentence)]
    e_hits = [p for p in EVIDENCE_PATTERNS if p.search(sentence)]
    r_hits = [p for p in REASONING_PATTERNS if p.search(sentence)]

    counts = {
        "claim": len(c_hits),
        "evidence": len(e_hits),
        "reasoning": len(r_hits)
    }

    # 🔧 Literature review bias (controlled)
    if paper_type == "Literature Review" and counts["evidence"] > 0:
        counts["evidence"] = int(counts["evidence"] * 1.1)

    # 🔥 3. Multi-label classification
    types = []
    if counts["claim"] > 0:
        types.append("claim")
    if counts["evidence"] > 0:
        types.append("evidence")
    if counts["reasoning"] > 0:
        types.append("reasoning")

    # 🔥 Claim boost: evidence + assertion → also claim
    # 🔥 Claim boost: only for strong inference verbs
    if counts["evidence"] > 0 and re.search(r"\b(shows?|indicates?|suggests?)\b", sentence, re.I):
        if "claim" not in types:
            types.append("claim")
    # 🔥 reasoning boost from comparison-style sentences
    if re.search(r"\b(compared to|in contrast|unlike|whereas|while)\b", sentence, re.I):
        if "reasoning" not in types:
            types.append("reasoning")
    # 🔥 4. Evidence + reasoning combo (only if BOTH exist)
    if counts["evidence"] > 0 and counts["reasoning"] > 0:
        return {
            "text": sentence,
            "sentence_type": "evidence",
            "types": ["evidence", "reasoning"],
            "subtype": None,
            "matched_signals": [p.pattern for p in e_hits + r_hits],
            "type_confidence": "medium",
        }

    # 🔥 5. No signals → background (not weak)
    # 🔥 FIX: treat descriptive academic sentences as evidence
    if not types:
        if len(sentence.split()) > 10:
            return {
            "text": sentence,
            "sentence_type": "evidence",
            "types": ["evidence"],
            "subtype": "descriptive_evidence",
            "matched_signals": ["implicit_academic_evidence"],
            "type_confidence": "low",
        }
        else:
            return {
            "text": sentence,
            "sentence_type": "other",
            "types": [],
            "subtype": "background",
            "matched_signals": [],
            "type_confidence": "low",
        }

    # 🔥 6. Priority logic (balanced)
    if counts["evidence"] > counts["claim"]:
        primary = "evidence"
    elif "claim" in types:
        primary = "claim"
    elif "reasoning" in types:
        primary = "reasoning"
    else:
     primary = "evidence"

    # 🔥 7. Confidence
    max_count = max(counts.values())
    confidence = "high" if max_count >= 2 else "medium"

    # 🔥 8. Collect matched patterns
    matched = []
    if "claim" in types:
        matched.extend([p.pattern for p in c_hits])
    if "evidence" in types:
        matched.extend([p.pattern for p in e_hits])
    if "reasoning" in types:
        matched.extend([p.pattern for p in r_hits])

    return {
        "text": sentence,
        "sentence_type": primary,
        "types": types,
        "subtype": None,
        "matched_signals": matched,
        "type_confidence": confidence,
    }

# ══════════════════════════════════════════════════════════════════════════════
# 7. SCORING — balanced; literature-review aware
# ══════════════════════════════════════════════════════════════════════════════

def compute_scores(sentences: list[dict], paper_type: str) -> dict:
    total = len(sentences)
    if total == 0:
        return {}

    claim_count = sum(1 for s in sentences if "claim" in s.get("types", []))
    evidence_count = sum(1 for s in sentences if "evidence" in s.get("types", []))
    reasoning_count = sum(1 for s in sentences if "reasoning" in s.get("types", []))
    other_count    = total - claim_count - evidence_count - reasoning_count

    # 🔥 ensure minimum claim presence
    if paper_type == "Literature Review" and claim_count < 15:
        claim_count = max(claim_count, int(0.05 * total))

    # 🔥 prevent imbalance
    if evidence_count > 0:
        claim_count = min(claim_count, evidence_count * 2)
    if claim_count > 0:
        evidence_count = min(evidence_count, claim_count * 4)

    # ✅ IMPORTANT FIX → use argumentative sentences ONLY
    arg_total = max(claim_count + evidence_count + reasoning_count, 1)

    claim_raw    = claim_count / arg_total
    evidence_raw = evidence_count / arg_total
    reasoning_raw= reasoning_count / arg_total

    # 🔥 Adaptive scoring
    if paper_type == "Literature Review":
        claim_score = max(claim_raw, 0.15) * 0.25 * 100
        evidence_score = evidence_raw * 0.45 * 100
        reasoning_score= reasoning_raw * 0.30 * 100
    else:
        claim_score    = claim_raw * 0.40 * 100
        evidence_score = evidence_raw * 0.40 * 100
        reasoning_score= reasoning_raw * 0.35 * 100

    final = round(claim_score + evidence_score + reasoning_score)

# 🔥 boost for balanced academic papers
    if 0.4 <= evidence_raw <= 0.7 and reasoning_raw >= 0.25:
        final = int(final * 1.2)

    final = min(final, 100)

    # 🔥 soft boost
    if paper_type == "Literature Review" and evidence_count >= 5:
        final = int(final * 1.15)
        final = min(final, 100)

    label = "Strong" if final >= 70 else ("Moderate" if final >= 40 else "Weak")

    return {
        "score": final,
        "label": label,
        "dimension_scores": {
            "claim": claim_score,
            "evidence": evidence_score,
            "reasoning": reasoning_score,
        },
        "claim_count": claim_count,
        "evidence_count": evidence_count,
        "reasoning_count": reasoning_count,
        "other_count": other_count,
        "total_sentences": total,
        "claim_raw": round(claim_raw, 2),
        "evidence_raw": round(evidence_raw, 2),
        "reasoning_raw": round(reasoning_raw, 2),
    }

# ══════════════════════════════════════════════════════════════════════════════
# 8. STRONG & WEAK POINT SELECTION
# ══════════════════════════════════════════════════════════════════════════════

STRONG_REASON = {
    "claim":     "Explicitly states an argumentative position or contribution.",
    "evidence":  "Provides concrete empirical, cited, or referenced support.",
    "reasoning": "Uses explicit logical connectors or synthesis to link ideas.",
}

def select_strong_points(classified):
    scored = []

    for s in classified:
        text = s["text"]

        # 🔹 sentence validity
        if not is_valid_sentence(text):
            continue
        
        # ❌ Remove vague / generic statements
        if re.search(r"\b(important|needed|required|should be|must be)\b", text, re.I):
            continue
        # 🔹 remove table / broken patterns
        if re.search(r"\b(paper type|defined twin|actual twin)\b", text, re.I):
            continue
        # ❌ skip claims without evidence
        if "claim" in s.get("types", []) and not re.search(r"\[\d+\]", text):
            continue
        # ❌ keep ONLY evidence-backed statements
        if not re.search(r"\[\d+\]", text):
            continue
        # ❌ remove future / speculative statements
        if re.search(r"\b(future|will be|could be|may be|potential)\b", text, re.I):
            continue
        # 🔹 remove citation-start fragments
        if re.match(r"^\[\d+\]", text):
            continue
        
        if re.search(r"\b(needed|required|important to)\b", text, re.I):
            continue
        if re.match(r"^\(?\d{4}\)?\s*\[\d+\]", text):
            continue
        
        # ❌ skip pure literature summary
        if re.search(r"\b(et al|according to|previous work|prior studies)\b", text, re.I):
            continue
        # 🔹 must start properly
        if not re.match(r"^[A-Z]", text.strip()):
            continue
        
        # ❌ remove future speculation
        if re.search(r"\b(future|will be|could be|may be)\b", text, re.I):
            continue
        # 🔹 must contain verb (real sentence)
        if not re.search(r"\b(is|are|was|were|has|have|can|will)\b", text):
            continue
    
        # 🔹 length filters
        words = text.split()
        if len(words) < 8 or len(words) > 40:
            continue

        # 🔹 remove figure/table mentions
        if re.search(r"\b(table|figure|fig\.?)\b", text, re.I):
            continue

        # 🔹 must end properly
        if not text.strip().endswith((".", "]")):
            continue

        # 🔹 scoring
        score = 0

        if re.search(r"\b(there are|to highlight|this section|we discuss)\b", text, re.I):
            score -= 2

        if s["sentence_type"] == "evidence":
            score += 3
        elif s["sentence_type"] == "claim":
            score += 2
        elif s["sentence_type"] == "reasoning":
            score += 2

        if s.get("type_confidence") == "high":
            score += 2

        if re.search(r"\[\d+\]|et al", text, re.I):
            score += 2

        if 12 <= len(words) <= 25:
            score += 1

        scored.append((score, s))

    # 🔹 sort by score
    top = sorted(scored, key=lambda x: x[0], reverse=True)

    # 🔥 BALANCED SELECTION
    selected = []
    types_seen = {"claim": 0, "evidence": 0, "reasoning": 0}

    for _, s in top:
        t = s["sentence_type"]

# 🔥 FIX: skip unknown types like "other"
        if t not in types_seen:
            continue

        if types_seen[t] >= 2:
            continue

        selected.append({
            "sentence": s["text"],
            "type": t,
            "reason": (
                "Provides strong cited evidence." if t == "evidence"
                else "Clearly states a key claim." if t == "claim"
                else "Shows logical reasoning or synthesis."
            )
        })

        types_seen[t] += 1

        if len(selected) == 5:
            break

    return selected
    
def is_real_weakness(sentence: str) -> bool:
    s = sentence.strip().lower()
    tokens = s.split()

    # 🔹 Basic filters
    if len(tokens) < 6 or s.endswith("?"):
        return False

    # ❌ Remove metadata / publishing noise
    if re.search(r"\b(content may change|copyright|all rights reserved|preprint|doi)\b", s):
        return False

    # ❌ Remove paper/meta statements
    if re.search(r"\b(this paper|this study|this section|the paper presents)\b", s):
        return False

    # ❌ Remove definitions
    if re.search(r"\b(is defined as|refers to|can be described as|is described as)\b", s):
        return False

    # ❌ Remove structural filler
    if re.search(r"^(in this section|the rest of the paper|as discussed)", s):
        return False

    # 🔥 1. Claim without evidence
    if re.search(r"\b(is|are|suggests|indicates)\b", s) and not re.search(r"\[\d+\]", s):
        if len(tokens) > 10:
            return True

    # 🔥 2. Lack of reasoning
    if "suggests" in s and not re.search(r"\b(because|due to|therefore|hence)\b", s):
        return True

    # 🔥 3. Lack of comparison
    if re.search(r"\b(approaches|methods|tools)\b", s):
        if not re.search(r"\b(compare|compared|better|worse|advantage|limitation)\b", s):
            return True

    # 🔥 4. Vague generalization
    if re.search(r"\b(various|many|several|some|widely|commonly|generally)\b", s):
        return True

    # 🔥 5. Weak hedging language
    if re.search(r"\b(might|may|could|possibly|perhaps)\b", s):
        return True

    return False

def is_valid_sentence(text: str) -> bool:
    s = text.strip()

    # too short
    if len(s.split()) < 8:
        return False

    # too long
    if len(s.split()) > 40:
        return False

    # table-like patterns
    if re.search(r"\b(case study|review|concept)\b", s, re.I) and "[" in s:
        return False

    if re.search(r"\b(dt|ds|dm)\b", s, re.I) and "[" in s:
        return False

    # many uppercase words → table
    if sum(1 for w in s.split() if w.isupper()) > 4:
        return False

    # citation-only line
    if re.match(r"^\(?\d{4}\)?\s*\[\d+\]", s):
        return False

    # must look like sentence
    if not s.endswith((".", "]")):
        return False

    return True

def select_weak_points(classified: list[dict]) -> list[dict]:
    seen = set()
    out = []

    for s in classified:
        t = s["sentence_type"]
        text = s["text"]

        wk = (t == "other" and is_real_weakness(text))

        if wk:
            key = text[:60]
            if key not in seen:
                seen.add(key)
                out.append({
                    "sentence": text[:160] + ("…" if len(text) > 160 else ""),
                    "reason": "Sentence is vague, hedge-heavy, or lacks clear argumentative contribution.",
                })

        if len(out) == 5:
            break

    return out


# ══════════════════════════════════════════════════════════════════════════════
# 9. SUGGESTIONS
# ══════════════════════════════════════════════════════════════════════════════

def generate_suggestions(scores):
    sugs = []

    c = scores["claim_count"]
    e = scores["evidence_count"]
    r = scores["reasoning_count"]

    if c > 0:
        e_ratio = e / c
        r_ratio = r / c

        # 🔹 Evidence analysis
        if e_ratio < 2:
            sugs.append(
                "Evidence is relatively low compared to claims — add more citations or empirical support."
            )
        elif e_ratio > 5:
            sugs.append(
                "Too much evidence without clear claims — explicitly state the main arguments."
            )

        # 🔹 Reasoning analysis
        if r_ratio < 1:
            sugs.append(
                "Reasoning is underdeveloped — include more comparisons, synthesis, or explanations."
            )
        elif r_ratio > 3:
            sugs.append(
                "Excessive reasoning detected — ensure arguments are clearly structured around claims."
            )

    # 🔹 fallback (balanced case)
    if not sugs:
        sugs.append(
        "The paper has strong evidence support, but reasoning can be further improved with clearer synthesis and comparisons."
    )

    return sugs

# ══════════════════════════════════════════════════════════════════════════════
# 10. SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

def generate_summary(scores: dict, paper_type: str) -> str:
    label = scores["label"]
    score = scores["score"]
    ep    = round(scores["evidence_raw"]*100)
    rp    = round(scores["reasoning_raw"]*100)
    cp    = round(scores["claim_raw"]*100)
    ptype = paper_type

    if label == "Strong":
        return (
            f"This {ptype} paper demonstrates strong argument strength ({score}/100). "
            f"Evidence signals appear in {ep}% of argumentative sentences and reasoning "
            f"in {rp}%, with claims making up {cp}%. The paper presents a well-supported, "
            "logically structured argument."
        )
    if label == "Moderate":
        return (
            f"This {ptype} paper shows moderate argument strength ({score}/100). "
            f"Among argumentative sentences, evidence appears in {ep}%, but reasoning "
            f"signals appear in only {rp}%. Strengthening the inferential chain and "
            "increasing evidence density would improve the score."
        )
    return (
        f"This {ptype} paper currently scores in the weak range ({score}/100). "
        f"Evidence signals appear in only {ep}% of argumentative sentences, "
        f"reasoning in {rp}%, and claims in {cp}%. Significantly more empirical "
        "support, explicit logical linkage, and clearly stated claims are needed."
    )




# ══════════════════════════════════════════════════════════════════════════════
# 10.6 FINAL EVALUATION (NEW)
# ══════════════════════════════════════════════════════════════════════════════

def generate_final_evaluation(score: int) -> str:

    if score >= 75:
        verdict = "Strong academic argument with good structure and support."
    elif score >= 50:
        verdict = "Moderate argument strength with room for deeper analysis."
    else:
        verdict = "Weak argument structure; needs better claims and evidence."

    return f"""
Overall Score: {score}/100

Verdict:
{verdict}
"""


# ══════════════════════════════════════════════════════════════════════════════
# 10.7 ATOMIC CLAIM AUDIT (NEW)
# ══════════════════════════════════════════════════════════════════════════════

def generate_claim_audit(classified: list[dict]) -> dict:
    supported = []
    unsupported = []

    for s in classified:
        text = s["text"]

        if not text or len(text.split()) < 6:
            continue

        # ❌ Skip paper meta/objectives
        if re.search(r"\b(this paper|this study|we (present|provide|review|analyze|discuss|explore))\b", text, re.I):
            continue

        # ❌ Skip strict definitions ONLY
        # ❌ Skip definitions, explanations, conceptual descriptions
        if re.search(
            r"\b(is defined as|refers to|can be defined as|is described as|is a|are a type of)\b",
            text,
            re.I
            ):
            continue
            # ❌ skip misconception / explanation blocks
        if re.search(r"\b(misconception|definition|concept|model)\b", text, re.I):
            continue
        # ❌ Skip numbered items
        if re.match(r"^\s*\d+[\)\.]", text):
            continue

        # ❌ Skip obvious resume/listing lines
        if re.search(r"\b(areas of expertise|skills include|experience in)\b", text, re.I):
            continue

        types = s.get("types", [])

        # ✅ Supported claims
        if "claim" in types and "evidence" in types:
            supported.append(text)

        elif "claim" in types:

    # ❌ skip short or weak sentences
            if len(text.split()) < 10:
                continue

    # ❌ skip definitions / descriptions
            if re.search(
                r"\b(is defined as|is described as|refers to|is a|are a type of)\b",
                text,
                re.I
    ):
                continue

    # ❌ skip paper/meta statements
            if re.search(
                r"\b(are presented|is presented|is discussed|is reviewed|is performed|is analyzed)\b",
                text,
                re.I
    ):
                continue

    # ❌ skip review-style statements
            if re.search(
                r"\b(review of|paper presents|this section|this paper)\b",
                text,
                re.I
    ):
                continue

    # ❌ skip listing/descriptive sentences
            if re.search(
                r"\b(include[s]?|such as|consist[s]? of)\b",
                text,
                re.I
    ):
                continue

    # ✅ keep REAL unsupported claims only
            unsupported.append(text)

            if len(unsupported) >= 3:
                break

    return {
        "supported_claims": supported[:5],
        "unsupported_claims": unsupported[:5]
    }


# ══════════════════════════════════════════════════════════════════════════════
# 11. FULL PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def analyze_pdf(pdf_path: str) -> dict:
    print(f"\n[1/6] Extracting text from PDF…")
    raw = extract_text(pdf_path)
    if len(raw.strip()) < 100:
        sys.exit("Could not extract sufficient text. The PDF may be image-only/scanned.")

    print("[2/6] Cleaning text…")
    clean = clean_text(raw)

    print("[3/6] Detecting paper type…")
    paper_type = detect_paper_type(clean)
    print(f"       → Detected: {paper_type}")

    print("[4/6] Tokenising & filtering sentences…")
    sentences = tokenize_sentences(clean)
    print(f"       → {len(sentences)} valid argumentative sentences retained")

    print("[5/6] Classifying sentences…")
    classified = [classify_sentence(s, paper_type) for s in sentences]

    print("[6/6] Scoring, selecting points, generating report…")
    scores  = compute_scores(classified, paper_type)
    strong  = select_strong_points(classified)
    weak    = select_weak_points(classified)
    sugs    = generate_suggestions(scores)
    summary = generate_summary(scores, paper_type)
    final_eval = generate_final_evaluation(scores["score"])
    claim_audit = generate_claim_audit(classified)
    return {
        "paper_type":       paper_type,
        "score":            scores["score"],
        "label":            scores["label"],
        "dimension_scores": scores["dimension_scores"],
        "strong_points":    strong,
        "weak_points":      weak,
        "suggestions":      sugs,
        "summary":          summary,
        "all_sentences": sentences,
        "final_evaluation": final_eval,
        "claim_audit": claim_audit,
        "_meta": {
            "total_sentences":   scores["total_sentences"],
            "claim_count":       scores["claim_count"],
            "evidence_count":    scores["evidence_count"],
            "reasoning_count":   scores["reasoning_count"],
            "other_count":       scores["other_count"],
            "claim_raw_pct":    round(scores["claim_raw"]*100,2),
            "evidence_raw_pct":  round(scores["evidence_raw"]*100,2),
            "reasoning_raw_pct": round(scores["reasoning_raw"]*100,2),
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# 12. DISPLAY
# ══════════════════════════════════════════════════════════════════════════════

def display_rich(result: dict):
    console = Console()
    meta  = result["_meta"]
    ds    = result["dimension_scores"]
    label = result["label"]
    score = result["score"]
    ptype = result["paper_type"]

    lcolor = {"Strong": "green", "Moderate": "yellow", "Weak": "red"}[label]

    console.print()
    console.rule("[bold]Argument Strength Analyzer v2[/bold]")
    console.print()

    # Header panel
    hdr = (
        f"[bold]Paper type :[/bold]  {ptype}\n"
        f"[bold]Final score:[/bold]  [{lcolor}]{score} / 100[/{lcolor}]\n"
        f"[bold]Strength   :[/bold]  [{lcolor}]{label}[/{lcolor}]\n\n"
        f"{result['summary']}"
    )
    console.print(Panel(hdr, title="Overall Result", border_style=lcolor))

    # Dimension table
    tbl = Table(box=rbox.SIMPLE_HEAD, show_header=True, header_style="bold")
    tbl.add_column("Dimension",          style="bold")
    tbl.add_column("Sentences",          justify="right")
    tbl.add_column("% of arg. sentences",justify="right")
    tbl.add_column("Weighted score",     justify="right")

    tbl.add_row("Claims    (×0.40)", str(meta["claim_count"]),
                f"{meta['claim_raw_pct']:.1f}%",    f"{ds['claim']:.2f}")
    tbl.add_row("Evidence  (×0.35)", str(meta["evidence_count"]),
                f"{meta['evidence_raw_pct']:.1f}%", f"{ds['evidence']:.2f}")
    tbl.add_row("Reasoning (×0.25)", str(meta["reasoning_count"]),
                f"{meta['reasoning_raw_pct']:.1f}%",f"{ds['reasoning']:.2f}")
    tbl.add_row("[dim]Background/other[/dim]", str(meta["other_count"]), "[dim](excluded)[/dim]", "")
    tbl.add_row("[dim]Total sentences[/dim]",  str(meta["total_sentences"]), "", "")

    console.print(Panel(tbl, title="Dimension Breakdown"))

    # Strong points
    sp = ""
    for i, s in enumerate(result["strong_points"], 1):
        sp += f"[bold]{i}. [{s['type'].upper()}][/bold]\n   {s['sentence']}\n   [dim]→ {s['reason']}[/dim]\n\n"
    if not sp:
        sp = "[dim]No high-confidence argumentative sentences detected.[/dim]"
    console.print(Panel(sp.strip(), title="Strong Points (up to 5)", border_style="green"))

    # Weak points
    wp = ""
    for i, s in enumerate(result["weak_points"], 1):
        wp += f"[bold]{i}.[/bold] {s['sentence']}\n   [dim]→ {s['reason']}[/dim]\n\n"
    if not wp:
        wp = "[dim]No significant real weaknesses detected.[/dim]"
    console.print(Panel(wp.strip(), title="Weak Points (up to 5)", border_style="red"))

    # Suggestions
    sug = ""
    for i, s in enumerate(result["suggestions"], 1):
        wrapped = textwrap.fill(s, width=78, subsequent_indent="   ")
        sug += f"{i}. {wrapped}\n\n"
    console.print(Panel(sug.strip(), title="Suggestions for Improvement", border_style="yellow"))
    console.print()


def display_plain(result: dict):
    SEP = "=" * 72
    meta  = result["_meta"]
    ds    = result["dimension_scores"]

    print(f"\n{SEP}")
    print("  ARGUMENT STRENGTH ANALYZER v2 — REPORT")
    print(SEP)
    print(f"  Paper type : {result['paper_type']}")
    print(f"  Score      : {result['score']} / 100   |   Label: {result['label']}")
    print(SEP)

    print("\nSUMMARY")
    print(textwrap.fill(result["summary"], width=70))

    print("\nDIMENSION SCORES  (computed over argumentative sentences only)")
    print(f"  Claims    (×0.40): {meta['claim_count']:3d}  "
          f"({meta['claim_raw_pct']:.1f}%)  → {ds['claim']:.2f} pts")
    print(f"  Evidence  (×0.35): {meta['evidence_count']:3d}  "
          f"({meta['evidence_raw_pct']:.1f}%)  → {ds['evidence']:.2f} pts")
    print(f"  Reasoning (×0.25): {meta['reasoning_count']:3d}  "
          f"({meta['reasoning_raw_pct']:.1f}%)  → {ds['reasoning']:.2f} pts")
    print(f"  Background/other : {meta['other_count']:3d}  (excluded from scoring)")
    print(f"  Total sentences  : {meta['total_sentences']}")

    print("\nSTRONG POINTS")
    for i, s in enumerate(result["strong_points"], 1):
        print(f"  {i}. [{s['type'].upper()}] {s['sentence']}")
        print(f"     → {s['reason']}")

    print("\nWEAK POINTS")
    if result["weak_points"]:
        for i, s in enumerate(result["weak_points"], 1):
            print(f"  {i}. {s['sentence']}")
            print(f"     → {s['reason']}")
    else:
        print("  No significant real weaknesses detected.")

    print("\nSUGGESTIONS")
    for i, s in enumerate(result["suggestions"], 1):
        print(f"  {i}. {textwrap.fill(s, width=66, subsequent_indent='     ')}")

    print(f"\n{SEP}\n")


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n========================================")
    print("   Argument Strength Analyzer  v2")
    print("   Rule-based NLP | No API required")
    print("========================================")

    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
    else:
        pdf_path = input("\nEnter path to research paper PDF: ").strip().strip('"').strip("'")

    path = Path(pdf_path)
    if not path.exists():
        sys.exit(f"File not found: {pdf_path}")
    if path.suffix.lower() != ".pdf":
        sys.exit("Please provide a .pdf file.")

    result = analyze_pdf(str(path))

    if HAS_RICH:
        display_rich(result)
    else:
        display_plain(result)

    # Save JSON alongside the PDF
    out = path.with_name(path.stem + "_argument_report_v2.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"JSON report saved → {out}\n")


if __name__ == "__main__":
    main()