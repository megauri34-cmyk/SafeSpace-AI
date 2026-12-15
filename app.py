import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, flash, redirect, render_template_string, request, url_for

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "safespace_history.db"
MODEL_PATH = BASE_DIR / "cyberbullying_model.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-secret-before-deployment")
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024

# The supplied model predicts these dataset categories.
CATEGORY_NAMES = {
    "age": "Age-based bullying",
    "ethnicity": "Ethnicity-based bullying",
    "gender": "Gender-based bullying",
    "not_cyberbullying": "No cyberbullying detected",
    "other_cyberbullying": "Other cyberbullying",
    "religion": "Religion-based bullying",
}
SAFE_CLASS = "not_cyberbullying"

OFFENSIVE_WORDS = {
    "idiot", "stupid", "loser", "moron", "fool", "ugly", "worthless",
    "pathetic", "useless", "pagal", "bewakoof", "gadha"
}
BULLYING_PHRASES = {
    "nobody likes you", "everyone hates you", "you deserve to be bullied",
    "go cry", "you are a loser", "you are worthless", "no one wants you here"
}
THREAT_PHRASES = {
    "i will hurt you", "i will kill you", "i will find you",
    "you will regret this", "i am going to hurt you"
}

def load_artifacts():
    """Load the model files shipped with this project."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None, "Model files were not found. Keep both .pkl files beside app.py."
    try:
        return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH), None
    except Exception as exc:
        return None, None, f"Could not load model files: {exc}"

model, vectorizer, MODEL_ERROR = load_artifacts()

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                comment TEXT NOT NULL,
                label TEXT NOT NULL,
                category TEXT NOT NULL,
                score INTEGER NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()

def get_history(limit=None):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        query = "SELECT * FROM analyses ORDER BY id DESC"
        if limit:
            query += " LIMIT ?"
            rows = conn.execute(query, (limit,)).fetchall()
        else:
            rows = conn.execute(query).fetchall()
        return [dict(row) for row in rows]

def get_stats():
    with sqlite3.connect(DB_PATH) as conn:
        total, safe, flagged = conn.execute("""
            SELECT COUNT(*),
                   COALESCE(SUM(CASE WHEN label='Likely Safe' THEN 1 ELSE 0 END), 0),
                   COALESCE(SUM(CASE WHEN label!='Safe' THEN 1 ELSE 0 END), 0)
            FROM analyses
        """).fetchone()
    return total, safe, flagged

def rule_signals(comment):
    text = comment.lower()
    words = set(re.findall(r"\b[\w']+\b", text))
    offensive = sorted(words.intersection(OFFENSIVE_WORDS))
    bullying = sorted(p for p in BULLYING_PHRASES if p in text)
    threats = sorted(p for p in THREAT_PHRASES if p in text)
    score = 0
    categories = []
    if offensive:
        score = max(score, min(35 + 10 * (len(offensive) - 1), 60))
        categories.append("Offensive language")
    if bullying:
        score = max(score, 70)
        categories.append("Direct bullying phrase")
    if threats:
        score = 100
        categories.append("Threatening language")
    return score, categories

def analyze_comment(comment):
    if model is None or vectorizer is None:
        raise RuntimeError(MODEL_ERROR or "Model is unavailable.")
    transformed = vectorizer.transform([comment])
    probabilities = model.predict_proba(transformed)[0]
    classes = list(model.classes_)
    probability_map = {str(label): float(prob) for label, prob in zip(classes, probabilities)}

    safe_probability = probability_map.get(SAFE_CLASS, 0.0)
    harmful_probability = max(0.0, 1.0 - safe_probability)
    predicted_class = str(classes[int(np.argmax(probabilities))])
    confidence = float(np.max(probabilities))
    category = CATEGORY_NAMES.get(predicted_class, predicted_class.replace("_", " ").title())

    rule_score, rule_categories = rule_signals(comment)
    score = int(round(max(harmful_probability * 100, rule_score)))
    if score >= 70:
        label, status = "High Risk", "danger"
    elif score >= 40:
        label, status = "Potentially Harmful", "warning"
    else:
        label, status = "Likely Safe", "safe"

    if rule_categories:
        category = ", ".join(rule_categories)
    elif predicted_class == SAFE_CLASS:
        category = "No cyberbullying detected"
    else:
        category = CATEGORY_NAMES.get(predicted_class, category)

    return {
        "label": label, "status": status, "score": score,
        "category": category, "confidence": round(confidence * 100, 1),
        "model_class": predicted_class,
        "note": "Risk score is a model-based screening indicator, not a certainty or calibrated probability."
    }

def save_analysis(comment, result):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO analyses (comment, label, category, score, confidence, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            comment, result["label"], result["category"], result["score"],
            result["confidence"], datetime.now().strftime("%d %b %Y, %I:%M %p")
        ))
        conn.commit()

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
:root{--burgundy:#5A1838;--wine:#793653;--rose:#C87591;--dusty:#E8B7C5;--cream:#FFF8F6;--text:#442638;--muted:#927D89;--border:#F0DCE3;--white:#fff}
*{box-sizing:border-box}body{margin:0;background:var(--cream);color:var(--text);font-family:'DM Sans',sans-serif}
.sidebar{position:fixed;inset:0 auto 0 0;width:252px;background:var(--burgundy);padding:30px 19px;color:#fff;display:flex;flex-direction:column;z-index:5}
.logo{font:700 27px 'Playfair Display',serif;margin:2px 8px 4px}.logo span{color:var(--dusty)}
.tagline{font-size:10px;letter-spacing:2px;color:#E8B7C5;margin:0 8px 38px}
.nav-title{font-size:10px;letter-spacing:2px;color:#D9A9BA;margin:20px 10px 10px}
.nav-link{display:flex;gap:12px;align-items:center;padding:12px 13px;margin:4px 0;border-radius:11px;text-decoration:none;color:#F4DCE5;font-size:14px;transition:.2s}
.nav-link:hover,.nav-link.active{background:#793653;color:#fff}.nav-icon{width:20px;text-align:center;font-size:17px}
.sidebar-footer{margin-top:auto;font-size:11px;line-height:1.7;color:#D9A9BA;padding:12px 8px}
.main{margin-left:252px;padding:30px 42px 45px;max-width:1600px}
.topbar{display:flex;justify-content:space-between;align-items:center;margin-bottom:25px;gap:15px}
.topbar h2{font:700 23px 'Playfair Display',serif;color:var(--burgundy);margin:0}
.topbar p{font-size:12px;color:var(--muted);margin:5px 0 0}
.profile{background:#F1DCE4;color:var(--burgundy);padding:9px 14px;border-radius:30px;font-size:11px;font-weight:700;white-space:nowrap}
.hero{background:linear-gradient(120deg,#5A1838,#914967);border-radius:22px;padding:36px;color:white;margin-bottom:24px;position:relative;overflow:hidden}
.hero:after{content:'♡';position:absolute;right:35px;top:10px;font-size:130px;color:#ffffff12}
.hero small{color:#F0C6D3;letter-spacing:2px;font-size:10px;font-weight:700}
.hero h1{font:700 clamp(27px,3vw,39px) 'Playfair Display',serif;margin:13px 0;line-height:1.2}
.hero p{color:#F5DDE6;max-width:570px;line-height:1.7;font-size:14px;margin:0}
.section-title{font:700 22px 'Playfair Display',serif;margin:27px 0 14px;color:var(--burgundy)}
.section-sub{font-size:13px;color:var(--muted);margin:-7px 0 16px}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-bottom:22px}
.card,.panel{background:white;border:1px solid var(--border);border-radius:16px;padding:21px;box-shadow:0 5px 20px #5A183808}
.card-label{color:var(--muted);font-size:12px}.card-value{color:var(--burgundy);font-size:30px;font-weight:700;margin-top:10px}
.card-note{font-size:11px;color:var(--muted);margin-top:4px}
.panel{padding:25px}.panel h3{font:700 19px 'Playfair Display',serif;color:var(--burgundy);margin:0 0 7px}
.muted{color:var(--muted);font-size:13px;line-height:1.65}
textarea{width:100%;min-height:145px;padding:16px;border:1px solid var(--border);border-radius:12px;resize:vertical;outline:none;font:14px 'DM Sans',sans-serif;color:var(--text);background:#FFFCFB}
textarea:focus{border-color:var(--rose);box-shadow:0 0 0 3px #C8759120}
.btn{display:inline-block;background:var(--burgundy);color:#fff;border:0;border-radius:9px;padding:12px 19px;cursor:pointer;font:600 13px 'DM Sans',sans-serif;text-decoration:none;margin-top:13px}
.btn:hover{background:var(--wine);color:white}.btn.secondary{background:#F1DCE4;color:var(--burgundy)}.btn.danger-btn{background:#9A2446}
.result{margin-top:20px;padding:21px;border-radius:14px;background:#FBF2F5;border:1px solid var(--border);border-left:5px solid var(--rose)}
.score{font-size:34px;font-weight:700;color:var(--burgundy);margin:4px 0}
.badge{display:inline-block;padding:6px 11px;border-radius:20px;font-size:11px;font-weight:700;margin:3px 3px 3px 0}
.safe{background:#E2F2E8;color:#286D45}.warning{background:#FFF0D9;color:#95600B}.danger{background:#F9DDE4;color:#9A2446}
table{width:100%;border-collapse:collapse;background:white;border-radius:12px;overflow:hidden;font-size:12px}
th,td{text-align:left;padding:13px 14px;border-bottom:1px solid var(--border);vertical-align:top}
th{background:#F8E9ED;color:var(--burgundy);font-weight:700}td{color:var(--text)}tr:last-child td{border-bottom:0}
.table-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:13px}
.empty{text-align:center;color:var(--muted);padding:30px}
.grid-two{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.flash{padding:12px 15px;background:#FFF0D9;color:#80530A;border-radius:10px;margin-bottom:14px;font-size:13px}
.feature-list{display:grid;grid-template-columns:repeat(2,1fr);gap:13px}
.feature{background:#fff;border:1px solid var(--border);border-radius:14px;padding:18px}
.feature b{display:block;color:var(--burgundy);margin-bottom:6px}.footer{text-align:center;margin-top:40px;color:var(--muted);font-size:11px}
@media(max-width:900px){.sidebar{width:72px;padding:20px 8px}.logo,.tagline,.nav-title,.nav-link span:not(.nav-icon),.sidebar-footer{display:none}.nav-link{justify-content:center;padding:13px 5px}.main{margin-left:72px;padding:22px 18px}.cards{grid-template-columns:1fr}.grid-two,.feature-list{grid-template-columns:1fr}.profile{display:none}}
@media(max-width:520px){.main{padding:16px 12px}.hero{padding:25px 21px}.topbar h2{font-size:20px}}
</style>
"""

SHELL = """
<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }} | SafeSpace AI</title>{{ css|safe }}</head><body>
<aside class="sidebar">
 <div class="logo">Safe<span>Space</span></div><div class="tagline">AI COMMENT PROTECTION</div>
 <div class="nav-title">WORKSPACE</div>
 <a class="nav-link {{ 'active' if page=='dashboard' else '' }}" href="{{ url_for('dashboard') }}"><span class="nav-icon">⌂</span><span>Dashboard</span></a>
 <a class="nav-link {{ 'active' if page=='analyze' else '' }}" href="{{ url_for('analyze') }}"><span class="nav-icon">⌕</span><span>Comment Analysis</span></a>
 <a class="nav-link {{ 'active' if page=='history' else '' }}" href="{{ url_for('history') }}"><span class="nav-icon">◈</span><span>Moderation History</span></a>
 <div class="nav-title">INFORMATION</div>
 <a class="nav-link {{ 'active' if page=='about' else '' }}" href="{{ url_for('about') }}"><span class="nav-icon">♡</span><span>About Project</span></a>
 <div class="sidebar-footer">Making digital spaces safer.<br>SafeSpace AI · 2026</div>
</aside>
<main class="main">
 <header class="topbar"><div><h2>{{ title }}</h2><p>Cyberbullying Detection &amp; Comment Analysis</p></div><div class="profile">✦ AI MODERATION SYSTEM</div></header>
 {% with messages=get_flashed_messages() %}{% for message in messages %}<div class="flash">{{ message }}</div>{% endfor %}{% endwith %}
 {% if model_error %}<div class="flash">{{ model_error }}</div>{% endif %}
 {{ body|safe }}
 <div class="footer">SafeSpace AI · Cyberbullying &amp; Comment Detection System</div>
</main></body></html>
"""

def page(title, page_name, body, **context):
    return render_template_string(SHELL, title=title, page=page_name, body=render_template_string(body, **context),
                                  css=CSS, model_error=MODEL_ERROR)

@app.route("/")
def dashboard():
    total, safe, flagged = get_stats()
    recent = get_history(5)
    body = """
    <section class="hero"><small>WELCOME TO SAFESPACE AI</small>
    <h1>Making online spaces<br>safer, one comment at a time.</h1>
    <p>Screen comments for cyberbullying patterns, understand potential risk, and encourage healthier digital conversations.</p>
    <a class="btn secondary" href="{{ url_for('analyze') }}">✦ Analyze a comment</a></section>
    <div class="section-title">Your Moderation Overview</div>
    <div class="cards">
      <div class="card"><div class="card-label">Total Comments Analyzed</div><div class="card-value">{{ total }}</div><div class="card-note">Saved in local history</div></div>
      <div class="card"><div class="card-label">Likely Safe</div><div class="card-value">{{ safe }}</div><div class="card-note">Lower-risk predictions</div></div>
      <div class="card"><div class="card-label">Flagged for Review</div><div class="card-value">{{ flagged }}</div><div class="card-note">Potentially harmful or high risk</div></div>
    </div>
    <div class="section-title">Recent Analysis</div>
    {% if recent %}<div class="table-wrap"><table><tr><th>Comment</th><th>Result</th><th>Risk</th><th>Analyzed at</th></tr>
    {% for item in recent %}<tr><td>{{ item.comment[:85] }}{% if item.comment|length>85 %}…{% endif %}</td><td><span class="badge {{ 'safe' if item.label=='Likely Safe' else ('danger' if item.label=='High Risk' else 'warning') }}">{{ item.label }}</span></td><td>{{ item.score }}/100</td><td>{{ item.created_at }}</td></tr>{% endfor %}
    </table></div>{% else %}<div class="panel empty">No comments analyzed yet. Start with Comment Analysis.</div>{% endif %}
    """
    return page("Dashboard", "dashboard", body, total=total, safe=safe, flagged=flagged, recent=recent)

@app.route("/analyze", methods=["GET", "POST"])
def analyze():
    result, comment = None, ""
    if request.method == "POST":
        comment = request.form.get("comment", "").strip()
        if not comment:
            flash("Please enter a comment before analyzing.")
        elif len(comment) > 5000:
            flash("Please keep the comment under 5,000 characters.")
        else:
            try:
                result = analyze_comment(comment)
                save_analysis(comment, result)
            except Exception as exc:
                flash(f"Analysis could not be completed: {exc}")
    body = """
    <div class="panel"><h3>Analyze a social media comment</h3>
    <p class="muted">Paste a comment below. SafeSpace AI will estimate its risk and identify the most likely category.</p>
    <form method="POST" action="{{ url_for('analyze') }}">
      <textarea name="comment" maxlength="5000" placeholder="Paste your comment here..." required>{{ comment }}</textarea>
      <div class="muted" style="text-align:right;margin-top:5px">Maximum 5,000 characters</div>
      <button class="btn" type="submit">✦ Analyze Comment</button>
    </form></div>
    {% if result %}<div class="result"><h3 style="color:#5A1838;margin-top:0">Analysis Result</h3>
      <span class="badge {{ result.status }}">{{ result.label }}</span>
      <div class="muted" style="margin-top:12px">Risk indicator</div><div class="score">{{ result.score }}/100</div>
      <div style="height:9px;background:#F0DCE3;border-radius:9px;overflow:hidden;max-width:520px"><div style="height:9px;width:{{ result.score }}%;background:#9A4267;border-radius:9px"></div></div>
      <p><b>Detected category:</b> {{ result.category }}</p>
      <p><b>Model confidence:</b> {{ result.confidence }}% for its top predicted class</p>
      <p class="muted">{{ result.note }}</p>
      <p class="muted">Please review flagged comments in context. Automated text classification can make mistakes.</p>
    </div>{% endif %}
    """
    return page("Comment Analysis", "analyze", body, result=result, comment=comment)

@app.route("/history")
def history():
    records = get_history()
    body = """
    <div class="section-title" style="margin-top:0">Moderation History</div>
    <p class="section-sub">Analysis records are stored locally and remain available after restarting the app.</p>
    {% if records %}<div style="display:flex;justify-content:flex-end;margin-bottom:12px"><form method="POST" action="{{ url_for('clear_history') }}" onsubmit="return confirm('Delete all moderation history? This cannot be undone.');"><button class="btn danger-btn" type="submit">Clear History</button></form></div>
    <div class="table-wrap"><table><tr><th>#</th><th>Comment</th><th>Classification</th><th>Category</th><th>Risk</th><th>Time</th></tr>
    {% for item in records %}<tr><td>{{ item.id }}</td><td style="min-width:220px">{{ item.comment[:150] }}{% if item.comment|length>150 %}…{% endif %}</td><td><span class="badge {{ 'safe' if item.label=='Likely Safe' else ('danger' if item.label=='High Risk' else 'warning') }}">{{ item.label }}</span></td><td>{{ item.category }}</td><td>{{ item.score }}/100</td><td>{{ item.created_at }}</td></tr>{% endfor %}
    </table></div>{% else %}<div class="panel empty">Your analysis history will appear here after you analyze comments.</div>{% endif %}
    """
    return page("Moderation History", "history", body, records=records)

@app.route("/history/clear", methods=["POST"])
def clear_history():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM analyses")
        conn.commit()
    flash("Moderation history has been cleared.")
    return redirect(url_for("history"))

@app.route("/about")
def about():
    body = """
    <section class="hero"><small>ABOUT THE PROJECT</small><h1>Safer conversations start with awareness.</h1>
    <p>SafeSpace AI is an educational cyberbullying and comment-screening prototype designed to help identify potentially harmful language.</p></section>
    <div class="section-title">Project Overview</div>
    <div class="panel"><p class="muted">The application uses a TF-IDF text vectorizer and a trained Logistic Regression classifier to categorize comments into the classes included in the supplied training model. A small supplementary phrase-based check highlights a few explicit harmful expressions.</p></div>
    <div class="section-title">Technology Stack</div>
    <div class="feature-list">
      <div class="feature"><b>Python &amp; Flask</b><span class="muted">Backend and web application routing.</span></div>
      <div class="feature"><b>Scikit-learn</b><span class="muted">TF-IDF text features and Logistic Regression classification.</span></div>
      <div class="feature"><b>SQLite</b><span class="muted">Local persistent moderation history.</span></div>
      <div class="feature"><b>HTML &amp; CSS</b><span class="muted">Responsive interface in burgundy, rose and dusty pink.</span></div>
    </div>
    <div class="section-title">Important Limitation</div>
    <div class="panel"><p class="muted">This is a screening aid, not a definitive judge of intent or context. Sarcasm, slang, spelling variations and multilingual comments may be misclassified. A human moderator should review important decisions. The displayed risk score is an indicator derived from model output and should not be interpreted as a calibrated probability.</p></div>
    """
    return page("About Project", "about", body)

@app.errorhandler(413)
def too_large(_error):
    flash("The submitted request was too large.")
    return redirect(url_for("analyze"))

@app.errorhandler(404)
def not_found(_error):
    return page("Page Not Found", "", '<div class="panel"><h3>Page not found</h3><a class="btn" href="/">Back to Dashboard</a></div>'), 404

init_db()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
