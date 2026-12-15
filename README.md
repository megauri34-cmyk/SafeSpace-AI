# SafeSpace AI — Cyberbullying & Comment Detection

## Project files
Keep `app.py`, `cyberbullying_model.pkl`, and `tfidf_vectorizer.pkl` in the same folder.

## Setup (Windows)
1. Open this folder in VS Code.
2. Open Terminal → New Terminal.
3. (Recommended) Create a virtual environment:
   `py -m venv .venv`
   `.venv\\Scripts\\activate`
4. Install dependencies:
   `py -m pip install -r requirements.txt`
5. Run:
   `py app.py`
6. Open `http://127.0.0.1:5000` in your browser.

## Features
- Dashboard statistics and recent analysis
- Model-backed comment classification
- Risk indicator and predicted category
- Persistent local moderation history (SQLite)
- About page and responsive burgundy/rose theme

## Notes
- Both supplied `.pkl` model files must be beside `app.py`.
- The model was serialized with scikit-learn 1.6.1; the requirements pin that version for compatibility.
- This is an educational screening prototype. Automated predictions can be wrong and should be reviewed by a human.
- Do not expose this development app publicly without production security, authentication, HTTPS, and a strong `SECRET_KEY`.
