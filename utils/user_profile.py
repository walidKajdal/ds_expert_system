"""
DS Expert System — Module Profil Utilisateur Adaptatif
Mémorise les projets passés et adapte les recommandations au profil du data scientist.
"""

import json
import os
import sqlite3
from datetime import datetime
from collections import Counter

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/user_profile.db")

# ─── Initialisation DB ────────────────────────────────────────────────────────

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS projects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            description TEXT,
            facts TEXT,
            recommendations TEXT,
            feedback INTEGER DEFAULT NULL,
            problem_type TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS user_stats (
            key TEXT PRIMARY KEY,
            value TEXT
        )
    """)
    conn.commit()
    conn.close()

# ─── Sauvegarde d'un projet ───────────────────────────────────────────────────

def save_project(description: str, facts: dict, recommendations: list) -> int:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        INSERT INTO projects (created_at, description, facts, recommendations, problem_type)
        VALUES (?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        description,
        json.dumps(facts),
        json.dumps([{"rule_id": r.rule_id, "category": r.category,
                     "action": r.action, "explanation": r.explanation,
                     "confidence": r.confidence} for r in recommendations]),
        facts.get("problem_type", "unknown")
    ))
    project_id = c.lastrowid
    conn.commit()
    conn.close()
    return project_id

# ─── Feedback utilisateur ─────────────────────────────────────────────────────

def save_feedback(project_id: int, score: int):
    """score: 1 (utile) ou 0 (pas utile)"""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE projects SET feedback=? WHERE id=?", (score, project_id))
    conn.commit()
    conn.close()

# ─── Analyse du profil ────────────────────────────────────────────────────────

def get_user_profile() -> dict:
    """Calcule le profil du data scientist basé sur ses projets passés."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    rows = c.execute("SELECT facts, problem_type, feedback FROM projects").fetchall()
    conn.close()

    if not rows:
        return {"total_projects": 0, "experience_level": "débutant", "strengths": [], "weaknesses": []}

    problem_types = Counter()
    n_samples_list = []
    feedbacks = []

    for facts_json, prob_type, feedback in rows:
        facts = json.loads(facts_json)
        problem_types[prob_type] += 1
        n_samples_list.append(facts.get("n_samples", 0))
        if feedback is not None:
            feedbacks.append(feedback)

    total = len(rows)
    avg_samples = int(sum(n_samples_list) / len(n_samples_list)) if n_samples_list else 0
    satisfaction = (sum(feedbacks) / len(feedbacks) * 100) if feedbacks else None

    # Niveau d'expérience basé sur le nombre de projets
    if total < 3:
        level = "🌱 Débutant"
    elif total < 10:
        level = "📈 Intermédiaire"
    elif total < 25:
        level = "🔥 Avancé"
    else:
        level = "🏆 Expert"

    most_common = problem_types.most_common(2)
    strengths = [pt for pt, _ in most_common] if most_common else []

    return {
        "total_projects": total,
        "experience_level": level,
        "problem_type_distribution": dict(problem_types),
        "avg_dataset_size": avg_samples,
        "strengths": strengths,
        "satisfaction_rate": satisfaction,
    }

# ─── Recommandations adaptées au profil ──────────────────────────────────────

def get_adaptive_tips(facts: dict, profile: dict) -> list[str]:
    """Génère des conseils personnalisés selon l'historique de l'utilisateur."""
    tips = []

    if profile["total_projects"] == 0:
        tips.append("💡 Premier projet détecté ! Commencez par bien explorer vos données avec `df.describe()` et `df.info()`.")

    dist = profile.get("problem_type_distribution", {})
    current_type = facts.get("problem_type", "")

    if current_type and current_type not in dist:
        tips.append(f"🆕 C'est votre premier projet de type **{current_type}** — lisez bien la documentation sur les métriques spécifiques.")

    if facts.get("class_imbalance_ratio", 1) > 5:
        if "Classification" in " ".join(dist.keys()):
            tips.append("⚠️ Vous avez déjà rencontré des problèmes de déséquilibre. Pensez à valider SMOTE sur un fold séparé.")
        else:
            tips.append("⚠️ Déséquilibre détecté — ne jamais utiliser l'accuracy seule, préférez F1 et AUC-PR.")

    if facts.get("n_samples", 0) > profile.get("avg_dataset_size", 0) * 3:
        tips.append("📦 Dataset plus grand que votre moyenne habituelle — envisagez LightGBM pour la rapidité.")

    if facts.get("interpretability_required") and profile.get("total_projects", 0) > 3:
        tips.append("🔍 Vous avez de l'expérience — utilisez SHAP TreeExplainer pour des explications précises.")

    return tips

# ─── Historique formaté ───────────────────────────────────────────────────────

def get_history(limit: int = 10) -> list[dict]:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT id, created_at, description, problem_type, feedback
        FROM projects ORDER BY id DESC LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return [
        {"id": r[0], "date": r[1][:10], "description": r[2][:70] + "...",
         "problem_type": r[3], "feedback": r[4]}
        for r in rows
    ]