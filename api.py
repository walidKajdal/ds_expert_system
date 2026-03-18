"""
DS Expert System — API REST (FastAPI)
Expose le moteur d'inférence comme service web.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn

from inference_engine.engine import DSExpertEngine
from nlp.extractor import FactExtractor
from utils.user_profile import (
    save_project, save_feedback, get_user_profile,
    get_adaptive_tips, get_history
)

app = FastAPI(
    title="DS Expert System API",
    description="Système Expert pour Data Scientists — raisonnement explicable",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = DSExpertEngine()
extractor = FactExtractor()

# ─── Schemas ──────────────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    description: str
    manual_facts: Optional[dict] = None

class FeedbackRequest(BaseModel):
    project_id: int
    score: int  # 1 = utile, 0 = pas utile

class RecommendationOut(BaseModel):
    rule_id: str
    category: str
    action: str
    explanation: str
    confidence: float

class AnalyzeResponse(BaseModel):
    project_id: int
    facts: dict
    recommendations: list[RecommendationOut]
    adaptive_tips: list[str]
    reasoning_trace: list[str]

# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "online", "service": "DS Expert System", "version": "1.0.0"}

@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    """Analyse un projet data science et retourne les recommandations."""
    try:
        facts = req.manual_facts if req.manual_facts else extractor.extract(req.description)
        result = engine.run(facts)
        profile = get_user_profile()
        tips = get_adaptive_tips(result.facts, profile)
        project_id = save_project(req.description, result.facts, result.recommendations)

        return AnalyzeResponse(
            project_id=project_id,
            facts=result.facts,
            recommendations=[
                RecommendationOut(
                    rule_id=r.rule_id, category=r.category,
                    action=r.action, explanation=r.explanation,
                    confidence=r.confidence
                ) for r in result.recommendations
            ],
            adaptive_tips=tips,
            reasoning_trace=result.reasoning_trace
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/feedback")
def feedback(req: FeedbackRequest):
    """Enregistre le feedback de l'utilisateur sur une analyse."""
    if req.score not in [0, 1]:
        raise HTTPException(status_code=400, detail="Score doit être 0 ou 1")
    save_feedback(req.project_id, req.score)
    return {"status": "ok", "message": "Feedback enregistré"}

@app.get("/profile")
def profile():
    """Retourne le profil adaptatif de l'utilisateur."""
    return get_user_profile()

@app.get("/history")
def history(limit: int = 10):
    """Retourne l'historique des analyses."""
    return get_history(limit)

@app.get("/rules/summary")
def rules_summary():
    """Retourne un résumé des règles disponibles."""
    import json
    rules_path = os.path.join(os.path.dirname(__file__), "knowledge_base/rules.json")
    with open(rules_path) as f:
        rules = json.load(f)
    return {
        cat: len(rules[cat])
        for cat in rules
    }

# ─── Lancement ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)