"""
DS Expert System — Moteur d'Inférence (Chaînage Avant)
Raisonne sur les faits du dataset pour produire des recommandations.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Any

# ─── Structures de données ────────────────────────────────────────────────────

@dataclass
class Fact:
    name: str
    value: Any

@dataclass
class Recommendation:
    rule_id: str
    category: str
    action: str
    explanation: str
    confidence: float  # 0.0 → 1.0

@dataclass
class InferenceResult:
    facts: dict
    recommendations: list[Recommendation]
    reasoning_trace: list[str]  # Log du raisonnement étape par étape

# ─── Moteur d'Inférence ───────────────────────────────────────────────────────

class DSExpertEngine:
    """
    Moteur d'inférence par chaînage avant.
    À partir des faits (description du dataset/problème),
    il applique les règles et produit des recommandations expliquées.
    """

    def __init__(self, rules_path: str = None):
        if rules_path is None:
            base = os.path.dirname(os.path.abspath(__file__))
            rules_path = os.path.join(base, "../knowledge_base/rules.json")
        with open(rules_path, "r", encoding="utf-8") as f:
            self.rules = json.load(f)
        self.facts = {}
        self.recommendations = []
        self.trace = []

    # ── Chargement des faits ──────────────────────────────────────────────────

    def load_facts(self, facts: dict):
        """Charge les faits extraits du dataset/profil utilisateur."""
        self.facts = facts
        self.recommendations = []
        self.trace = ["=== DÉBUT DU RAISONNEMENT ==="]
        self.trace.append(f"Faits chargés : {list(facts.keys())}")

    # ── Évaluation des conditions ─────────────────────────────────────────────

    def _eval_condition(self, condition: str) -> bool:
        """Évalue une condition textuelle en la remplaçant par les faits."""
        try:
            expr = condition
            for key, val in self.facts.items():
                if isinstance(val, str):
                    expr = expr.replace(key, f"'{val}'")
                else:
                    expr = expr.replace(key, str(val))
            return bool(eval(expr))
        except Exception:
            return False

    def _match_dict_conditions(self, conditions: dict) -> bool:
        """Évalue des conditions sous forme de dictionnaire (rules de type PT)."""
        for key, constraint in conditions.items():
            fact_val = self.facts.get(key)
            if fact_val is None:
                return False
            if isinstance(constraint, dict):
                if "min" in constraint and fact_val < constraint["min"]:
                    return False
                if "max" in constraint and fact_val > constraint["max"]:
                    return False
            elif fact_val != constraint:
                return False
        return True

    # ── Phases d'inférence ────────────────────────────────────────────────────

    def _infer_problem_type(self):
        self.trace.append("\n[Phase 1] Détection du type de problème...")
        for rule in self.rules["problem_type_rules"]:
            if self._match_dict_conditions(rule["conditions"]):
                self.recommendations.append(Recommendation(
                    rule_id=rule["id"],
                    category="Type de Problème",
                    action=rule["recommendation"],
                    explanation=rule["explanation"],
                    confidence=0.95
                ))
                self.facts["problem_type"] = rule["recommendation"]
                self.trace.append(f"  ✅ Règle {rule['id']} déclenchée : {rule['recommendation']}")
                break

    def _infer_preprocessing(self):
        self.trace.append("\n[Phase 2] Recommandations de prétraitement...")
        for rule in self.rules["preprocessing_rules"]:
            if self._eval_condition(rule["condition"]):
                self.recommendations.append(Recommendation(
                    rule_id=rule["id"],
                    category="Prétraitement",
                    action=rule["action"],
                    explanation=rule["explanation"],
                    confidence=0.90
                ))
                self.trace.append(f"  ✅ Règle {rule['id']} : {rule['action']}")

    def _infer_model_selection(self):
        self.trace.append("\n[Phase 3] Sélection du modèle...")
        for rule in self.rules["model_selection_rules"]:
            if self._eval_condition(rule["condition"]):
                self.recommendations.append(Recommendation(
                    rule_id=rule["id"],
                    category="Sélection du Modèle",
                    action=rule["recommendation"],
                    explanation=rule["explanation"],
                    confidence=0.85
                ))
                self.trace.append(f"  ✅ Règle {rule['id']} : {rule['recommendation'][:60]}...")

    def _infer_evaluation(self):
        self.trace.append("\n[Phase 4] Stratégie d'évaluation...")
        for rule in self.rules["evaluation_rules"]:
            if self._eval_condition(rule["condition"]):
                action = rule.get("metric") or rule.get("validation", "")
                self.recommendations.append(Recommendation(
                    rule_id=rule["id"],
                    category="Évaluation",
                    action=action,
                    explanation=rule["explanation"],
                    confidence=0.92
                ))
                self.trace.append(f"  ✅ Règle {rule['id']} : {action[:60]}")

    def _infer_deployment(self):
        self.trace.append("\n[Phase 5] Stratégie de déploiement...")
        for rule in self.rules["deployment_rules"]:
            if self._eval_condition(rule["condition"]):
                self.recommendations.append(Recommendation(
                    rule_id=rule["id"],
                    category="Déploiement",
                    action=rule["recommendation"],
                    explanation=rule["explanation"],
                    confidence=0.80
                ))
                self.trace.append(f"  ✅ Règle {rule['id']} : {rule['recommendation'][:60]}...")

    # ── Point d'entrée principal ──────────────────────────────────────────────

    def run(self, facts: dict) -> InferenceResult:
        """Lance le moteur d'inférence complet sur les faits fournis."""
        self.load_facts(facts)
        self._infer_problem_type()
        self._infer_preprocessing()
        self._infer_model_selection()
        self._infer_evaluation()
        self._infer_deployment()
        self.trace.append("\n=== FIN DU RAISONNEMENT ===")
        self.trace.append(f"Total recommandations : {len(self.recommendations)}")
        return InferenceResult(
            facts=self.facts,
            recommendations=self.recommendations,
            reasoning_trace=self.trace
        )


# ─── Test rapide ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    engine = DSExpertEngine()

    sample_facts = {
        "target_type": "categorical",
        "target_unique_values": 2,
        "n_samples": 5000,
        "n_features": 25,
        "missing_values_ratio": 0.1,
        "feature_type": "numerical",
        "skewness": 0.8,
        "algorithm_family": "tree",
        "class_imbalance_ratio": 6,
        "interpretability_required": False,
        "latency_required": "real_time",
        "outlier_ratio": 0.02,
        "unique_ratio": 0.03,
        "has_datetime_index": False,
        "labeled": True,
        "target_continuous": False,
        "model_size": 100,
        "platform": "cloud"
    }

    result = engine.run(sample_facts)

    print("\n" + "="*60)
    print("       RÉSULTATS DU SYSTÈME EXPERT DS")
    print("="*60)
    for rec in result.recommendations:
        print(f"\n[{rec.category}] — Règle {rec.rule_id} (confiance: {rec.confidence:.0%})")
        print(f"  → {rec.action}")
        print(f"  💡 {rec.explanation}")

    print("\n\n--- TRACE DE RAISONNEMENT ---")
    for line in result.reasoning_trace:
        print(line)