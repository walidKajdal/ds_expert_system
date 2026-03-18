"""
DS Expert System — Module NLP
Extrait automatiquement les faits depuis la description naturelle du projet.
"""

import re

# ─── Extracteur de faits ──────────────────────────────────────────────────────

class FactExtractor:
    """
    Analyse la description textuelle du projet data science
    et extrait les faits structurés pour le moteur d'inférence.
    """

    # ── Mots-clés pour chaque fait ────────────────────────────────────────────

    CLASSIFICATION_KEYWORDS = [
        "classification", "classer", "prédire la classe",
        "spam", "fraude", "détection", "diagnostique", "binaire", "multiclasse"
    ]
    REGRESSION_KEYWORDS = [
        "régression", "prédire le prix", "estimer", "valeur",
        "quantité", "montant", "prévision numérique", "continue"
    ]
    CLUSTERING_KEYWORDS = [
        "clustering", "segmentation", "grouper", "sans étiquette",
        "non supervisé", "trouver des groupes"
    ]
    TIMESERIES_KEYWORDS = [
        "série temporelle", "time series", "prévision", "forecast",
        "date", "heure", "mensuel", "journalier", "temporal"
    ]
    INTERPRETABILITY_KEYWORDS = [
        "explicable", "interprétable", "médical", "légal", "régulé",
        "audit", "comprendre pourquoi", "transparence"
    ]
    REALTIME_KEYWORDS = [
        "temps réel", "real-time", "milliseconde", "api", "streaming",
        "instantané", "en ligne"
    ]
    BATCH_KEYWORDS = [
        "batch", "lot", "nuit", "planifié", "périodique", "quotidien"
    ]

    # ── Extraction du type de cible ───────────────────────────────────────────

    def _detect_target_type(self, text: str) -> dict:
        text_lower = text.lower()
        facts = {}

        if any(k in text_lower for k in self.TIMESERIES_KEYWORDS):
            facts["has_datetime_index"] = True
            facts["target_type"] = "numerical"
            facts["target_continuous"] = True
        elif any(k in text_lower for k in self.CLUSTERING_KEYWORDS):
            facts["target_type"] = "none"
            facts["labeled"] = False
        elif any(k in text_lower for k in self.REGRESSION_KEYWORDS):
            facts["target_type"] = "numerical"
            facts["target_continuous"] = True
            facts["labeled"] = True
        elif any(k in text_lower for k in self.CLASSIFICATION_KEYWORDS):
            facts["target_type"] = "categorical"
            facts["labeled"] = True
            # Détection binaire vs multiclasse
            if "binaire" in text_lower or "deux classes" in text_lower or "oui/non" in text_lower:
                facts["target_unique_values"] = 2
            elif "multiclasse" in text_lower or "plusieurs classes" in text_lower:
                facts["target_unique_values"] = 5
            else:
                facts["target_unique_values"] = 2  # défaut : binaire
        else:
            facts["target_type"] = "categorical"
            facts["labeled"] = True
            facts["target_unique_values"] = 2

        return facts

    # ── Extraction du nombre de samples ──────────────────────────────────────

    def _detect_size(self, text: str) -> dict:
        facts = {}
        text_lower = text.lower()

        # Cherche des patterns comme "10000 lignes", "50k samples", "1 million"
        patterns = [
            (r"(\d+)\s*(million|m)\b", lambda m: int(m.group(1)) * 1_000_000),
            (r"(\d+)\s*k\b", lambda m: int(m.group(1)) * 1_000),
            (r"(\d[\d\s]*\d|\d)\s*(lignes|samples|observations|exemples|données)", 
             lambda m: int(m.group(1).replace(" ", ""))),
        ]
        for pattern, converter in patterns:
            match = re.search(pattern, text_lower)
            if match:
                facts["n_samples"] = converter(match)
                break

        if "n_samples" not in facts:
            if any(k in text_lower for k in ["petit", "peu de données", "limité"]):
                facts["n_samples"] = 500
            elif any(k in text_lower for k in ["grand", "beaucoup", "massif", "big data"]):
                facts["n_samples"] = 500_000
            else:
                facts["n_samples"] = 5_000  # défaut moyen

        # Features
        feat_match = re.search(r"(\d+)\s*(features|colonnes|variables|attributs)", text_lower)
        if feat_match:
            facts["n_features"] = int(feat_match.group(1))
        elif any(k in text_lower for k in ["haute dimension", "beaucoup de variables"]):
            facts["n_features"] = 150
        else:
            facts["n_features"] = 20

        return facts

    # ── Extraction des problèmes de données ──────────────────────────────────

    def _detect_data_quality(self, text: str) -> dict:
        facts = {}
        text_lower = text.lower()

        # Valeurs manquantes
        if any(k in text_lower for k in ["beaucoup de valeurs manquantes", "très incomplet"]):
            facts["missing_values_ratio"] = 0.35
        elif any(k in text_lower for k in ["valeurs manquantes", "nan", "null", "manquant"]):
            facts["missing_values_ratio"] = 0.15
        else:
            facts["missing_values_ratio"] = 0.02

        # Déséquilibre de classes
        if any(k in text_lower for k in ["déséquilibré", "déséquilibre", "fraude", "rare", "anomalie"]):
            facts["class_imbalance_ratio"] = 10
        else:
            facts["class_imbalance_ratio"] = 1.2

        # Outliers
        if any(k in text_lower for k in ["outliers", "aberrant", "anomalie"]):
            facts["outlier_ratio"] = 0.08
        else:
            facts["outlier_ratio"] = 0.02

        # Asymétrie
        if any(k in text_lower for k in ["asymétrique", "skewed", "log-normal"]):
            facts["skewness"] = 2.0
        else:
            facts["skewness"] = 0.5

        # Type de feature dominant
        if any(k in text_lower for k in ["texte", "nlp", "langage naturel"]):
            facts["feature_type"] = "text"
        elif any(k in text_lower for k in ["catégoriel", "catégories", "encodage"]):
            facts["feature_type"] = "categorical"
            facts["unique_ratio"] = 0.03
        else:
            facts["feature_type"] = "numerical"
            facts["unique_ratio"] = 0.01
            facts["algorithm_family"] = "tree"

        return facts

    # ── Extraction des contraintes ────────────────────────────────────────────

    def _detect_constraints(self, text: str) -> dict:
        facts = {}
        text_lower = text.lower()

        facts["interpretability_required"] = any(
            k in text_lower for k in self.INTERPRETABILITY_KEYWORDS
        )

        if any(k in text_lower for k in self.REALTIME_KEYWORDS):
            facts["latency_required"] = "real_time"
        elif any(k in text_lower for k in self.BATCH_KEYWORDS):
            facts["latency_required"] = "batch"
        else:
            facts["latency_required"] = "real_time"

        if any(k in text_lower for k in ["cloud", "aws", "gcp", "azure"]):
            facts["platform"] = "cloud"
        else:
            facts["platform"] = "local"

        facts["model_size"] = 100  # défaut
        facts["target_continuous"] = facts.get("target_continuous", False)
        facts["has_datetime_index"] = facts.get("has_datetime_index", False)
        facts["labeled"] = facts.get("labeled", True)

        return facts

    # ── Point d'entrée ────────────────────────────────────────────────────────

    def extract(self, text: str) -> dict:
        """Extrait tous les faits depuis la description naturelle."""
        facts = {}
        facts.update(self._detect_target_type(text))
        facts.update(self._detect_size(text))
        facts.update(self._detect_data_quality(text))
        facts.update(self._detect_constraints(text))
        return facts


# ─── Test rapide ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    extractor = FactExtractor()

    desc = """
    J'ai un dataset de 15000 lignes avec 30 features pour prédire 
    si un client va faire de la fraude ou non (classification binaire).
    Il y a des valeurs manquantes et les classes sont très déséquilibrées.
    Le modèle doit être explicable car c'est pour un contexte légal.
    Je veux une API temps réel sur le cloud.
    """

    facts = extractor.extract(desc)
    print("Faits extraits :")
    for k, v in facts.items():
        print(f"  {k}: {v}")