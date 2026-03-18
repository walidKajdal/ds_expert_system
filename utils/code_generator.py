"""
DS Expert System — Générateur de Code Python
Génère automatiquement du code ML prêt à l'emploi selon les recommandations.
"""

from inference_engine.engine import InferenceResult


class CodeGenerator:
    """
    À partir des recommandations du moteur d'inférence,
    génère un notebook/script Python complet et fonctionnel.
    """

    def generate(self, result: InferenceResult) -> str:
        recs = result.recommendations
        facts = result.facts

        # Récupérer les catégories actives
        categories = {r.category: r for r in recs}
        all_recs_by_cat = {}
        for r in recs:
            all_recs_by_cat.setdefault(r.category, []).append(r)

        problem_type = facts.get("problem_type", "Classification Binaire")
        n_samples = facts.get("n_samples", 1000)
        n_features = facts.get("n_features", 20)

        sections = []

        # ── En-tête ──────────────────────────────────────────────────────────
        sections.append(f'''# ============================================================
# 🧠 CODE GÉNÉRÉ PAR DS EXPERT SYSTEM
# Problème : {problem_type}
# Dataset   : ~{n_samples} samples, {n_features} features
# ============================================================

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")
''')

        # ── Imports selon les recommandations ─────────────────────────────────
        imports = self._build_imports(recs, problem_type)
        sections.append(imports)

        # ── Chargement des données ────────────────────────────────────────────
        sections.append('''
# ── 1. CHARGEMENT DES DONNÉES ─────────────────────────────────────────────────
# Remplacez le chemin par votre fichier réel
df = pd.read_csv("data.csv")

print(f"Shape : {df.shape}")
print(f"Types :\\n{df.dtypes}")
print(f"\\nValeurs manquantes :\\n{df.isnull().sum()}")
print(f"\\nAperçu :\\n{df.head()}")

# Séparation features / cible
TARGET_COLUMN = "target"  # ← Remplacez par votre colonne cible
X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]
''')

        # ── Prétraitement ─────────────────────────────────────────────────────
        sections.append(self._build_preprocessing(all_recs_by_cat))

        # ── Split ─────────────────────────────────────────────────────────────
        sections.append(self._build_split(all_recs_by_cat, n_samples))

        # ── Déséquilibre ──────────────────────────────────────────────────────
        if facts.get("class_imbalance_ratio", 1) > 5 and "Classification" in problem_type:
            sections.append('''
# ── 4. GESTION DU DÉSÉQUILIBRE DE CLASSES ────────────────────────────────────
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print(f"Après SMOTE — Distribution : {pd.Series(y_train_res).value_counts().to_dict()}")
X_train, y_train = X_train_res, y_train_res
''')

        # ── Modèle ────────────────────────────────────────────────────────────
        sections.append(self._build_model(recs, problem_type, facts))

        # ── Évaluation ────────────────────────────────────────────────────────
        sections.append(self._build_evaluation(problem_type, facts))

        # ── Explicabilité ─────────────────────────────────────────────────────
        if facts.get("interpretability_required"):
            sections.append('''
# ── 7. EXPLICABILITÉ (SHAP) ────────────────────────────────────────────────────
import shap

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Importance globale
shap.summary_plot(shap_values, X_test, plot_type="bar")

# Explication d\'une prédiction individuelle
shap.waterfall_plot(shap.Explanation(
    values=shap_values[0],
    base_values=explainer.expected_value,
    data=X_test.iloc[0]
))
''')

        # ── Sauvegarde du modèle ──────────────────────────────────────────────
        sections.append('''
# ── 8. SAUVEGARDE DU MODÈLE ───────────────────────────────────────────────────
import joblib

joblib.dump(model, "model.pkl")
joblib.dump(preprocessor, "preprocessor.pkl")
print("✅ Modèle et préprocesseur sauvegardés.")

# Pour recharger :
# model = joblib.load("model.pkl")
# preprocessor = joblib.load("preprocessor.pkl")
''')

        # ── Déploiement FastAPI ───────────────────────────────────────────────
        if facts.get("latency_required") == "real_time":
            sections.append('''
# ── 9. DÉPLOIEMENT FASTAPI (fichier séparé : serve.py) ───────────────────────
"""
from fastapi import FastAPI
import joblib, numpy as np
from pydantic import BaseModel

app = FastAPI()
model = joblib.load("model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

class InputData(BaseModel):
    features: list[float]

@app.post("/predict")
def predict(data: InputData):
    X = np.array(data.features).reshape(1, -1)
    X_processed = preprocessor.transform(X)
    prediction = model.predict(X_processed)[0]
    proba = model.predict_proba(X_processed)[0].tolist()
    return {"prediction": int(prediction), "probabilities": proba}

# Lancer : uvicorn serve:app --reload
"""
print("\\n✅ Pipeline complet généré avec succès par DS Expert System!")
''')

        return "\n".join(sections)

    # ── Helpers privés ────────────────────────────────────────────────────────

    def _build_imports(self, recs, problem_type: str) -> str:
        lines = ["# ── IMPORTS ──────────────────────────────────────────────────────────────────"]
        lines.append("from sklearn.pipeline import Pipeline")
        lines.append("from sklearn.preprocessing import StandardScaler, OneHotEncoder")
        lines.append("from sklearn.impute import SimpleImputer")
        lines.append("from sklearn.compose import ColumnTransformer")
        lines.append("from sklearn.model_selection import train_test_split, cross_val_score")

        actions = [r.action for r in recs]
        combined = " ".join(actions)

        if "Régression" in problem_type:
            lines.append("from sklearn.linear_model import Ridge, Lasso")
            lines.append("from sklearn.ensemble import RandomForestRegressor")
            lines.append("from xgboost import XGBRegressor")
            lines.append("from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score")
        else:
            lines.append("from sklearn.linear_model import LogisticRegression")
            lines.append("from sklearn.ensemble import RandomForestClassifier")
            lines.append("from xgboost import XGBClassifier")
            lines.append("from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix")

        if "SMOTE" in combined:
            lines.append("from imblearn.over_sampling import SMOTE")

        return "\n".join(lines)

    def _build_preprocessing(self, recs_by_cat: dict) -> str:
        prep_recs = recs_by_cat.get("Prétraitement", [])
        actions = [r.action for r in prep_recs]
        comments = []
        for r in prep_recs:
            comments.append(f"# Règle {r.rule_id}: {r.explanation}")

        comments_str = "\n".join(comments) if comments else "# Règles standard appliquées"

        return f'''
# ── 2. PRÉTRAITEMENT ─────────────────────────────────────────────────────────
{comments_str}

# Identifier les colonnes par type
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

# Pipeline numérique
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),  # Imputation médiane
    ("scaler", StandardScaler()),                    # Normalisation
])

# Pipeline catégoriel
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

# Assemblage
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_cols),
    ("cat", categorical_pipeline, categorical_cols),
])

print(f"Features numériques : {{numerical_cols}}")
print(f"Features catégorielles : {{categorical_cols}}")
'''

    def _build_split(self, recs_by_cat: dict, n_samples: int) -> str:
        eval_recs = recs_by_cat.get("Évaluation", [])
        use_kfold = any("K-Fold" in r.action for r in eval_recs)

        if use_kfold:
            return '''
# ── 3. VALIDATION CROISÉE (K-Fold) ───────────────────────────────────────────
# Petit dataset → K-Fold Cross Validation (k=10) recommandé
from sklearn.model_selection import StratifiedKFold
kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
# Le split sera fait lors de l\'évaluation du modèle
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train : {X_train.shape} | Test : {X_test.shape}")
'''
        else:
            return '''
# ── 3. SPLIT TRAIN / VALIDATION / TEST ───────────────────────────────────────
from sklearn.model_selection import train_test_split

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)
# → 60% train / 20% val / 20% test
print(f"Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")
'''

    def _build_model(self, recs, problem_type: str, facts: dict) -> str:
        n = facts.get("n_samples", 5000)
        imbalance = facts.get("class_imbalance_ratio", 1)
        is_regression = "Régression" in problem_type

        if is_regression:
            model_code = "XGBRegressor(n_estimators=200, learning_rate=0.05, random_state=42)"
        elif n < 1000:
            model_code = "LogisticRegression(max_iter=1000, random_state=42)"
        elif imbalance > 5:
            model_code = "XGBClassifier(n_estimators=200, scale_pos_weight={:.1f}, random_state=42)".format(imbalance)
        else:
            model_code = "XGBClassifier(n_estimators=200, learning_rate=0.05, random_state=42)"

        return f'''
# ── 5. CONSTRUCTION DU MODÈLE ─────────────────────────────────────────────────
model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", {model_code}),
])

# Entraînement
model_pipeline.fit(X_train, y_train)
model = model_pipeline  # alias
print("✅ Modèle entraîné.")
'''

    def _build_evaluation(self, problem_type: str, facts: dict) -> str:
        imbalance = facts.get("class_imbalance_ratio", 1)
        is_regression = "Régression" in problem_type

        if is_regression:
            return '''
# ── 6. ÉVALUATION ─────────────────────────────────────────────────────────────
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")
print(f"R²   : {r2:.4f}")
'''
        elif imbalance > 3:
            return '''
# ── 6. ÉVALUATION (classes déséquilibrées) ───────────────────────────────────
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
import matplotlib.pyplot as plt

y_pred      = model.predict(X_test)
y_pred_prob = model.predict_proba(X_test)[:, 1]

print("=== Classification Report ===")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC  : {roc_auc_score(y_test, y_pred_prob):.4f}")
print(f"PR-AUC   : {average_precision_score(y_test, y_pred_prob):.4f}")
# ⚠️ NE PAS utiliser l\'Accuracy seule avec des classes déséquilibrées !
'''
        else:
            return '''
# ── 6. ÉVALUATION ─────────────────────────────────────────────────────────────
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

y_pred      = model.predict(X_test)
y_pred_prob = model.predict_proba(X_test)[:, 1]

print("=== Classification Report ===")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC : {roc_auc_score(y_test, y_pred_prob):.4f}")
print(f"Confusion Matrix :\\n{confusion_matrix(y_test, y_pred)}")
'''