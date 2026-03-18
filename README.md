# 🧠 DS Expert System

> **Votre senior data scientist virtuel** — un système expert à base de règles qui analyse votre projet ML, raisonne étape par étape, et génère du code Python prêt à l'emploi.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?style=flat-square&logo=streamlit)](https://streamlit.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-green?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

---

## 📌 Présentation

La plupart des data scientists juniors perdent des heures à choisir le bon modèle, gérer le déséquilibre de classes, sélectionner les bonnes métriques ou structurer leur pipeline. Les LLMs répondent, mais ne **raisonnent** pas — ils ne disent pas **POURQUOI**.

**DS Expert System** est différent. C'est un système expert classique qui :

- 🗣️ **Comprend** votre projet depuis une description en langage naturel
- 🔗 **Raisonne** par chaînage avant en 5 phases (type de problème → prétraitement → modèle → évaluation → déploiement)
- 💡 **Explique** chaque recommandation avec la règle appliquée et sa justification
- 💻 **Génère** un script Python complet prêt à l'emploi
- 🎯 **S'adapte** à votre profil selon vos projets passés
- 🌲 **Visualise** l'arbre de décision en D3.js interactif

---

## 🚀 Démo rapide

```bash
# 1. Cloner le repo
git clone https://github.com/votre-username/ds-expert-system.git
cd ds-expert-system

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Lancer l'interface Streamlit
streamlit run app.py

# Ou lancer l'API REST
python api.py
```

Ouvrez ensuite `visualization/dashboard.html` dans votre navigateur pour la version interactive D3.js (aucune installation requise).

---

## 🏗️ Architecture

```
ds_expert_system/
│
├── app.py                        # Interface Streamlit (4 onglets)
├── api.py                        # API REST FastAPI
│
├── inference_engine/
│   └── engine.py                 # Moteur d'inférence — chaînage avant (5 phases)
│
├── knowledge_base/
│   └── rules.json                # 40+ règles ML structurées
│
├── nlp/
│   └── extractor.py              # Extraction de faits depuis texte naturel
│
├── utils/
│   ├── user_profile.py           # Profil adaptatif utilisateur (SQLite)
│   └── code_generator.py         # Générateur de code Python automatique
│
├── visualization/
│   └── dashboard.html            # Dashboard D3.js standalone (sans installation)
│
├── data/
│   └── user_profile.db           # Base SQLite (créée automatiquement)
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🧠 Comment ça fonctionne

### 1. Extraction des faits (NLP)

Le module NLP analyse votre description textuelle et extrait automatiquement les faits structurés :

```python
from nlp.extractor import FactExtractor

extractor = FactExtractor()
facts = extractor.extract("""
    Dataset de 50000 transactions bancaires, classification binaire
    pour détecter la fraude. Classes très déséquilibrées.
    Besoin d'un modèle explicable pour audit légal. API temps réel AWS.
""")
# → {'target_type': 'categorical', 'n_samples': 50000,
#    'class_imbalance_ratio': 10, 'interpretability_required': True, ...}
```

### 2. Moteur d'inférence (chaînage avant)

Le moteur parcourt 5 phases et déclenche les règles dont les conditions sont satisfaites :

```
[Phase 1] Détection du type de problème...
  ✅ Règle PT001 → Classification Binaire (confiance: 95%)

[Phase 2] Prétraitement...
  ✅ Règle PR002 → IMPUTE_MEDIAN (confiance: 90%)

[Phase 3] Sélection du modèle...
  ✅ Règle MS002 → Random Forest / XGBoost (confiance: 85%)
  ✅ Règle MS005 → SMOTE + class_weight='balanced' (confiance: 85%)
  ✅ Règle MS006 → SHAP TreeExplainer (confiance: 85%)

[Phase 4] Évaluation...
  ✅ Règle EV001 → F1-Score, ROC-AUC, PR-Curve (confiance: 92%)
  ✅ Règle EV005 → Train/Val/Test Split 60/20/20 (confiance: 92%)

[Phase 5] Déploiement...
  ✅ Règle DP001 → FastAPI + Docker + joblib/ONNX (confiance: 80%)
```

### 3. Code généré automatiquement

Le système produit un script Python complet adapté à vos recommandations :

```python
# ══════════════════════════════════════════════
# 🧠 Généré par DS Expert System
# Problème : Classification Binaire
# Dataset  : 50 000 samples, 35 features
# ══════════════════════════════════════════════

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import shap
# ... (pipeline complet, évaluation, SHAP, FastAPI)
```

---

## 📋 Règles disponibles

| Catégorie | Nombre de règles | Exemples |
|---|---|---|
| **Type de problème** | 5 | Classification, Régression, Clustering, Séries temporelles |
| **Prétraitement** | 8 | Imputation, Encoding, Normalisation, Outliers |
| **Sélection du modèle** | 6 | Choix selon n_samples, features, déséquilibre |
| **Évaluation** | 5 | Métriques, validation croisée, split strategy |
| **Déploiement** | 3 | FastAPI, Batch, Cloud MLOps |

---

## 🖥️ Interface

### Streamlit (`app.py`)

4 onglets :
- **🔍 Analyse** — description libre + sliders paramétriques + recommandations
- **💻 Code Généré** — script Python téléchargeable
- **📜 Historique** — tous vos projets passés avec feedback
- **🔬 Trace** — log complet du raisonnement du moteur

### API REST (`api.py`)

```bash
# Analyser un projet
POST /analyze
{
  "description": "50000 transactions, fraude, déséquilibré, temps réel"
}

# Enregistrer un feedback
POST /feedback
{"project_id": 1, "score": 1}

# Voir votre profil
GET /profile

# Historique des analyses
GET /history
```

### Dashboard D3.js (`visualization/dashboard.html`)

Application standalone, aucune installation. Ouvrir directement dans le navigateur.

- Arbre de décision interactif (zoom, pan, tooltips)
- Matrice des recommandations avec barres de confiance
- Code généré inline
- Trace de raisonnement colorée

---

## 👤 Profil adaptatif

Le système mémorise vos projets dans une base SQLite locale et adapte ses conseils :

```
🏆 Niveau : Avancé (12 projets analysés)
Spécialités : Classification Binaire, Régression
Satisfaction : 87%

💡 Conseil personnalisé :
"Vous avez déjà rencontré des problèmes de déséquilibre.
 Pensez à valider SMOTE sur un fold séparé."
```

---

## 🔧 Utilisation programmatique

```python
from inference_engine.engine import DSExpertEngine
from nlp.extractor import FactExtractor

engine    = DSExpertEngine()
extractor = FactExtractor()

# Depuis une description texte
facts  = extractor.extract("Mon projet de classification avec 10k samples...")
result = engine.run(facts)

# Afficher les recommandations
for rec in result.recommendations:
    print(f"[{rec.category}] {rec.rule_id} → {rec.action}")
    print(f"  💡 {rec.explanation} (confiance: {rec.confidence:.0%})")

# Afficher la trace de raisonnement
for line in result.reasoning_trace:
    print(line)
```

---

## 📦 Installation détaillée

### Prérequis

- Python 3.10+
- pip

### Dépendances

```bash
pip install -r requirements.txt
```

| Package | Version | Usage |
|---|---|---|
| `streamlit` | ≥ 1.32 | Interface utilisateur |
| `fastapi` + `uvicorn` | ≥ 0.110 | API REST |
| `plotly` | ≥ 5.18 | Graphiques Streamlit |
| `scikit-learn` | ≥ 1.4 | ML pipeline généré |
| `xgboost` | ≥ 2.0 | Modèles boostés |
| `imbalanced-learn` | ≥ 0.12 | SMOTE |
| `shap` | ≥ 0.44 | Explicabilité |
| `joblib` | ≥ 1.3 | Sérialisation modèles |

---

## 🗺️ Feuille de route

- [x] Phase 1 — Moteur d'inférence + base de règles (40+ règles)
- [x] Phase 2 — Module NLP + Profil adaptatif + Générateur de code
- [x] Phase 3 — Dashboard D3.js interactif + API REST

---

## 🤝 Contribuer

Les contributions sont les bienvenues, notamment :

- Ajouter de nouvelles règles dans `knowledge_base/rules.json`
- Améliorer le module NLP pour mieux extraire les faits
- Ajouter de nouveaux domaines (NLP, Computer Vision, Time Series avancé)
- Traduire l'interface

```bash
# Fork → Clone → Branche → PR
git checkout -b feature/nouvelles-regles-nlp
```

---

## 📄 Licence

MIT — libre d'utilisation, modification et distribution.

---

## 📞 Support

Pour toute question ou problème :
- 📧 Email: kajdalw@gmail.com
- 🐛 Issues: [GitHub Issues](https://github.com/walidKajdal/financial-portfolio-platform/issues)

---

## 👨‍💻 Auteur

Créé avec le concept de rendre le raisonnement ML **explicable**, **traçable** et **accessible** à tous les data scientists.

> *"Un bon système expert ne vous dit pas quoi faire — il vous explique pourquoi."*

Made with ❤️ by Walid