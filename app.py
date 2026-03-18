"""
DS Expert System — Interface Streamlit v2
Avec profil adaptatif, conseils personnalisés et génération de code.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from inference_engine.engine import DSExpertEngine
from nlp.extractor import FactExtractor
from utils.user_profile import save_project, save_feedback, get_user_profile, get_adaptive_tips, get_history
from utils.code_generator import CodeGenerator

st.set_page_config(page_title="DS Expert System", page_icon="🧠", layout="wide")

st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #0f1117 0%, #1a1f2e 100%); }
.rec-card { background:#1a2035; border-left:4px solid; border-radius:8px; padding:1rem; margin:.5rem 0; }
.rec-preprocessing { border-color:#4fc3f7; }
.rec-model         { border-color:#81c784; }
.rec-evaluation    { border-color:#ffb74d; }
.rec-deployment    { border-color:#ce93d8; }
.rec-problem       { border-color:#ef5350; }
.tip-card { background:#1e2d1e; border:1px solid #2d5a2d; border-radius:8px; padding:.8rem; margin:.4rem 0; color:#a5d6a7; }
.profile-card { background:#1a2035; border:1px solid #3d4a6b; border-radius:12px; padding:1.2rem; text-align:center; }
.trace-box { background:#0d1117; border:1px solid #30363d; border-radius:8px; padding:1rem;
             font-family:monospace; font-size:.8rem; color:#58a6ff; max-height:300px; overflow-y:auto; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center; padding:1.5rem 0;'>
    <h1 style='font-size:2.8rem; background:linear-gradient(90deg,#4fc3f7,#81c784,#ffb74d);
               -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
        🧠 DS Expert System
    </h1>
    <p style='color:#8892a4;'>Votre senior data scientist virtuel — raisonnement explicable + code généré</p>
</div>
""", unsafe_allow_html=True)

# ─── Session state ────────────────────────────────────────────────────────────
for k, v in [("result",None),("project_id",None),("facts",None),("tips",[])]:
    if k not in st.session_state: st.session_state[k] = v

engine    = DSExpertEngine()
extractor = FactExtractor()
codegen   = CodeGenerator()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 👤 Votre Profil")
    profile = get_user_profile()
    st.markdown(f"""
<div class='profile-card'>
    <div style='font-size:2rem;'>🏆</div>
    <div style='color:#4fc3f7;font-weight:700;font-size:1.1rem;'>{profile['experience_level']}</div>
    <div style='color:#8892a4;font-size:.85rem;margin-top:.3rem;'>{profile['total_projects']} projet(s)</div>
</div>""", unsafe_allow_html=True)
    if profile["total_projects"] > 0:
        st.markdown(f"**Spécialités :** {', '.join(profile['strengths']) or '—'}")
    st.markdown("---")
    st.markdown("### ⚙️ Mode Manuel")
    manual_mode = st.toggle("Activer", value=False)
    if manual_mode:
        n_samples   = st.number_input("Samples", 100, 10_000_000, 5000, 500)
        n_features  = st.number_input("Features", 1, 10000, 20)
        target_type = st.selectbox("Cible", ["categorical","numerical","none"])
        imbalance   = st.slider("Déséquilibre", 1.0, 20.0, 1.5)
        missing     = st.slider("Valeurs manquantes", 0.0, 1.0, 0.05)
        interp      = st.checkbox("Explicabilité requise", False)
        latency     = st.selectbox("Latence", ["real_time","batch"])

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Analyse","💻 Code Généré","📜 Historique","📖 Trace"])

COLORS = {
    "Type de Problème":    ("#ef5350","rec-problem"),
    "Prétraitement":       ("#4fc3f7","rec-preprocessing"),
    "Sélection du Modèle": ("#81c784","rec-model"),
    "Évaluation":          ("#ffb74d","rec-evaluation"),
    "Déploiement":         ("#ce93d8","rec-deployment"),
}

# ══ TAB 1 — ANALYSE ══════════════════════════════════════════════════════════
with tab1:
    col1, col2 = st.columns([1.2,1], gap="large")

    with col1:
        st.markdown("### 📝 Décrivez votre projet")
        EXAMPLES = {
            "Détection de fraude":  "Dataset de 50000 transactions bancaires, classification binaire pour détecter la fraude. Classes très déséquilibrées. Besoin d'un modèle explicable pour audit légal, API temps réel sur cloud AWS.",
            "Prédiction de prix":   "Prédire le prix de maisons avec 15000 exemples et 25 features. Distribution asymétrique. Batch quotidien.",
            "Segmentation clients": "Segmentation de 8000 clients sans étiquettes pour trouver des groupes naturels.",
            "Prévision ventes":     "Série temporelle de ventes journalières sur 3 ans. Prévision à 30 jours.",
            "Churn Telecom":        "Prédire si un client va résilier (churn). 20000 lignes, 40 features. Déséquilibre modéré.",
        }
        choice   = st.selectbox("💡 Exemples", ["— choisir —"] + list(EXAMPLES.keys()))
        default  = EXAMPLES.get(choice, "")
        user_text = st.text_area("Description", value=default, height=150,
                                 placeholder="Décrivez votre dataset, problème, contraintes...")

        if st.button("🚀 Analyser", use_container_width=True, type="primary"):
            if not user_text and not manual_mode:
                st.warning("Veuillez entrer une description.")
            else:
                with st.spinner("Raisonnement en cours..."):
                    if manual_mode:
                        facts = {
                            "target_type": target_type, "target_unique_values": 2,
                            "target_continuous": target_type=="numerical",
                            "n_samples": n_samples, "n_features": n_features,
                            "missing_values_ratio": missing, "feature_type": "numerical",
                            "skewness": 0.5, "algorithm_family": "tree",
                            "class_imbalance_ratio": imbalance,
                            "interpretability_required": interp, "latency_required": latency,
                            "outlier_ratio": 0.03, "unique_ratio": 0.02,
                            "has_datetime_index": False, "labeled": True,
                            "model_size": 100, "platform": "cloud"
                        }
                    else:
                        facts = extractor.extract(user_text)
                    result = engine.run(facts)
                    p      = get_user_profile()
                    tips   = get_adaptive_tips(result.facts, p)
                    pid    = save_project(user_text, result.facts, result.recommendations)
                    st.session_state.result     = result
                    st.session_state.facts      = result.facts
                    st.session_state.project_id = pid
                    st.session_state.tips       = tips
                    st.rerun()

    with col2:
        if st.session_state.result:
            result = st.session_state.result
            recs   = result.recommendations
            cats   = {}
            for r in recs: cats[r.category] = cats.get(r.category,0) + 1
            m1,m2,m3 = st.columns(3)
            m1.metric("Règles", len(recs))
            m2.metric("Phases", len(cats))
            m3.metric("Confiance", f"{sum(r.confidence for r in recs)/len(recs):.0%}" if recs else "—")
            fig = go.Figure(go.Pie(
                labels=list(cats.keys()), values=list(cats.values()), hole=0.55,
                marker_colors=["#ef5350","#4fc3f7","#81c784","#ffb74d","#ce93d8"],
            ))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#fff",
                              margin=dict(t=10,b=10,l=10,r=10), height=230,
                              legend=dict(font=dict(size=10)))
            st.plotly_chart(fig, use_container_width=True)
            with st.expander("🔎 Faits extraits"):
                st.dataframe(pd.DataFrame([(k,str(v)) for k,v in st.session_state.facts.items()],
                             columns=["Fait","Valeur"]), hide_index=True, use_container_width=True)
        else:
            st.markdown("<div style='text-align:center;padding:3rem;color:#4a5568;'><div style='font-size:3rem;'>🧠</div><p>Lancez une analyse</p></div>", unsafe_allow_html=True)

    if st.session_state.result:
        result = st.session_state.result
        if st.session_state.tips:
            st.markdown("### 🎯 Conseils Personnalisés")
            for tip in st.session_state.tips:
                st.markdown(f"<div class='tip-card'>{tip}</div>", unsafe_allow_html=True)
        st.markdown("---")
        st.markdown("## 📋 Recommandations")
        for cat, (color, css) in COLORS.items():
            cat_recs = [r for r in result.recommendations if r.category==cat]
            if not cat_recs: continue
            st.markdown(f"### <span style='color:{color}'>● {cat}</span>", unsafe_allow_html=True)
            for rec in cat_recs:
                bar = "█"*int(rec.confidence*10) + "░"*(10-int(rec.confidence*10))
                st.markdown(f"""
<div class='rec-card {css}'>
    <div style='display:flex;justify-content:space-between;'>
        <strong style='color:#e0e0e0;'>Règle {rec.rule_id}</strong>
        <span style='color:{color};font-size:.75rem;'>{bar} {rec.confidence:.0%}</span>
    </div>
    <p style='color:#81c784;margin:.3rem 0 .2rem;font-weight:600;'>→ {rec.action}</p>
    <p style='color:#9aa5b4;font-size:.88rem;margin:0;'>💡 {rec.explanation}</p>
</div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 💬 Ces recommandations vous ont-elles aidé ?")
        fb1, fb2, _ = st.columns([1,1,3])
        if fb1.button("👍 Utile"):
            save_feedback(st.session_state.project_id, 1)
            st.success("Merci !")
        if fb2.button("👎 À améliorer"):
            save_feedback(st.session_state.project_id, 0)
            st.info("Feedback enregistré.")

# ══ TAB 2 — CODE ══════════════════════════════════════════════════════════════
with tab2:
    if st.session_state.result:
        st.markdown("### 💻 Code Python Généré — Prêt à l'emploi")
        code = codegen.generate(st.session_state.result)
        st.code(code, language="python")
        st.download_button("⬇️ Télécharger (.py)", data=code,
                           file_name="ds_project_generated.py",
                           mime="text/x-python", use_container_width=True)
    else:
        st.info("Lancez une analyse pour générer le code.")

# ══ TAB 3 — HISTORIQUE ════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 📜 Historique des Projets")
    history = get_history(20)
    if history:
        df_h = pd.DataFrame(history)
        df_h["feedback"] = df_h["feedback"].map({1:"👍", 0:"👎", None:"—"})
        df_h.columns = ["ID","Date","Description","Type","Feedback"]
        st.dataframe(df_h, hide_index=True, use_container_width=True)
    else:
        st.info("Aucun projet analysé pour l'instant.")

# ══ TAB 4 — TRACE ════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 🔬 Trace de Raisonnement")
    if st.session_state.result:
        trace_html = "<br>".join(st.session_state.result.reasoning_trace)
        st.markdown(f"<div class='trace-box'>{trace_html}</div>", unsafe_allow_html=True)
    else:
        st.info("Lancez une analyse pour voir la trace.")