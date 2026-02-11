# ============================================================
# INTERFACE STREAMLIT ALLÉGÉE 
# ============================================================
# Objectif : Charger le CSV généré par Colab
#            Faire uniquement : Prédiction LSTM + Simulation Feux
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
import os
from datetime import datetime
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION PAGE
# ============================================================
st.set_page_config(
    page_title="Analyse Trafic Intelligent",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# STYLES CSS
# ============================================================
st.markdown("""
<style>
    .main-title {
        font-size: 2.8rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        margin: 0.5rem 0;
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        margin: 0.5rem 0;
    }
    
    .metric-label {
        font-size: 1rem;
        opacity: 0.95;
    }
    
    /* Feu de circulation */
    .traffic-light-box {
        background: #1e1e1e;
        padding: 25px;
        border-radius: 20px;
        width: 140px;
        margin: 20px auto;
        box-shadow: 0 8px 20px rgba(0,0,0,0.4);
    }
    
    .light {
        width: 90px;
        height: 90px;
        border-radius: 50%;
        margin: 18px auto;
        border: 4px solid #333;
        transition: all 0.4s ease;
    }
    
    .light.red { 
        background: #ff0000; 
        box-shadow: 0 0 40px #ff0000, inset 0 0 20px rgba(255,255,255,0.2);
    }
    .light.yellow { 
        background: #ffff00; 
        box-shadow: 0 0 40px #ffff00, inset 0 0 20px rgba(255,255,255,0.2);
    }
    .light.green { 
        background: #00ff00; 
        box-shadow: 0 0 40px #00ff00, inset 0 0 20px rgba(255,255,255,0.2);
    }
    .light.inactive { 
        background: #2a2a2a;
        box-shadow: inset 0 0 10px rgba(0,0,0,0.5);
    }
    
    .info-box {
        background: #041321;
        padding: 1.5rem;
        border-left: 5px solid #667eea;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    .success-box {
        background: #77ed93;
        color: #155724;
        padding: 1rem;
        border-radius: 8px;
        border-left: 5px solid #28a745;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# FONCTIONS UTILITAIRES
# ============================================================

@st.cache_resource
def load_lstm_model():
    """Charge le modèle LSTM et le scaler"""
    models = {}
    
    lstm_path = "lstm_traffic_model.keras"  # ou .h5
    scaler_path = "scaler.pkl"
    
    if os.path.exists(lstm_path):
        models['lstm'] = tf.keras.models.load_model(lstm_path)
    
    if os.path.exists(scaler_path):
        with open(scaler_path, "rb") as f:
            models['scaler'] = pickle.load(f)
    
    return models

def predict_traffic(df, lstm_model, scaler, look_back=15):
    """Prédit le trafic futur avec LSTM"""
    if len(df) < look_back + 10:
        return None, "Données insuffisantes (vidéo trop courte)"
    
    series = df['vehicles_visible'].values
    
    # Normaliser
    scaled = scaler.transform(series.reshape(-1, 1)).flatten()
    
    # Créer séquences
    X = []
    for i in range(len(scaled) - look_back):
        X.append(scaled[i:i + look_back])
    
    X = np.array(X).reshape(-1, look_back, 1)
    
    # Prédire
    y_pred_scaled = lstm_model.predict(X, verbose=0).flatten()
    y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    
    return y_pred, None

def get_light_state(vehicle_count, threshold_low, threshold_high):
    """Détermine l'état du feu"""
    if vehicle_count >= threshold_high:
        return "green", "🟢 FEU VERT", "Trafic dense — Priorité circulation"
    elif vehicle_count >= threshold_low:
        return "yellow", "🟡 FEU ORANGE", "Trafic modéré — Transition"
    else:
        return "red", "🔴 FEU ROUGE", "Trafic faible — Priorité piétons"

# ============================================================
# HEADER
# ============================================================

st.markdown('<h1 class="main-title">🚦 Système d\'Analyse du Trafic Intelligent</h1>', 
            unsafe_allow_html=True)

st.markdown("""
<div class="info-box">
    <b>Mode d'emploi :</b>
    <ol>
        <li>Traitez votre vidéo sur <b>Google Colab</b> (script fourni) pour générer le CSV</li>
        <li>Téléchargez le fichier <code>traffic_features.csv</code></li>
        <li>Uploadez-le ici pour l'analyse complète</li>
    </ol>
    <p style="margin-top: 1rem;">
        Avantage : Le traitement lourd (YOLO + Tracking) est déjà fait sur GPU !<br>
        Cette interface fonctionne <b>rapidement sur n'importe quel PC</b> (pas besoin de GPU)
    </p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# CHARGEMENT MODÈLES
# ============================================================

with st.spinner("Chargement des modèles IA..."):
    models = load_lstm_model()

col1, col2 = st.columns(2)
with col1:
    if 'lstm' in models:
        st.success("Modèle LSTM chargé")
    else:
        st.warning("Modèle LSTM non trouvé (prédiction désactivée)")

with col2:
    if 'scaler' in models:
        st.success("Scaler chargé")
    else:
        st.warning("Scaler non trouvé (prédiction désactivée)")

# ============================================================
# SIDEBAR — PARAMÈTRES
# ============================================================

st.sidebar.header("Configuration")

st.sidebar.markdown("""
### Paramètres des Feux

Définissez les seuils pour la simulation :
""")

threshold_low = st.sidebar.slider(
    "🔴 → 🟡 Seuil ROUGE → ORANGE",
    min_value=2,
    max_value=10,
    value=5,
    help="Nombre de véhicules pour passer du rouge à l'orange"
)

threshold_high = st.sidebar.slider(
    "🟡 → 🟢 Seuil ORANGE → VERT",
    min_value=8,
    max_value=25,
    value=12,
    help="Nombre de véhicules pour passer de l'orange au vert"
)

st.sidebar.markdown("---")
st.sidebar.info("""
**À propos :**

Ce système analyse les données de trafic
générées par le traitement vidéo sur Colab.

**Fonctionnalités :**
- Visualisation données trafic
- Prédiction LSTM
- Simulation feux intelligents
- Graphiques interactifs
""")

# ============================================================
# UPLOAD CSV
# ============================================================

st.header("1. Upload des Données Trafic")

uploaded_file = st.file_uploader(
    "Choisissez le fichier CSV généré par Colab",
    type=["csv"],
    help="Fichier traffic_features.csv contenant les indicateurs de trafic"
)

if uploaded_file is not None:
    
    # Charger le CSV
    try:
        df_traffic = pd.read_csv(uploaded_file)
        
        # Vérifier les colonnes requises
        required_cols = ['time_sec', 'vehicles_visible', 'unique_vehicles']
        if not all(col in df_traffic.columns for col in required_cols):
            st.error("Le fichier CSV ne contient pas les colonnes requises")
            st.stop()
        
        st.markdown("""
        <div class="success-box">
            <b>Fichier chargé avec succès !</b>
        </div>
        """, unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"Erreur lors du chargement : {e}")
        st.stop()
    
    # ============================================================
    # MÉTRIQUES GLOBALES
    # ============================================================
    
    st.header("2. Vue d'Ensemble")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Véhicules Max</div>
            <div class="metric-value">{int(df_traffic['vehicles_visible'].max())}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Moyenne</div>
            <div class="metric-value">{df_traffic['vehicles_visible'].mean():.1f}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Uniques Total</div>
            <div class="metric-value">{int(df_traffic['unique_vehicles'].sum())}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Durée Analysée</div>
            <div class="metric-value">{len(df_traffic)}s</div>
        </div>
        """, unsafe_allow_html=True)
    
    # ============================================================
    # GRAPHIQUES
    # ============================================================
    
    st.subheader("Évolution du Trafic")
    
    # Graphique principal
    st.line_chart(df_traffic.set_index('time_sec')['vehicles_visible'])
    
    # Graphiques complémentaires
    with st.expander("Graphiques Détaillés"):
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Véhicules Uniques (Cumulé)**")
            cumulative = df_traffic['unique_vehicles'].cumsum()
            st.line_chart(pd.DataFrame({
                'Temps (s)': df_traffic['time_sec'],
                'Uniques': cumulative
            }).set_index('Temps (s)'))
        
        with col2:
            if 'avg_speed_px_s' in df_traffic.columns:
                st.write("**Vitesse Moyenne**")
                st.line_chart(df_traffic.set_index('time_sec')['avg_speed_px_s'])
    
    # ============================================================
    # DONNÉES BRUTES
    # ============================================================
    
    with st.expander("Voir les Données Brutes"):
        st.dataframe(df_traffic, use_container_width=True)
        
        # Option de téléchargement
        csv = df_traffic.to_csv(index=False).encode('utf-8')
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        st.download_button(
            label="Re-télécharger CSV",
            data=csv,
            file_name=f"traffic_analysis_{timestamp}.csv",
            mime="text/csv"
        )
    
    # ============================================================
    # PRÉDICTION LSTM
    # ============================================================
    
    if 'lstm' in models and 'scaler' in models:
        
        st.header("3. Prédiction du Trafic (LSTM)")
        
        with st.spinner("Génération des prédictions..."):
            predictions, error = predict_traffic(
                df_traffic,
                models['lstm'],
                models['scaler']
            )
        
        if error:
            st.warning(error)
        else:
            # Préparer données pour graphique
            look_back = 15
            
            real_time = list(range(look_back, len(df_traffic)))
            real_values = df_traffic['vehicles_visible'].values[look_back:]
            
            pred_time = real_time[:len(predictions)]
            
            # Créer DataFrame combiné
            chart_data = pd.DataFrame({
                'Temps (s)': pred_time,
                'Réel': real_values[:len(predictions)],
                'Prédiction LSTM': predictions
            })
            
            st.line_chart(chart_data.set_index('Temps (s)'))
            
            # Métriques
            mae = np.mean(np.abs(real_values[:len(predictions)] - predictions))
            rmse = np.sqrt(np.mean((real_values[:len(predictions)] - predictions)**2))
            
            col1, col2, col3 = st.columns(3)
            col1.metric("MAE", f"{mae:.2f} véhicules")
            col2.metric("RMSE", f"{rmse:.2f}")
            col3.metric("Points Prédits", len(predictions))
            
            st.success(f"Prédiction générée avec succès (Précision : MAE = {mae:.2f})")
    
    # ============================================================
    # SIMULATION FEUX DE CIRCULATION
    # ============================================================
    
    st.header("4. Simulation Feux de Circulation Intelligents")
    
    st.markdown(f"""
    <div class="info-box">
        <b>Logique du système :</b>
        <ul>
            <li>🔴 <b>ROUGE</b> : &lt; {threshold_low} véhicules → Priorité piétons</li>
            <li>🟡 <b>ORANGE</b> : {threshold_low}-{threshold_high} véhicules → Transition</li>
            <li>🟢 <b>VERT</b> : &gt; {threshold_high} véhicules → Priorité circulation</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Sélecteur de temps
    selected_time = st.slider(
        "Choisir un moment à analyser",
        min_value=0,
        max_value=len(df_traffic) - 1,
        value=0,
        help="Déplacez le curseur pour voir l'état du feu à différents moments"
    )
    
    # Données du moment sélectionné
    current_count = df_traffic.iloc[selected_time]['vehicles_visible']
    light_color, light_emoji, light_desc = get_light_state(
        current_count,
        threshold_low,
        threshold_high
    )
    
    # Affichage
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### État Actuel")
        
        # Déterminer quelles lumières sont actives
        red_class = "red" if light_color == "red" else "inactive"
        yellow_class = "yellow" if light_color == "yellow" else "inactive"
        green_class = "green" if light_color == "green" else "inactive"
        
        st.markdown(f"""
        <div class="traffic-light-box">
            <div class="light {red_class}"></div>
            <div class="light {yellow_class}"></div>
            <div class="light {green_class}"></div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("### Détails du Moment")
        
        st.metric("Temps", f"{selected_time} secondes")
        st.metric("Véhicules Détectés", f"{current_count:.1f}")
        
        if 'unique_vehicles' in df_traffic.columns:
            st.metric("Véhicules Uniques", int(df_traffic.iloc[selected_time]['unique_vehicles']))
        
        st.markdown(f"""
        <div class="info-box">
            <h3>{light_emoji}</h3>
            <p style="font-size: 1.1rem; margin: 0;">{light_desc}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # ============================================================
    # TIMELINE DES ÉTATS
    # ============================================================
    
    st.subheader("Timeline des États du Feu")
    
    # Calculer l'état pour chaque seconde
    light_states = []
    for _, row in df_traffic.iterrows():
        color, _, _ = get_light_state(
            row['vehicles_visible'],
            threshold_low,
            threshold_high
        )
        # Convertir en valeur numérique
        state_val = {"red": 0, "yellow": 1, "green": 2}[color]
        light_states.append(state_val)
    
    # Créer DataFrame
    df_states = pd.DataFrame({
        'Temps (s)': df_traffic['time_sec'],
        'État Feu': light_states
    })
    
    # Graphique
    st.area_chart(df_states.set_index('Temps (s)'))
    
    # Statistiques des états
    st.subheader("Statistiques des États")
    
    total_seconds = len(light_states)
    red_count = light_states.count(0)
    yellow_count = light_states.count(1)
    green_count = light_states.count(2)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        red_pct = (red_count / total_seconds) * 100
        st.metric("🔴 Temps au Rouge", f"{red_pct:.1f}%", f"{red_count}s")
    
    with col2:
        yellow_pct = (yellow_count / total_seconds) * 100
        st.metric("🟡 Temps à l'Orange", f"{yellow_pct:.1f}%", f"{yellow_count}s")
    
    with col3:
        green_pct = (green_count / total_seconds) * 100
        st.metric("🟢 Temps au Vert", f"{green_pct:.1f}%", f"{green_count}s")

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem 0;">
    <p style="font-size: 1.3rem; font-weight: bold; margin-bottom: 0.5rem;">
        Système Intelligent d'Analyse du Trafic
    </p>
</div>
""", unsafe_allow_html=True)