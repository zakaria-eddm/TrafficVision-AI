# TrafficVision AI

**Système Intelligent de Détection, Suivi et Prédiction du Trafic Routier**

---

## Description

TrafficVision AI est un système complet d'analyse du trafic routier utilisant le deep learning pour :
- Détecter les véhicules en temps réel
- Suivre les véhicules individuellement
- Prédire l'évolution du trafic
- Simuler des feux de circulation intelligents

---

## Fonctionnalités

- **Détection d'objets** : YOLOv8s fine-tuné sur UA-DETRAC (mAP 98.9%)
- **Tracking multi-objets** : ByteTrack pour suivi en temps réel
- **Prédiction temporelle** : LSTM pour anticipation du trafic (MAE ~1.1)
- **Interface interactive** : Streamlit pour visualisation et analyse
- **Simulation feux** : Système adaptatif basé sur le flux détecté

---

## Technologies

**Deep Learning & Vision**
- YOLOv8 (Ultralytics)
- TensorFlow/Keras
- OpenCV
- Supervision (ByteTrack)

**Data Science**
- NumPy, Pandas
- Scikit-learn

**Interface**
- Streamlit

**Infrastructure**
- Google Colab (GPU T4)
- Python 3.10+

---

## Dataset

**UA-DETRAC** (University at Albany Detection and Tracking)
- 140k+ images de trafic urbain
- 3 classes : truck, car, bus
- Conditions variées (jour/nuit, météo)

---

## Installation Rapide

### 1. Cloner le projet
```bash
git clone https://github.com/zakaria-eddm/TrafficVision-AI.git
cd trafficvision-ai
```

### 2. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 3. Lancer l'interface
```bash
streamlit run app_streamlit_leger.py
```

---

## Structure du Projet

```
trafficvision-ai/
│
├── README.md
├── requirements.txt
│
├── colab_scripts/
│   ├── etape_07_finetuning.py       # Entraînement YOLO
│   ├── etape_12_prediction_LSTM.py  # Prédiction LSTM
│   └── colab_traitement_video.py    # Processing vidéo
│
├── models/
│   ├── best.pt                      # YOLO fine-tuné
│   ├── lstm_traffic_model.keras     # LSTM entraîné
│   └── scaler.pkl                   # Normaliseur
│
├── resultat/ 
│
├── csv/
│
└── app_streamlit_leger.py           # Interface principale
```

---

## Workflow

### **Phase 1 : Entraînement (Google Colab GPU)**
1. Fine-tuning YOLOv8s sur UA-DETRAC
2. Entraînement modèle LSTM
3. Export des modèles

### **Phase 2 : Traitement (Google Colab GPU)**
1. Upload vidéo de trafic
2. Détection YOLO + Tracking ByteTrack
3. Génération CSV avec indicateurs

### **Phase 3 : Analyse (PC Local)**
1. Upload CSV dans interface Streamlit
2. Prédiction LSTM
3. Simulation feux intelligents
4. Visualisation interactive

---

## Résultats

| Métrique | Valeur |
|----------|--------|
| **YOLO mAP50** | 98.9% |
| **YOLO Precision** | 97.4% |
| **YOLO Recall** | 96.8% |
| **LSTM MAE** | ~1.1 véhicules |
| **LSTM R²** | > 0.90 |

---

## Utilisation

### **Option 1 : Traitement complet sur Colab**
```python
# 1. Exécuter colab_traitement_video.py
# 2. Télécharger traffic_features.csv
# 3. Uploader CSV dans Streamlit
```

### **Option 2 : Interface locale uniquement**
```bash
# Avec CSV déjà généré
streamlit run app_streamlit_leger.py
# Uploader le CSV via l'interface
```


