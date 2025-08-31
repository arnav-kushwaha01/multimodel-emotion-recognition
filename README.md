# Multimodal Emotion Recognition

This project detects human emotions using three data modalities:
- **Audio** (speech features)
- **Video** (facial expressions)
- **Text** (transcripts or chat)

### 🔧 Setup
```bash
pip install -r requirements.txt
```

### 🚀 Run App
```bash
streamlit run app/app.py
```

### 📁 Project Structure
```
multimodal_emotion_recognition/
├── config.py
├── requirements.txt
├── README.md
├── models/
├── preprocessing/
├── utils/
├── train/
├── inference/
└── app/
```

### 🧠 Models
Each modality has an independent model, and the final decision is made by a **fusion model**.

### 📈 To Train
Place training scripts inside `train/` and update paths in `config.py` accordingly.

### ✅ Dependencies
See `requirements.txt`

### 📌 Note
- Video model uses `deepface`
- Text model uses `transformers`
- Audio features extracted using `librosa`

---
Built for Final Year Major Project — Publishable Level ✅