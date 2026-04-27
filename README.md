# Traffic Accident Prediction using Deep Learning

## 🎯 Overview
Production-ready end-to-end system that predicts road accident probability (0-1 score) using LSTM deep learning model. Features FastAPI backend, Streamlit frontend, synthetic dataset generation, and comprehensive data pipeline.

## 🛠️ Tech Stack
- **Backend**: FastAPI, TensorFlow (LSTM)
- **Frontend**: Streamlit
- **Data**: Pandas, Scikit-learn, Imbalanced-learn
- **Database**: SQLite
- **Visualization**: Matplotlib, Seaborn, Plotly

## 📦 Setup Instructions

1. **Clone/Navigate to project**:
   
```
   cd traffic-accident-prediction
   
```

2. **Create Python virtual environment** (Windows):
   
```
   python -m venv venv
   venv\Scripts\activate
   
```

3. **Install dependencies**:
   
```
   pip install -r requirements.txt
   
```

4. **(Optional) Train model** (generates data and trains LSTM):
   
```
   python notebooks/train_model.py
   
```

## 🚀 Run the Application

### Backend API (FastAPI)
```
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```
Visit: http://localhost:8000/docs

### Frontend Dashboard (Streamlit)
```
streamlit run frontend/dashboard.py
```
Visit: http://localhost:8501

## 📁 Project Structure
```
traffic-accident-prediction/
├── data/              # Datasets (raw, processed)
├── models/            # Saved models and artifacts
├── api/               # FastAPI backend
│   └── main.py
├── frontend/          # Streamlit dashboard
│   └── dashboard.py
├── notebooks/         # EDA and training
│   └── train_model.py
├── utils/             # Helpers (preprocessing, model utils)
├── config.yaml        # Configuration
├── requirements.txt
└── README.md
```

## 🔗 API Endpoints
- `POST /predict`: Predict accident probability
  
```json
  {
    "location": "Highway",
    "hour": 18,
    "day": "Friday",
    "weather": "Rainy",
    "traffic_density": "High"
  }
  
```

## 🧪 Sample Usage
1. Start API server
2. Run Streamlit dashboard
3. Input features → Get risk prediction + visualizations

## 📊 Model Details
- **LSTM** for time-series accident prediction
- Handles imbalanced data with SMOTE
- Features: location, time, weather, traffic density
- Output: Probability score (0-1) + Risk level

## 🐳 Docker (Bonus)
```bash
docker build -t traffic-prediction .
docker run -p 8000:8000 -p 8501:8501 traffic-prediction
```

## 🤝 Contributing
Fork → Changes → PR
