"""
Traffic Accident Prediction Model Training Pipeline
Run: python notebooks/train_model.py
"""
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from utils.data import load_data, preprocess_data, generate_synthetic_data
from utils.model import LSTMAccidentPredictor, get_risk_level
from utils.config import config
import joblib
import tensorflow as tf

print("🚀 Starting Traffic Accident Prediction Model Training...")
print("=" * 60)

# 1. Load/Generate Data
print("\n📊 1. Loading/Generating Dataset...")
df = load_data()
print(f"Dataset shape: {df.shape}")
print(f"Accident rate: {df['accident'].mean():.2%}")

# 2. EDA Visualization
plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
df['accident'].value_counts().plot(kind='bar')
plt.title('Accident Distribution')
plt.xticks(rotation=0)

plt.subplot(2, 3, 2)
df.groupby('hour')['accident'].mean().plot()
plt.title('Accident Rate by Hour')
plt.xlabel('Hour of Day')

plt.subplot(2, 3, 3)
df.groupby('location')['accident'].mean().plot(kind='bar')
plt.title('Accident Rate by Location')
plt.xticks(rotation=45)

plt.subplot(2, 3, 4)
df.groupby('weather')['accident'].mean().plot(kind='bar')
plt.title('Accident Rate by Weather')
plt.xticks(rotation=45)

plt.subplot(2, 3, 5)
df.groupby('traffic_density')['accident'].mean().plot(kind='bar')
plt.title('Accident Rate by Traffic Density')
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig('models/eda_analysis.png', dpi=300, bbox_inches='tight')
plt.show()
print("📈 EDA plots saved to models/eda_analysis.png")

# 3. Prepare features and target
feature_cols = config.get().features.categorical + config.get().features.numerical
X = df[feature_cols].values
y = df['accident'].values

print(f"\n🔄 2. Features shape: {X.shape}, Target shape: {y.shape}")

# 4. Initialize and train model
print("\n🤖 3. Training LSTM Model...")
predictor = LSTMAccidentPredictor()

# Build model
input_shape = (predictor.time_steps, X.shape[1])
predictor.build_model(input_shape)

# Train
history = predictor.train(X, y)
print("✅ Model training completed!")

# 5. Save model and artifacts
print("\n💾 4. Saving model and artifacts...")
predictor.save_model()

# Save training history
joblib.dump(history, config.get().model.path.replace('.joblib', '_history.joblib'))

print("\n📊 5. Model Summary:")
predictor.model.summary()

# 6. Test prediction on sample
sample_idx = np.random.randint(0, len(X))
sample_prob = predictor.predict(X[sample_idx:sample_idx+1])
risk = get_risk_level(sample_prob)

print(f"\n🧪 Sample Prediction:")
print(f"Probability: {sample_prob:.3f}")
print(f"Risk Level: {risk}")

print("\n🎉 Training pipeline completed successfully!")
print("\n📋 Next steps:")
print("1. Run: uvicorn api.main:app --reload")
print("2. Run: streamlit run frontend/dashboard.py")
