import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from pathlib import Path
import joblib
from typing import Tuple, Optional
from utils.config import config

def generate_synthetic_data(n_samples: int = 10000) -> pd.DataFrame:
    """
    Generate synthetic traffic accident dataset.
    
    Features:
    - location: Urban, Suburban, Highway, Rural
    - hour: 0-23
    - day: Monday-Sunday
    - weather: Sunny, Cloudy, Rainy, Snowy, Foggy
    - traffic_density: Low, Medium, High
    - accident: 0 (no), 1 (yes) - target
    """
    np.random.seed(42)
    
    locations = np.random.choice(['Urban', 'Suburban', 'Highway', 'Rural'], n_samples, 
                               p=[0.4, 0.3, 0.2, 0.1])
    hours = np.random.randint(0, 24, n_samples)
    days = np.random.choice(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 
                           'Friday', 'Saturday', 'Sunday'], n_samples,
                          p=[0.15, 0.15, 0.15, 0.15, 0.2, 0.1, 0.1])
    weathers = np.random.choice(['Sunny', 'Cloudy', 'Rainy', 'Snowy', 'Foggy'], n_samples,
                              p=[0.5, 0.25, 0.15, 0.05, 0.05])
    traffic = np.random.choice(['Low', 'Medium', 'High'], n_samples, p=[0.3, 0.4, 0.3])
    
    # Generate realistic accident probability based on features
    accident_prob = (
        0.1 +  # base
        0.15 * (locations == 'Urban') +
        0.2 * (hours >= 17) +  # rush hour
        0.15 * (days == 'Friday') +
        0.25 * (weathers == 'Rainy') +
        0.1 * (weathers == 'Snowy') +
        0.2 * (traffic == 'High')
    )
    # Keep probabilities valid for binomial sampling.
    accident_prob = np.clip(np.nan_to_num(accident_prob, nan=0.1), 0.0, 1.0)
    
    accidents = np.random.binomial(1, accident_prob, n_samples)
    
    df = pd.DataFrame({
        'location': locations,
        'hour': hours,
        'day': days,
        'weather': weathers,
        'traffic_density': traffic,
        'accident': accidents
    })
    
    return df

def preprocess_data(df: pd.DataFrame, save_scaler: bool = True, 
                   save_encoders: bool = True) -> Tuple[pd.DataFrame, StandardScaler, dict]:
    """
    Complete data preprocessing pipeline.
    """
    df_processed = df.copy()
    
    # Handle missing values (minimal in synthetic data)
    df_processed = df_processed.fillna({
        'location': 'Urban',
        'day': 'Monday',
        'weather': 'Sunny',
        'traffic_density': 'Medium'
    })
    
    # Encode categorical variables
    label_encoders = {}
    categorical_features = config.get().features.categorical
    
    for col in categorical_features:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col])
        label_encoders[col] = le
    
    # Feature scaling
    scaler = StandardScaler()
    feature_cols = config.get().features.categorical + config.get().features.numerical + ['accident']
    df_processed[feature_cols] = scaler.fit_transform(df_processed[feature_cols])
    
    # Save artifacts
    if save_scaler:
        joblib.dump(scaler, config.get().model.scaler_path)
    if save_encoders:
        joblib.dump(label_encoders, config.get().model.smote_path.replace('smote', 'encoders'))
    
    return df_processed, scaler, label_encoders

def prepare_sequences(X: np.ndarray, y: np.ndarray, time_steps: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert data to LSTM sequences.
    """
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:(i + time_steps)])
        ys.append(y[i + time_steps])
    return np.array(Xs), np.array(ys)

def load_data(data_path: Optional[str] = None) -> pd.DataFrame:
    """Load processed data or generate if not exists."""
    data_cfg = config.get().data
    
    if data_path is None:
        data_path = data_cfg.processed_path
    
    path = Path(data_path)
    
    if path.exists():
        return pd.read_csv(path)
    
    # Generate and save data
    print("Generating synthetic dataset...")
    raw_df = generate_synthetic_data()
    raw_df.to_csv(Path(data_cfg.raw_path), index=False)
    
    processed_df, _, _ = preprocess_data(raw_df)
    processed_df.to_csv(path, index=False)
    
    print(f"Dataset saved: {path}")
    return processed_df
