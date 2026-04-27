import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import numpy as np
import joblib
from pathlib import Path
from typing import Tuple, Dict, Any
from utils.config import config
from utils.data import prepare_sequences

class LSTMAccidentPredictor:
    """LSTM model for traffic accident prediction."""
    
    def __init__(self, time_steps: int = 12):
        self.time_steps = time_steps
        self.model = None
        self.scaler = None
        self.label_encoders = {}
        self.smote = None
        
    def build_model(self, input_shape: Tuple[int, int], num_classes: int = 1) -> Sequential:
        """Build LSTM model architecture."""
        model = Sequential([
            Input(shape=input_shape),
            LSTM(config.get().training.lstm_units, return_sequences=True),
            Dropout(config.get().training.dropout),
            LSTM(config.get().training.lstm_units // 2, return_sequences=False),
            Dropout(config.get().training.dropout),
            Dense(50, activation='relu'),
            Dropout(config.get().training.dropout),
            Dense(25, activation='relu'),
            Dense(num_classes, activation='sigmoid')  # Probability output
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=config.get().training.learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy', 'auc']
        )
        
        self.model = model
        return model
    
    def train(self, X: np.ndarray, y: np.ndarray, validation_split: float = 0.2,
              epochs: int = None, batch_size: int = None) -> Dict[str, Any]:
        """Train the model with SMOTE for imbalance handling."""
        if epochs is None:
            epochs = config.get().training.epochs
        if batch_size is None:
            batch_size = config.get().training.batch_size
        
        # Prepare sequences
        X_seq, y_seq = prepare_sequences(X, y, self.time_steps)
        
        # Apply SMOTE (reshape for SMOTE)
        smote = SMOTE(random_state=config.get().data.random_state)
        X_flat = X_seq.reshape(X_seq.shape[0], -1)
        X_resampled, y_resampled = smote.fit_resample(X_flat, y_seq)
        
        # Reshape back to 3D for LSTM
        X_resampled = X_resampled.reshape(-1, self.time_steps, X_seq.shape[2])
        
        # Train model
        history = self.model.fit(
            X_resampled, y_resampled,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=1
        )
        
        self.smote = smote
        
        return {
            'history': history.history,
            'smote': smote
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict accident probability."""
        if self.model is None:
            self.load_model()
        
        # Prepare sequences if needed
        if len(X.shape) == 2:
            # Create sequence from single sample by repeating
            X_seq = np.tile(X.reshape(1, -1), (self.time_steps, 1)).reshape(1, self.time_steps, -1)
        else:
            X_seq, _ = prepare_sequences(X, np.zeros(len(X)), self.time_steps)
            X_seq = X_seq[-1:]  # Last sequence
        
        prob = self.model.predict(X_seq, verbose=0)[0][0]
        return prob
    
    def save_model(self, model_path: str = None, scaler_path: str = None,
                  encoders_path: str = None, smote_path: str = None):
        """Save model and preprocessing artifacts."""
        if model_path is None:
            model_path = config.get().model.path
        
        self.model.save(model_path)
        joblib.dump(self.smote, smote_path or config.get().model.smote_path)
        
        print(f"Model saved to {model_path}")
    
    def load_model(self, model_path: str = None):
        """Load trained model and artifacts."""
        if model_path is None:
            model_path = config.get().model.path
        
        if Path(model_path).exists():
            self.model = tf.keras.models.load_model(model_path)
            self.smote = joblib.load(config.get().model.smote_path)
            print(f"Model loaded from {model_path}")
        else:
            raise FileNotFoundError(f"Model not found at {model_path}")
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Evaluate model performance."""
        y_pred_proba = self.predict(X_test)
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        return {
            'classification_report': classification_report(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'predictions': y_pred_proba
        }

def get_risk_level(probability: float) -> str:
    """Convert probability to risk level."""
    risk_levels = config.get().risk_levels
    if probability <= risk_levels.low[1]:
        return "Low"
    elif probability <= risk_levels.medium[1]:
        return "Medium"
    else:
        return "High"
