import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from pydantic import BaseModel

class ModelConfig(BaseModel):
    path: str
    scaler_path: str
    smote_path: str

class DataConfig(BaseModel):
    raw_path: str
    processed_path: str
    train_size: float
    val_size: float
    test_size: float
    random_state: int

class ApiConfig(BaseModel):
    host: str
    port: int

class StreamlitConfig(BaseModel):
    port: int

class TrainingConfig(BaseModel):
    epochs: int
    batch_size: int
    lstm_units: int
    dropout: float
    learning_rate: float

class FeaturesConfig(BaseModel):
    categorical: list[str]
    numerical: list[str]

class RiskConfig(BaseModel):
    low: list[float]
    medium: list[float]
    high: list[float]

class AppConfig(BaseModel):
    model: ModelConfig
    data: DataConfig
    api: ApiConfig
    streamlit: StreamlitConfig
    training: TrainingConfig
    features: FeaturesConfig
    risk_levels: RiskConfig

class ConfigManager:
    """Configuration manager for the application."""
    
    def __init__(self, config_path: str = None):
        if config_path is None:
            self.config_path = Path(__file__).parent.parent / "config.yaml"
        else:
            self.config_path = Path(config_path)
        self.config: Optional[AppConfig] = None
        self.load_config()
    
    def load_config(self) -> None:
        """Load and validate configuration from YAML file."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        
        with open(self.config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        self.config = AppConfig(**config_dict)
    
    def get(self) -> AppConfig:
        """Get the validated config."""
        if self.config is None:
            self.load_config()
        return self.config

# Global config instance
config = ConfigManager()
