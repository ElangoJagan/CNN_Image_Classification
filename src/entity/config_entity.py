from dataclasses import dataclass, field
from typing import List

@dataclass
class DataIngestionConfig:
    raw_data_path: str = 'data/raw/cifar10_data.npz'

@dataclass
class DataTransformationConfig:
    image_height: int = 32
    image_width: int = 32
    num_classes: int = 10

@dataclass
class ModelTrainerConfig:
    model_path: str = 'artifacts/model.keras'

    # Training Hyperparameters
    epochs: int = 3
    batch_size: int = 128
    num_classes: int = 10
    
    # 🌟 NEW: Configurable Dense Layer neurons
    dense_units: int = 64

    # Optimizer settings
    optimizer: str = 'adam'
    learning_rate: float = 0.001

    # Loss Function (Changed to 'sparse' to handle integer labels correctly)
    loss_function: str = 'sparse_categorical_crossentropy' 

    # Evaluation metrics — list
    metrics: List[str] = field(default_factory=lambda: ['accuracy'])

    # Regularization
    dropout_rate: float = 0.25

    # Early Stopping
    early_stopping_patience: int = 3