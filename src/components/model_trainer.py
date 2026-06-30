import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from src.entity.config_entity import ModelTrainerConfig
from src.logger import Logger
from src.exception import CustomException

_logger_obj = Logger('ModelTrainer')
logger = _logger_obj.get_logger()

class ModelTrainer:
    
    def __init__(self, transformed_data_path: str):
        """
        Initializes the trainer with the specific path to the transformed data.
        """
        self.config = ModelTrainerConfig()
        self.transformed_data_path = transformed_data_path

    def build_cnn_model(self):
        """
        Defines the CNN architecture for CIFAR-10.
        Now completely dynamic based on config_entity!
        """
        try:
            logger.info("Building CNN Architecture...")
            
            model = Sequential([
                # Block 1: Feature Extraction
                Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
                MaxPooling2D((2, 2)),
                
                # Block 2: Higher-level feature extraction
                Conv2D(64, (3, 3), activation='relu'),
                MaxPooling2D((2, 2)),
                
                # Block 3: Complex features
                Conv2D(64, (3, 3), activation='relu'),
                
                # Flatten to 1D vector
                Flatten(),
                
                # 🌟 NEW: Dense layer using your configurable dense_units!
                Dense(self.config.dense_units, activation='relu'),
                
                # Regularization (Dropout)
                Dropout(self.config.dropout_rate),
                
                # Output layer: 10 neurons
                Dense(self.config.num_classes, activation='softmax')
            ])
            
            logger.info("Model built successfully.")
            return model
            
        except Exception as e:
            raise CustomException(e, sys)

    def get_optimizer(self):
        """
        Dynamically configures the optimizer based on the config file.
        """
        opt_name = self.config.optimizer.lower()
        lr = self.config.learning_rate
        
        if opt_name == 'adam':
            return tf.keras.optimizers.Adam(learning_rate=lr)
        elif opt_name == 'sgd':
            return tf.keras.optimizers.SGD(learning_rate=lr)
        elif opt_name == 'rmsprop':
            return tf.keras.optimizers.RMSprop(learning_rate=lr)
        else:
            return tf.keras.optimizers.Adam(learning_rate=lr)

    def initiate_model_training(self):
        try:
            logger.info("=" * 50)
            logger.info("Model Training Started!")
            logger.info("=" * 50)

            # 1. Load the transformed data using the explicit path
            logger.info(f"Loading transformed data from {self.transformed_data_path}")
            
            if not os.path.exists(self.transformed_data_path):
                raise FileNotFoundError(f"Transformed data not found at {self.transformed_data_path}")
                
            data = np.load(self.transformed_data_path)
            x_train, y_train = data['x_train'], data['y_train']
            x_test, y_test = data['x_test'], data['y_test']

            # 2. Build and Compile the Model
            model = self.build_cnn_model()
            optimizer = self.get_optimizer()
            
            logger.info(f"Compiling model with {self.config.optimizer} optimizer and {self.config.loss_function} loss.")
            model.compile(
                optimizer=optimizer,
                loss=self.config.loss_function,
                metrics=self.config.metrics
            )

            # 3. Setup Early Stopping Callback
            early_stopping = EarlyStopping(
                monitor='val_loss', 
                patience=self.config.early_stopping_patience,
                restore_best_weights=True,
                verbose=1
            )

            # 4. Train the Model
            logger.info(f"Training for max {self.config.epochs} epochs with batch size {self.config.batch_size}...")
            
            history = model.fit(
                x_train, y_train,
                epochs=self.config.epochs,
                batch_size=self.config.batch_size,
                validation_data=(x_test, y_test),
                callbacks=[early_stopping],
                verbose=1 
            )

            # 5. Save the trained model
            os.makedirs(os.path.dirname(self.config.model_path), exist_ok=True)
            model.save(self.config.model_path)
            logger.info(f"Model successfully trained and saved to {self.config.model_path}")

            return self.config.model_path

        except Exception as e:
            raise CustomException(e, sys)