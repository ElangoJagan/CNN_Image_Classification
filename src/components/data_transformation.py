import os
import sys
import numpy as np

from src.entity.config_entity import DataTransformationConfig
from src.logger import Logger
from src.exception import CustomException

_logger_obj = Logger('DataTransformation')
logger = _logger_obj.get_logger()

class DataTransformation:
    
    # Direction B Engineering: Accept the path explicitly rather than hiding it in config
    def __init__(self, raw_data_path: str):
        """
        Initializes the transformation component with the specific path to the raw data.
        """
        self.config = DataTransformationConfig()
        self.raw_data_path = raw_data_path
        
    def load_raw_data(self):
        """
        Loads the raw numpy arrays from the explicitly provided raw_data_path.
        """
        try:
            logger.info(f"Loading raw data from: {self.raw_data_path}")
            
            # Defensive check: Ensure the file actually exists before trying to load it
            if not os.path.exists(self.raw_data_path):
                raise FileNotFoundError(f"The raw data file was not found at {self.raw_data_path}")
                
            data = np.load(self.raw_data_path)
            
            x_train = data['x_train']
            y_train = data['y_train']
            x_test = data['x_test']
            y_test = data['y_test']
            
            logger.info(f"Raw data loaded successfully. Train shape: {x_train.shape}")
            return x_train, y_train, x_test, y_test
            
        except Exception as e:
            raise CustomException(e, sys)
            
    def validate_and_normalize(self, x_train, x_test):
        """
        Validates the image dimensions for CIFAR-10 and scales pixels to 0.0 - 1.0.
        """
        try:
            expected_shape = (32, 32, 3) # Height x Width x Channels (RGB)
            
            logger.info("Validating image dimensions for CIFAR-10...")
            if x_train.shape[1:] != expected_shape:
                raise ValueError(f"Expected image shape {expected_shape}, but got {x_train.shape[1:]}.")
            
            if x_test.shape[1:] != expected_shape:
                raise ValueError(f"Expected test image shape {expected_shape}, but got {x_test.shape[1:]}.")
                
            logger.info("Validation passed. Normalizing pixel values...")
            
            # Convert to float32 and scale down from 0-255 to 0.0-1.0
            x_train_scaled = x_train.astype('float32') / 255.0
            x_test_scaled = x_test.astype('float32') / 255.0
            
            return x_train_scaled, x_test_scaled
            
        except Exception as e:
            raise CustomException(e, sys)
            
    def save_transformed_data(self, x_train, y_train, x_test, y_test):
        """
        Saves the processed data arrays back to the artifacts directory.
        """
        try:
            path = self.config.transformed_data_path
            os.makedirs(os.path.dirname(path), exist_ok=True)
            
            logger.info(f"Saving transformed data to {path}")
            np.savez(
                path, 
                x_train=x_train,
                y_train=y_train, 
                x_test=x_test,
                y_test=y_test
            )
            return path
            
        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self):
        """
        Orchestrates the individual steps within this specific component.
        """
        try:
            logger.info("=" * 50)
            logger.info("Data Transformation Started!")
            logger.info("=" * 50)
            
            # Step 1: Load using the passed variable path
            x_train, y_train, x_test, y_test = self.load_raw_data()
            
            # Step 2: Validate and scale
            x_train_scaled, x_test_scaled = self.validate_and_normalize(x_train, x_test)
            
            # Step 3: Save and return the output path
            transformed_path = self.save_transformed_data(x_train_scaled, y_train, x_test_scaled, y_test)
            
            logger.info("Data Transformation Completed Successfully!")
            return transformed_path
            
        except Exception as e:
            raise CustomException(e, sys)