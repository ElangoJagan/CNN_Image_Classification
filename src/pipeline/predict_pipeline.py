import os
import sys
import numpy as np
import tensorflow as tf
from PIL import Image

from src.logger import Logger
from src.exception import CustomException

_logger_obj = Logger('PredictionPipeline')
logger = _logger_obj.get_logger()

class PredictionPipeline:
    def __init__(self, model_path: str = os.path.join("artifacts", "model.keras")):
        """
        Initializes the prediction pipeline by loading the trained model.
        """
        self.model_path = model_path
        
        # CIFAR-10 classes map integer outputs (0-9) to actual names
        self.class_names = [
            "Airplane", "Automobile", "Bird", "Cat", "Deer", 
            "Dog", "Frog", "Horse", "Ship", "Truck"
        ]

    def load_model(self):
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Trained model not found at {self.model_path}")
            
            logger.info(f"Loading model from {self.model_path}")
            model = tf.keras.models.load_model(self.model_path)
            return model
            
        except Exception as e:
            raise CustomException(e, sys)

    def preprocess_image(self, image_path):
        """
        Prepares a single raw image to match the format the CNN was trained on.
        """
        try:
            logger.info(f"Processing image for prediction: {image_path}")
            
            # 1. Open the image and ensure it is in RGB color format
            img = Image.open(image_path).convert('RGB')
            
            # 2. Resize to 32x32 pixels (CIFAR-10 format)
            img = img.resize((32, 32))
            
            # 3. Convert to numpy array and scale pixels to 0.0 - 1.0
            img_array = np.array(img).astype('float32') / 255.0
            
            # 4. Expand dimensions
            # The model expects a batch of images: (batch_size, height, width, channels)
            # Since we only have one image, we reshape (32, 32, 3) -> (1, 32, 32, 3)
            img_batch = np.expand_dims(img_array, axis=0)
            
            return img_batch
            
        except Exception as e:
            raise CustomException(e, sys)

    def predict(self, image_path):
        """
        Runs the full prediction workflow on a single image.
        """
        try:
            # Step 1: Preprocess the input image
            processed_image = self.preprocess_image(image_path)
            
            # Step 2: Load the trained model
            model = self.load_model()
            
            # Step 3: Get predictions
            logger.info("Running model prediction...")
            predictions = model.predict(processed_image)
            
            # predictions is an array of 10 probabilities. We want the index of the highest one.
            predicted_class_index = np.argmax(predictions[0])
            confidence = np.max(predictions[0]) * 100
            
            # Step 4: Map the index to the human-readable name
            predicted_label = self.class_names[predicted_class_index]
            
            logger.info(f"Prediction successful: {predicted_label} ({confidence:.2f}% confidence)")
            
            return {
                "label": predicted_label,
                "confidence": round(confidence, 2)
            }
            
        except Exception as e:
            raise CustomException(e, sys)