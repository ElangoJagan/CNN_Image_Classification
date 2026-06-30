import sys
from src.logger import Logger
from src.exception import CustomException

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

_logger_obj = Logger('TrainPipeline')
logger = _logger_obj.get_logger()

class TrainPipeline:
    def __init__(self):
        pass

    def run_pipeline(self):
        """
        Executes the end-to-end Machine Learning training pipeline.
        """
        try:
            logger.info("=" * 60)
            logger.info("🚀 STARTING TRAINING PIPELINE 🚀")
            logger.info("=" * 60)
            
            # Stage 1: Ingestion
            logger.info(">>> STAGE 1: DATA INGESTION <<<")
            ingestion = DataIngestion()
            raw_data_path = ingestion.initiate_data_ingestion()
            
            # Stage 2: Transformation
            logger.info(">>> STAGE 2: DATA TRANSFORMATION <<<")
            transformation = DataTransformation(raw_data_path=raw_data_path)
            transformed_data_path = transformation.initiate_data_transformation()
            
            # Stage 3: Model Training
            logger.info(">>> STAGE 3: MODEL TRAINING <<<")
            trainer = ModelTrainer(transformed_data_path=transformed_data_path)
            final_model_path = trainer.initiate_model_training()
            
            logger.info("=" * 60)
            logger.info("✅ TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info("=" * 60)
            
        except Exception as e:
            logger.error("❌ TRAINING PIPELINE FAILED!")
            raise CustomException(e, sys)