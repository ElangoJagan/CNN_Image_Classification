from src.pipeline.train_pipeline import TrainPipeline
from src.logger import Logger

_logger_obj = Logger('MainExecution')
logger = _logger_obj.get_logger()

if __name__ == "__main__":
    try:
        # Initialize and run the training pipeline
        pipeline = TrainPipeline()
        pipeline.run_pipeline()
        
    except Exception as e:
        logger.error(f"Execution failed: {e}")