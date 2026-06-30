from src.entity.config_entity import DataIngestionConfig
from src.logger import Logger
from src.exception import CustomException

import os
import sys
import numpy as np 


from tensorflow.keras.datasets import cifar10

_logger_obj = Logger('DataIngestion')
logger= _logger_obj.get_logger()


class DataIngestion:
    
    def __init__(self):
        self.config = DataIngestionConfig()
        
    
    def cifar10_load_dataset(self):
        try:
            (x_train,y_train), (x_test, y_test) = cifar10.load_data()
            return x_train, y_train, x_test, y_test
        
        except Exception as e:
            raise CustomException(e,sys)
        
    
    def save_data(self, x_train, y_train, x_test, y_test):
        try:
            path = self.config.raw_data_path
            os.makedirs(os.path.dirname(path), exist_ok = True)
            
            np.savez(
                path, 
                x_train = x_train,
                y_train = y_train, 
                x_test = x_test,
                y_test = y_test
            )
            return path
        except Exception as e:
            raise CustomException(e,sys)
    
    def initiate_data_ingestion(self):
        #1 load data
        try:
            logger.info("=" * 50)
            logger.info("Data Ingestion Started!")
            logger.info("=" * 50)
            
            x_train, y_train, x_test, y_test = self.cifar10_load_dataset()
            saved_path = self.save_data(x_train, y_train, x_test, y_test)
            return saved_path
        except Exception as e:
            raise CustomException(e,sys)
            
        