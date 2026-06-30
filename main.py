from src.components.data_ingestion import DataIngestion

obj = DataIngestion()
saved_path = obj.initiate_data_ingestion()

print({saved_path})