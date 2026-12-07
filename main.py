import os
from src.utils import get_device, setup_logger
from src.data_loader import load_and_preprocess_data
from src.model import IncomeClassifier
from src.trainer import Trainer

DATA_PATH_TRAIN = 'adult/adult.data'
DATA_PATH_TEST = 'adult/adult.test'
BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001

def main():
    logger = setup_logger()
    logger.info("=== Starting Income Prediction Training ===")
    
    device = get_device()
    logger.info(f"Using device: {device}")
    
    try:
        train_loader, test_loader, input_dim = load_and_preprocess_data(
            DATA_PATH_TRAIN, DATA_PATH_TEST, BATCH_SIZE
        )
        logger.info("Data loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        return

    model = IncomeClassifier(input_dim)
    
    trainer = Trainer(model, device, logger, LEARNING_RATE)
    trainer.train(train_loader, EPOCHS)
    trainer.evaluate(test_loader)
    
    logger.info("=== Training Completed ===")

if __name__ == "__main__":
    main()
