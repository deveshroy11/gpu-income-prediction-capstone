import torch
import torch.nn as nn
import torch.optim as optim
import time
import logging

class Trainer:
    def __init__(self, model, device, logger=None, learning_rate=0.001):
        self.model = model.to(device)
        self.device = device
        self.logger = logger if logger else logging.getLogger('IncomePrediction')
        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    def train(self, train_loader, epochs=20):
        self.logger.info("Starting training...")
        start_time = time.time()
        
        for epoch in range(epochs):
            self.model.train()
            running_loss = 0.0
            
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                self.optimizer.zero_grad()
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
                
                running_loss += loss.item()
                
            self.logger.info(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}")
            
        end_time = time.time()
        self.logger.info(f"Training finished in {end_time - start_time:.2f} seconds.")

    def evaluate(self, test_loader):
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                predicted = (outputs > 0.5).float()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        accuracy = 100 * correct / total
        self.logger.info(f"Accuracy on test set: {accuracy:.2f}%")
        return accuracy
