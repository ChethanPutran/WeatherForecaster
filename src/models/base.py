from abc import ABC, abstractmethod

class Model(ABC):
    @abstractmethod
    def predict(self, x):  
        pass
    @abstractmethod
    def load(self, path: str):
        pass
class TrainData:
    pass

class ModelTrainer(ABC):
    def __init__(self, model: Model):
        self.model = model
    @abstractmethod
    def train(self,  X_batch, y_batch):
        pass
    @abstractmethod
    def evaluate(self, X_batch, y_batch):
        pass
    @abstractmethod
    def store_history(self,path: str):
        pass
