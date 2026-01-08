import torch
import torch.nn as nn
import numpy as np
from base import Model,ModelTrainer

class WeatherLSTM(nn.Module, Model):
    """
    LSTM for time series weather prediction
    """
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)  # Predict temperature
        )
        
    def forward(self, x):
        # x shape: [batch, seq_len, features]
        
        # LSTM
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Attention weights
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        
        # Context vector
        context = torch.sum(attention_weights * lstm_out, dim=1)
        
        # Prediction
        output = self.fc(context)
        
        return output, attention_weights

    def predict(self, x):
        self.eval()
        with torch.no_grad():
            output, _ = self.forward(x)
        return output
    def load(self, path: str):
        return super().load(path)
    
class WeatherLSTMTrainer(ModelTrainer):
    def __init__(self, model, lr=0.001, weight_decay=1e-5):
        super().__init__(model)
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.criterion = nn.MSELoss()

    def train(self, X_batch, y_batch):
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_batch)
        y_train_tensor = torch.FloatTensor(y_batch).unsqueeze(1)
       
        # Train LSTM
        self.model.train()
        for epoch in range(50):
            self.optimizer.zero_grad()
            output, _ = self.model(X_train_tensor)
            loss = nn.MSELoss()(output, y_train_tensor)
            loss.backward()
            self.optimizer.step()
    
    def evaluate(self, X_batch, y_batch):
        X_test_tensor = torch.FloatTensor(X_batch)
        y_test_tensor = torch.FloatTensor(y_batch).unsqueeze(1)
        self.model.eval()
        with torch.no_grad():
            outputs, _ = self.model(X_test_tensor)
            loss = self.criterion(outputs, y_test_tensor)
        return outputs, loss.item()

    def store_history(self,path:str):
        pass
class WeatherTransformer(Model,nn.Module):
    """
    Transformer for weather forecasting
    """
    def __init__(self, input_size=1, d_model=64, nhead=4, num_layers=3):
        super().__init__()
        
        # Input projection
        self.input_proj = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Output
        self.fc = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        # x shape: [batch, seq_len, features]
        
        # Project to d_model
        x = self.input_proj(x)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer
        x = self.transformer(x)
        
        # Use last time step
        x = x[:, -1, :]
        
        # Predict
        output = self.fc(x)
        
        return output

    def predict(self, x):
        self.eval()
        with torch.no_grad():
            output = self.forward(x)
        return output
    
    def load(self, path: str):
        pass
    
class WeatherTransformerTrainer(ModelTrainer):
    def __init__(self, model, lr=0.001, weight_decay=1e-5):
        super().__init__(model)
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.criterion = nn.MSELoss()

    def train(self, X_batch, y_batch):
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_batch)
        y_train_tensor = torch.FloatTensor(y_batch).unsqueeze(1)
        self.model.train()
        self.optimizer.zero_grad()
        outputs = self.model(X_train_tensor)
        loss = self.criterion(outputs, y_train_tensor)
        loss.backward()
        self.optimizer.step()
        return loss.item()
    
    def evaluate(self, X_batch, y_batch):
        X_test_tensor = torch.FloatTensor(X_batch)
        y_test_tensor = torch.FloatTensor(y_batch).unsqueeze(1)
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_test_tensor)
            loss = self.criterion(outputs, y_test_tensor)
        return loss.item()
    def store_history(self,path:str):
        pass
    
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        self.pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-np.log(10000.0) / d_model))
        
        self.pe[:, 0::2] = torch.sin(position * div_term)
        self.pe[:, 1::2] = torch.cos(position * div_term)
        
        self.pe = self.pe.unsqueeze(0)
        self.register_buffer('pe', self.pe)
        
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]