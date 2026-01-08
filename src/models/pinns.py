import torch
import torch.nn as nn
import torch.optim as optim
from src.models.base import Model, ModelTrainer
import numpy as np

class WeatherPINN(Model, nn.Module):
    """
    Physics-Informed Neural Network for weather prediction
    Enforces heat equation as soft constraint
    """
    def __init__(self, input_size=3, hidden_layers=[64, 64, 64]):
        super().__init__()
        
        # Neural network for temperature field
        layers = []
        in_features = input_size  # x, y, t
        
        for hidden in hidden_layers:
            layers.append(nn.Linear(in_features, hidden))
            layers.append(nn.Tanh())
            in_features = hidden
        
        layers.append(nn.Linear(in_features, 1))  # Temperature output
        
        self.net = nn.Sequential(*layers)
        
        # Physical parameters (can be learned or fixed)
        self.kappa = nn.Parameter(torch.tensor(0.1))  # Thermal diffusivity
        self.wind_u = nn.Parameter(torch.tensor(0.0))  # Wind x-component
        self.wind_v = nn.Parameter(torch.tensor(0.0))  # Wind y-component
        
    def forward(self, x, y, t):
        """
        Predict temperature T(x, y, t)
        """
        # Concatenate inputs
        inputs = torch.stack([x, y, t], dim=1)
        
        # Neural network prediction
        T = self.net(inputs)
        
        return T
    
    def physics_loss(self, x, y, t, T_pred):
        """
        Compute heat equation residual:
        ∂T/∂t = κ∇²T - u·∇T + Q
        """
        # Enable gradient computation
        x.requires_grad_(True)
        y.requires_grad_(True)
        t.requires_grad_(True)
        
        # Compute gradients using autograd
        grad_outputs = torch.ones_like(T_pred)
        
        # ∂T/∂t
        dT_dt = torch.autograd.grad(
            T_pred, t, 
            grad_outputs=grad_outputs,
            create_graph=True
        )[0]
        
        # ∂T/∂x
        dT_dx = torch.autograd.grad(
            T_pred, x,
            grad_outputs=grad_outputs,
            create_graph=True
        )[0]
        
        # ∂T/∂y
        dT_dy = torch.autograd.grad(
            T_pred, y,
            grad_outputs=grad_outputs,
            create_graph=True
        )[0]
        
        # Second derivatives for Laplacian
        d2T_dx2 = torch.autograd.grad(
            dT_dx, x,
            grad_outputs=grad_outputs,
            create_graph=True
        )[0]
        
        d2T_dy2 = torch.autograd.grad(
            dT_dy, y,
            grad_outputs=grad_outputs,
            create_graph=True
        )[0]
        
        # Laplacian ∇²T = ∂²T/∂x² + ∂²T/∂y²
        laplacian_T = d2T_dx2 + d2T_dy2
        
        # Advection term u·∇T
        advection = self.wind_u * dT_dx + self.wind_v * dT_dy
        
        # Heat equation residual: ∂T/∂t - κ∇²T + u·∇T = 0
        residual = dT_dt - self.kappa * laplacian_T + advection
        
        # Mean squared residual
        physics_loss = torch.mean(residual**2)
        
        return physics_loss
    
    def data_loss(self, T_pred, T_true):
        """Standard MSE loss for data fitting"""
        return torch.mean((T_pred - T_true)**2)
    
    def boundary_loss(self, x_boundary, y_boundary, t_boundary, T_boundary):
        """
        Loss for boundary conditions
        """
        T_pred = self.forward(x_boundary, y_boundary, t_boundary)
        return torch.mean((T_pred - T_boundary)**2)

    def predict(self, x):
        pass
    def load(self, path: str):
        pass
    
class WeatherPINNrainer(ModelTrainer):
    """
    Trainer for Physics-Informed Neural Network
    """
    def __init__(self, model, lr=1e-3):
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        
        # Loss weights
        self.lambda_data = 1.0
        self.lambda_physics = 0.1
        self.lambda_boundary = 10.0
        
    def train_step(self, data_batch, physics_batch, boundary_batch):
        """
        Single training step with multiple loss components
        """
        # Zero gradients
        self.optimizer.zero_grad()
        
        # 1. Data loss (observed temperatures)
        x_data, y_data, t_data, T_true = data_batch
        T_pred_data = self.model(x_data, y_data, t_data)
        loss_data = self.model.data_loss(T_pred_data, T_true)
        
        # 2. Physics loss (collocation points)
        x_phys, y_phys, t_phys = physics_batch
        T_pred_phys = self.model(x_phys, y_phys, t_phys)
        loss_physics = self.model.physics_loss(x_phys, y_phys, t_phys, T_pred_phys)
        
        # 3. Boundary loss
        if boundary_batch is not None:
            x_bc, y_bc, t_bc, T_bc = boundary_batch
            loss_boundary = self.model.boundary_loss(x_bc, y_bc, t_bc, T_bc)
        else:
            loss_boundary = torch.tensor(0.0)
        
        # Total loss
        total_loss = (self.lambda_data * loss_data +
                     self.lambda_physics * loss_physics +
                     self.lambda_boundary * loss_boundary)
        
        # Backpropagation
        total_loss.backward()
        self.optimizer.step()
        
        # Return loss components
        return {
            'total': total_loss.item(),
            'data': loss_data.item(),
            'physics': loss_physics.item(),
            'boundary': loss_boundary.item() if boundary_batch is not None else 0.0
        }
    
    def generate_collocation_points(self, bounds, n_points=1000):
        """
        Generate random points for physics loss evaluation
        """
        # Bounds: [x_min, x_max, y_min, y_max, t_min, t_max]
        x = torch.rand(n_points) * (bounds[1] - bounds[0]) + bounds[0]
        y = torch.rand(n_points) * (bounds[3] - bounds[2]) + bounds[2]
        t = torch.rand(n_points) * (bounds[5] - bounds[4]) + bounds[4]
        
        return x, y, t
    
    def train(self, X_batch, y_batch):
        print("\nTraining Physics-Informed Neural Network...")
        
        # Generate synthetic data for PINN
        n_samples = 1000
        x_coords = torch.rand(n_samples) * 10  # Spatial x
        y_coords = torch.rand(n_samples) * 10  # Spatial y
        time = torch.rand(n_samples) * 24      # Time in hours
        temperatures = 20 + 10*torch.sin(2*np.pi*time/24)  # Synthetic temp
        
        
        # Training loop
        for epoch in range(100):
            # Data batch
            idx = torch.randperm(n_samples)[:100]
            data_batch = (x_coords[idx], y_coords[idx], time[idx], temperatures[idx])
            
            # Physics collocation points
            physics_batch = self.generate_collocation_points(
                [0, 10, 0, 10, 0, 24], n_points=200
            )
            
            # Train step
            losses = self.train_step(data_batch, physics_batch, None)
            
            if epoch % 20 == 0:
                print(f"Epoch {epoch}: {losses}")
        return super().train(X_batch, y_batch)
    
    def evaluate(self, X_batch, y_batch):
        return super().evaluate(X_batch, y_batch)
    
    def store_history(self, path:str):
        pass