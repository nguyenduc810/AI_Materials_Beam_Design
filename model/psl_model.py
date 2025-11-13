"""
An improved FC Pareto Set model with configurable output bounds and activation functions.
"""
import torch
import torch.nn as nn

class ParetoSetModel(torch.nn.Module):
    def __init__(self, n_dim=32, n_obj=2, hidden_dim=256, 
                 output_bounds=(-3, 3), activation='relu', dtype=torch.float32):
        """
        Initialize the Pareto Set model.
        
        Args:
            n_dim (int): Dimension of decision variables
            n_obj (int): Number of objectives (dimension of preference vector)
            hidden_dim (int): Hidden layer dimension
            output_bounds (tuple): (min, max) bounds for output variables
            activation (str): Activation function ('relu', 'tanh', 'elu', 'leaky_relu')
            dtype (torch.dtype): Data type for computations
        """
        super(ParetoSetModel, self).__init__()
        self.n_dim = n_dim
        self.n_obj = n_obj
        self.output_bounds = output_bounds
        self.dtype = dtype
        
        # Define layers
        self.fc1 = nn.Linear(self.n_obj, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, self.n_dim)
        
        # Choose activation function
        activation_map = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'elu': nn.ELU(),
            'leaky_relu': nn.LeakyReLU(),
            'swish': nn.SiLU(),  # Swish/SiLU activation
        }
        
        if activation not in activation_map:
            raise ValueError(f"Unsupported activation: {activation}. Choose from {list(activation_map.keys())}")
        
        self.activation = activation_map[activation]
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier/Glorot initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def _apply_output_bounds(self, x):
        """Apply output bounds transformation."""
        min_val, max_val = self.output_bounds
        
        if min_val == 0 and max_val == 1:
            # [0, 1] range
            return torch.sigmoid(x)
        elif min_val == -1 and max_val == 1:
            # [-1, 1] range
            return torch.tanh(x)
            # normalized = torch.sigmoid(x)  # First to [0, 1]
            # return -1 + (1 - -1) * normalized
        else:
            # Arbitrary [min_val, max_val] range
            normalized = torch.sigmoid(x)  # First to [0, 1]
            return min_val + (max_val - min_val) * normalized
    
    def forward(self, pref):
        """
        Forward pass through the network.
        
        Args:
            pref (torch.Tensor): Preference vector of shape (batch_size, n_obj)
            
        Returns:
            torch.Tensor: Decision variables of shape (batch_size, n_dim)
        """
        # Input validation
        if pref.dim() == 1:
            pref = pref.unsqueeze(0)  # Add batch dimension if missing
        
        if pref.size(-1) != self.n_obj:
            raise ValueError(f"Expected preference vector of size {self.n_obj}, got {pref.size(-1)}")
        
        # Forward pass
        x = self.activation(self.fc1(pref))
        x = self.activation(self.fc2(x))
        x = self.fc3(x)
        
        # Apply output bounds
        x = self._apply_output_bounds(x)
        
        return x.to(self.dtype)
    
    def get_num_parameters(self):
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_info(self):
        """Return model configuration information."""
        return {
            'n_dim': self.n_dim,
            'n_obj': self.n_obj,
            'output_bounds': self.output_bounds,
            'activation': str(self.activation),
            'dtype': self.dtype,
            'total_parameters': self.get_num_parameters()
        }
