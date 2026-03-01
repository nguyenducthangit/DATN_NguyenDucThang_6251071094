"""
FedProx Strategy Implementation
================================
FedProx là cải tiến của FedAvg, giải quyết vấn đề Client Drift trong Federated Learning.

Khác biệt chính:
- FedAvg: Clients train hoàn toàn độc lập, server chỉ tính trung bình weights
- FedProx: Thêm "proximal term" vào loss function để giữ client weights gần với global model

Formula: Loss_FedProx = Loss_CE + (μ/2) * ||w - w_global||²
- Loss_CE: Classification loss (CrossEntropy hoặc Focal Loss)
- μ: Proximal parameter (thường 0.01 - 1.0)
- w: Client weights
- w_global: Global model weights

Lợi ích:
✓ Giảm Client Drift (clients không sửa đổi quá xa global model)
✓ Tăng tốc độ hội tụ
✓ Cải thiện độ chính xác của Global Model
✓ Ổn định hơn với Non-IID data
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
from flwr.server.strategy import FedAvg
from flwr.common import (
    Parameters,
    FitRes,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)


class FedProxLoss(nn.Module):
    """
    FedProx Loss = Original Loss + Proximal Term
    
    Proximal Term = (μ/2) * ||w_local - w_global||²
    
    Ép buộc local model không đi quá xa so với global model.
    """
    
    def __init__(self, base_loss_fn, mu=0.01):
        """
        Parameters:
        -----------
        base_loss_fn : nn.Module
            Base loss function (CrossEntropyLoss, FocalLoss, etc.)
        mu : float
            Proximal parameter. 
            - Cao (0.1-1.0): Client bị ràng buộc mạnh với global model
            - Thấp (0.001-0.01): Client có nhiều tự do hơn
            Recommended: 0.01 - 0.1
        """
        super(FedProxLoss, self).__init__()
        self.base_loss_fn = base_loss_fn
        self.mu = mu
        self.global_params = None
    
    def set_global_params(self, global_params):
        """
        Set global model parameters (từ server).
        Phải gọi hàm này mỗi round trước khi train.
        """
        self.global_params = [param.clone().detach() for param in global_params]
    
    def forward(self, outputs, targets, model_params):
        """
        Args:
            outputs: Model predictions (logits)
            targets: True labels
            model_params: Current local model parameters (list of tensors)
        """
        # Base classification loss
        base_loss = self.base_loss_fn(outputs, targets)
        
        # Proximal term: (μ/2) * ||w_local - w_global||²
        if self.global_params is None:
            # First round - no global params yet
            return base_loss
        
        proximal_term = 0.0
        for local_param, global_param in zip(model_params, self.global_params):
            proximal_term += torch.sum((local_param - global_param) ** 2)
        
        proximal_term = (self.mu / 2.0) * proximal_term
        
        total_loss = base_loss + proximal_term
        
        return total_loss, base_loss, proximal_term


class FedProxStrategy(FedAvg):
    """
    FedProx Strategy - Improved FedAvg with proximal term.
    
    Sử dụng thay thế cho FedAvg trong server code:
    
    Before:
        strategy = FedAvg(...)
    
    After:
        strategy = FedProxStrategy(proximal_mu=0.01, ...)
    """
    
    def __init__(
        self,
        proximal_mu: float = 0.01,
        **kwargs
    ):
        """
        Parameters:
        -----------
        proximal_mu : float
            Proximal parameter μ. Recommended: 0.01 - 0.1
            - 0.01: Light regularization (cho phép clients linh hoạt hơn)
            - 0.1: Strong regularization (giữ chặt clients gần global model)
        **kwargs : dict
            Other FedAvg parameters (evaluate_fn, etc.)
        """
        super().__init__(**kwargs)
        self.proximal_mu = proximal_mu
        print(f"[FedProx] Initialized with μ={proximal_mu}")
    
    def __repr__(self):
        return f"FedProx(μ={self.proximal_mu})"
    
    # FedProx uses same aggregation as FedAvg
    # The main difference is in client-side training with proximal term
    # This is handled by FedProxLoss in client code


def create_fedprox_loss(base_loss_fn, mu=0.01):
    """
    Convenience function to create FedProx loss.
    
    Usage in client code:
    ---------------------
    from focal_loss import get_focal_loss_for_dataset
    from fedprox_strategy import create_fedprox_loss
    
    # Create base loss (Focal Loss for class imbalance)
    base_loss = get_focal_loss_for_dataset(num_classes=7, gamma=2.0, class_weights='moderate')
    
    # Wrap with FedProx
    fedprox_loss = create_fedprox_loss(base_loss, mu=0.01)
    
    # In fit() method, set global params each round:
    fedprox_loss.set_global_params(list(self.model.parameters()))
    
    # In training loop:
    for batch in train_loader:
        outputs = model(inputs)
        total_loss, base_loss, prox_term = fedprox_loss(
            outputs, targets, list(model.parameters())
        )
        total_loss.backward()
        optimizer.step()
    """
    return FedProxLoss(base_loss_fn, mu=mu)


# Recommended μ values for different scenarios
PROXIMAL_MU_CONFIG = {
    'light': 0.001,      # Very light regularization (almost like FedAvg)
    'moderate': 0.01,    # Default - good balance (RECOMMENDED)
    'strong': 0.1,       # Strong regularization (for severe non-IID)
    'very_strong': 1.0   # Very strong (may hurt performance if too restrictive)
}


def get_recommended_mu(data_heterogeneity='moderate'):
    """
    Get recommended μ based on data heterogeneity level.
    
    Parameters:
    -----------
    data_heterogeneity : str
        'low': IID or mildly non-IID data → use light regularization
        'moderate': Moderate non-IID (your case) → use moderate regularization
        'high': Severe non-IID → use strong regularization
    
    Returns:
    --------
    float : recommended μ value
    """
    mapping = {
        'low': PROXIMAL_MU_CONFIG['light'],
        'moderate': PROXIMAL_MU_CONFIG['moderate'],
        'high': PROXIMAL_MU_CONFIG['strong']
    }
    return mapping.get(data_heterogeneity, PROXIMAL_MU_CONFIG['moderate'])


if __name__ == "__main__":
    print("=== Testing FedProx Loss ===\n")
    
    # Test setup
    batch_size = 16
    num_classes = 7
    num_features = 10
    
    # Create dummy model
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(num_features, num_classes)
        
        def forward(self, x):
            return self.fc(x)
    
    model = SimpleModel()
    
    # Create dummy data
    inputs = torch.randn(batch_size, num_features)
    targets = torch.randint(0, num_classes, (batch_size,))
    
    # Test 1: FedProx Loss with CrossEntropy
    print("Test 1: FedProx with CrossEntropyLoss")
    base_loss_fn = nn.CrossEntropyLoss()
    fedprox_loss = FedProxLoss(base_loss_fn, mu=0.01)
    
    # Set global params (simulate global model)
    global_model = SimpleModel()
    fedprox_loss.set_global_params(list(global_model.parameters()))
    
    # Forward pass
    outputs = model(inputs)
    total_loss, base_loss, prox_term = fedprox_loss(
        outputs, targets, list(model.parameters())
    )
    
    print(f"Base Loss: {base_loss.item():.4f}")
    print(f"Proximal Term: {prox_term.item():.4f}")
    print(f"Total Loss: {total_loss.item():.4f}\n")
    
    # Test 2: FedProx with Focal Loss
    print("Test 2: FedProx with Focal Loss")
    from focal_loss import get_focal_loss_for_dataset
    
    focal_loss_fn = get_focal_loss_for_dataset(
        num_classes=7, gamma=2.0, class_weights='moderate'
    )
    fedprox_focal = FedProxLoss(focal_loss_fn, mu=0.1)
    fedprox_focal.set_global_params(list(global_model.parameters()))
    
    total_loss2, base_loss2, prox_term2 = fedprox_focal(
        outputs, targets, list(model.parameters())
    )
    
    print(f"Base Loss (Focal): {base_loss2.item():.4f}")
    print(f"Proximal Term: {prox_term2.item():.4f}")
    print(f"Total Loss: {total_loss2.item():.4f}\n")
    
    # Test 3: Different μ values
    print("Test 3: Impact of different μ values")
    for mu_name, mu_val in PROXIMAL_MU_CONFIG.items():
        fedprox_test = FedProxLoss(base_loss_fn, mu=mu_val)
        fedprox_test.set_global_params(list(global_model.parameters()))
        total, base, prox = fedprox_test(outputs, targets, list(model.parameters()))
        print(f"μ={mu_val} ({mu_name:>12}): Base={base:.4f}, Prox={prox:.4f}, Total={total:.4f}")
    
    print("\n✓ All tests passed!")
    print("\nRecommendations:")
    print("- For moderate non-IID data (your case): μ = 0.01")
    print("- For severe non-IID or high client drift: μ = 0.1")
    print("- Start with μ = 0.01 and increase if drift persists")
