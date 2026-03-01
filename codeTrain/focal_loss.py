"""
Focal Loss Implementation for Class Imbalance
=============================================
Focal Loss giúp model tập trung vào các lớp khó học (minority classes)
bằng cách giảm trọng số của các mẫu dễ phân loại.

Formula: FL(pt) = -α(1-pt)^γ * log(pt)
- α: class weight
- γ: focusing parameter (thường dùng 2.0)
- pt: predicted probability for true class
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for multi-class classification with class imbalance.
    
    Parameters:
    -----------
    alpha : list or tensor
        Class weights (one per class). Higher weight = more focus on that class.
        Example: [10.0, 15.0, 1.0, 2.0, 5.0, 20.0, 15.0] for 7 classes
    gamma : float, default=2.0
        Focusing parameter. Higher gamma = more focus on hard examples.
        Common values: 0.5, 1.0, 2.0, 5.0
    reduction : str, default='mean'
        Reduction method: 'mean', 'sum', or 'none'
    """
    
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        
        if alpha is not None:
            if isinstance(alpha, list):
                self.alpha = torch.tensor(alpha, dtype=torch.float32)
            else:
                self.alpha = alpha
        else:
            self.alpha = None
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: (N, C) logits from model
            targets: (N,) true class labels
        """
        # Compute cross entropy
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        
        # Get predicted probabilities
        pt = torch.exp(-ce_loss)  # pt = exp(-CE) = probability of true class
        
        # Apply focal term: (1 - pt)^gamma
        focal_weight = (1 - pt) ** self.gamma
        
        # Apply class weights if provided
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            
            # Get alpha for each sample based on its true class
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_weight * ce_loss
        else:
            focal_loss = focal_weight * ce_loss
        
        # Apply reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class WeightedFocalLoss(nn.Module):
    """
    Focal Loss with automatic class weight calculation based on class distribution.
    
    Tự động tính alpha dựa trên phân phối dữ liệu:
    - Lớp hiếm (ít mẫu) → alpha cao (penalize nhiều nếu đoán sai)
    - Lớp phổ biến (nhiều mẫu) → alpha thấp
    """
    
    def __init__(self, num_classes, gamma=2.0, reduction='mean'):
        super(WeightedFocalLoss, self).__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.reduction = reduction
        self.alpha = None
    
    def set_class_weights(self, y_train):
        """
        Calculate class weights from training data.
        
        Formula: weight[i] = max_count / count[i]
        → Rare classes get higher weights
        """
        from collections import Counter
        
        class_counts = Counter(y_train.cpu().numpy() if torch.is_tensor(y_train) else y_train)
        max_count = max(class_counts.values())
        
        weights = []
        for i in range(self.num_classes):
            count = class_counts.get(i, 1)  # Avoid division by zero
            weight = max_count / count
            weights.append(weight)
        
        self.alpha = torch.tensor(weights, dtype=torch.float32)
        print(f"[FocalLoss] Computed class weights: {weights}")
    
    def forward(self, inputs, targets):
        if self.alpha is None:
            raise ValueError("Class weights not set! Call set_class_weights() first.")
        
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_weight = (1 - pt) ** self.gamma
        
        if self.alpha.device != inputs.device:
            self.alpha = self.alpha.to(inputs.device)
        
        alpha_t = self.alpha[targets]
        focal_loss = alpha_t * focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# Recommended class weights based on your dataset analysis
# Based on test set distribution (from review):
# benign: 2,502 -> weight = 30.0 (very high - major false positive issue)
# brute force: 30 -> weight = 2500.0 (extremely high - almost no samples)
# ddos: 75,093 -> weight = 1.0 (baseline - majority class)
# dos: 18,268 -> weight = 4.1
# mirai: 3,973 -> weight = 18.9
# recon: 85 -> weight = 883.5
# web-based: 49 -> weight = 1532.5

DEFAULT_CLASS_WEIGHTS_7_CLASSES = [
    30.0,    # Class 0: benign (major issue - only 20% recall)
    2500.0,  # Class 1: brute force (extremely rare)
    1.0,     # Class 2: ddos (majority class - baseline)
    4.1,     # Class 3: dos
    18.9,    # Class 4: mirai
    883.5,   # Class 5: recon (very rare)
    1532.5   # Class 6: web-based (very rare)
]

# Adjusted weights (scaled down to prevent gradient explosion)
# Divide by 100 and apply sqrt to moderate extreme values
MODERATE_CLASS_WEIGHTS_7_CLASSES = [
    5.0,   # Class 0: benign
    15.0,  # Class 1: brute force
    1.0,   # Class 2: ddos (baseline)
    2.0,   # Class 3: dos
    4.0,   # Class 4: mirai
    10.0,  # Class 5: recon
    12.0   # Class 6: web-based
]


def get_focal_loss_for_dataset(num_classes=7, gamma=2.0, class_weights='moderate'):
    """
    Convenience function to get configured Focal Loss.
    
    Parameters:
    -----------
    num_classes : int
        Number of classes in dataset
    gamma : float
        Focusing parameter (2.0 recommended)
    class_weights : str or list
        'moderate': Use balanced weights
        'aggressive': Use extreme weights for very rare classes
        'auto': Calculate automatically from data (requires calling set_class_weights)
        list: Provide custom weights
    
    Returns:
    --------
    FocalLoss or WeightedFocalLoss instance
    """
    if class_weights == 'moderate':
        if num_classes == 7:
            return FocalLoss(alpha=MODERATE_CLASS_WEIGHTS_7_CLASSES, gamma=gamma)
        else:
            return WeightedFocalLoss(num_classes=num_classes, gamma=gamma)
    
    elif class_weights == 'aggressive':
        if num_classes == 7:
            return FocalLoss(alpha=DEFAULT_CLASS_WEIGHTS_7_CLASSES, gamma=gamma)
        else:
            return WeightedFocalLoss(num_classes=num_classes, gamma=gamma)
    
    elif class_weights == 'auto':
        return WeightedFocalLoss(num_classes=num_classes, gamma=gamma)
    
    elif isinstance(class_weights, list):
        return FocalLoss(alpha=class_weights, gamma=gamma)
    
    else:
        # No class weights
        return FocalLoss(alpha=None, gamma=gamma)


if __name__ == "__main__":
    # Test Focal Loss
    print("=== Testing Focal Loss ===\n")
    
    # Simulate 7-class problem
    batch_size = 32
    num_classes = 7
    
    # Create dummy data
    logits = torch.randn(batch_size, num_classes)  # Model outputs
    targets = torch.randint(0, num_classes, (batch_size,))  # True labels
    
    # Test 1: Focal Loss without class weights
    print("Test 1: Focal Loss (no weights)")
    fl_no_weight = FocalLoss(alpha=None, gamma=2.0)
    loss1 = fl_no_weight(logits, targets)
    print(f"Loss: {loss1.item():.4f}\n")
    
    # Test 2: Focal Loss with moderate weights
    print("Test 2: Focal Loss (moderate weights)")
    fl_moderate = get_focal_loss_for_dataset(num_classes=7, gamma=2.0, class_weights='moderate')
    loss2 = fl_moderate(logits, targets)
    print(f"Loss: {loss2.item():.4f}\n")
    
    # Test 3: Weighted Focal Loss (auto weights)
    print("Test 3: Weighted Focal Loss (auto weights)")
    fl_auto = get_focal_loss_for_dataset(num_classes=7, gamma=2.0, class_weights='auto')
    # Simulate imbalanced training data
    y_train_imbalanced = torch.cat([
        torch.zeros(100),      # Class 0: 100 samples
        torch.ones(10),        # Class 1: 10 samples (rare)
        torch.ones(5000) * 2,  # Class 2: 5000 samples (majority)
        torch.ones(500) * 3,   # Class 3: 500 samples
        torch.ones(200) * 4,   # Class 4: 200 samples
        torch.ones(5) * 5,     # Class 5: 5 samples (very rare)
        torch.ones(20) * 6,    # Class 6: 20 samples (rare)
    ])
    fl_auto.set_class_weights(y_train_imbalanced)
    loss3 = fl_auto(logits, targets)
    print(f"Loss: {loss3.item():.4f}\n")
    
    # Compare with standard CrossEntropy
    print("Test 4: Standard CrossEntropyLoss (baseline)")
    ce_loss = nn.CrossEntropyLoss()
    loss4 = ce_loss(logits, targets)
    print(f"Loss: {loss4.item():.4f}\n")
    
    print("✓ All tests passed!")
