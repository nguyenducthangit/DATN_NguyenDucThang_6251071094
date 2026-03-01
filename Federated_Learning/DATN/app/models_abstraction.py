"""
Model Abstraction Layer for DDoS Detection
Supports both RandomForest (scikit-learn) and TabTransformer (PyTorch) models
"""

import os
import json
import logging
from abc import ABC, abstractmethod
from typing import Tuple, Optional, Dict, Any
import numpy as np
import joblib

logger = logging.getLogger('DDoSDetector')


class BaseModel(ABC):
    """Abstract base class for ML models"""
    
    @abstractmethod
    def load(self, model_path: str, config_path: Optional[str] = None) -> None:
        """Load model from file
        
        Args:
            model_path: Path to model file
            config_path: Optional path to model configuration
        """
        pass
    
    @abstractmethod
    def predict(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run inference on features
        
        Args:
            features: Feature array of shape (batch_size, num_features)
            
        Returns:
            Tuple of (predictions, probabilities)
            - predictions: Array of predicted class indices, shape (batch_size,)
            - probabilities: Array of class probabilities, shape (batch_size, num_classes)
        """
        pass


class RandomForestModel(BaseModel):
    """Wrapper for scikit-learn RandomForest model"""
    
    def __init__(self):
        self.model = None
        
    def load(self, model_path: str, config_path: Optional[str] = None) -> None:
        """Load RandomForest model from pickle file"""
        try:
            logger.info(f"Loading RandomForest model from {model_path}")
            self.model = joblib.load(model_path)
            logger.info("RandomForest model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load RandomForest model: {e}", exc_info=True)
            raise
    
    def predict(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run RandomForest inference"""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        predictions = self.model.predict(features)
        probabilities = self.model.predict_proba(features)
        
        return predictions, probabilities


class TabTransformerModel(BaseModel):
    """Wrapper for PyTorch TabTransformer model"""
    
    def __init__(self):
        self.model = None
        self.num_classes = None
        self.num_continuous = None
        self.categories_sizes = []
        self.device = None
        
    def load(self, model_path: str, config_path: Optional[str] = None) -> None:
        """Load TabTransformer model from PyTorch file
        
        Args:
            model_path: Path to .pt model file
            config_path: Path to directory containing model_config.json
        """
        try:
            # Import PyTorch here to avoid requiring it for RandomForest
            import torch
            from tab_transformer_pytorch import TabTransformer
            
            logger.info(f"Loading TabTransformer model from {model_path}")
            
            # Set device (CPU for web demo)
            self.device = torch.device('cpu')
            logger.info(f"Using device: {self.device}")
            
            # Load configuration
            if config_path is None:
                config_path = os.path.dirname(model_path)
            
            config_file = os.path.join(config_path, "model_config.json")
            if not os.path.exists(config_file):
                raise FileNotFoundError(f"Model config not found: {config_file}")
            
            with open(config_file, 'r') as f:
                config = json.load(f)
            
            hyperparams = config['hyperparameters']
            self.num_classes = hyperparams['dim_out']
            self.num_continuous = hyperparams['num_continuous']
            categories_list = hyperparams.get('categories', [])
            
            # Convert categories list to tuple (required by tab-transformer-pytorch)
            # Empty list becomes empty tuple, non-empty list becomes tuple
            if isinstance(categories_list, list):
                self.categories_sizes = tuple(categories_list) if categories_list else ()
            elif isinstance(categories_list, tuple):
                self.categories_sizes = categories_list
            else:
                # If it's a single int, convert to tuple
                self.categories_sizes = (categories_list,) if isinstance(categories_list, int) else ()
            
            # Fix: TabTransformer requires at least one categorical or continuous feature
            # If both are empty/zero, add a dummy categorical feature
            if len(self.categories_sizes) == 0 and self.num_continuous == 0:
                logger.warning("Both categories and num_continuous are empty, adding dummy categorical feature")
                self.categories_sizes = (2,)  # Add a dummy categorical with 2 categories
            elif len(self.categories_sizes) == 0 and self.num_continuous > 0:
                # This is OK - we have continuous features only
                pass
            
            logger.info(f"Model config: num_classes={self.num_classes}, "
                       f"num_continuous={self.num_continuous}, "
                       f"categories={self.categories_sizes}")
            
            # Initialize TabTransformer architecture
            # Only include categories if we have them
            model_params = {
                'num_continuous': self.num_continuous,
                'dim': hyperparams['dim'],
                'dim_out': self.num_classes,
                'depth': hyperparams['depth'],
                'heads': hyperparams['heads'],
                'attn_dropout': hyperparams['attn_dropout'],
                'ff_dropout': hyperparams['ff_dropout'],
                'mlp_hidden_mults': tuple(hyperparams['mlp_hidden_mults']),
                'mlp_act': torch.nn.ReLU(),
            }
            
            # Only add categories if we have them
            if len(self.categories_sizes) > 0:
                model_params['categories'] = self.categories_sizes
            
            self.model = TabTransformer(**model_params)
            
            # Load trained weights
            logger.info(f"Loading model weights from {model_path}")
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            
            # Set to evaluation mode
            self.model.eval()
            self.model.to(self.device)
            
            logger.info("TabTransformer model loaded successfully")
            
        except ImportError as e:
            logger.error("PyTorch or tab-transformer-pytorch not installed. "
                        "Install with: pip install torch tab-transformer-pytorch")
            raise RuntimeError("Missing PyTorch dependencies") from e
        except Exception as e:
            logger.error(f"Failed to load TabTransformer model: {e}", exc_info=True)
            raise
    
    def predict(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run TabTransformer inference
        
        Args:
            features: Continuous features array of shape (batch_size, num_continuous)
            
        Returns:
            Tuple of (predictions, probabilities)
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        try:
            import torch
            
            # Convert numpy to torch tensors
            # Continuous features
            X_cont = torch.tensor(features, dtype=torch.float32, device=self.device)
            
            # Categorical features
            batch_size = features.shape[0]
            if len(self.categories_sizes) > 0:
                # We have categorical features, create dummy zeros
                X_cat = torch.zeros((batch_size, len(self.categories_sizes)), dtype=torch.long, device=self.device)
            else:
                # No categorical features
                X_cat = torch.zeros((batch_size, 0), dtype=torch.long, device=self.device)
            
            # Run inference
            with torch.no_grad():
                logits = self.model(X_cat, X_cont)
                probabilities = torch.softmax(logits, dim=1).cpu().numpy()
                predictions = torch.argmax(logits, dim=1).cpu().numpy()
            
            return predictions, probabilities
            
        except Exception as e:
            logger.error(f"Error during TabTransformer inference: {e}", exc_info=True)
            raise


class ModelFactory:
    """Factory for creating model instances based on model type"""
    
    @staticmethod
    def create(model_path: str, config_path: Optional[str] = None) -> BaseModel:
        """Create and load model instance
        
        Args:
            model_path: Path to model file
            config_path: Optional path to model configuration directory
            
        Returns:
            Loaded model instance (RandomForestModel or TabTransformerModel)
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Detect model type from file extension
        _, ext = os.path.splitext(model_path)
        
        if ext == '.pt':
            logger.info("Detected TabTransformer model (.pt extension)")
            model = TabTransformerModel()
        elif ext == '.pkl':
            logger.info("Detected RandomForest model (.pkl extension)")
            model = RandomForestModel()
        else:
            raise ValueError(f"Unsupported model file extension: {ext}. "
                           f"Expected .pt (TabTransformer) or .pkl (RandomForest)")
        
        # Load the model
        model.load(model_path, config_path)
        
        return model
