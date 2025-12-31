"""
RespirAI Paper Model
====================

Clean implementation of the paper:
"Respiratory sounds classification by fusing the time-domain and 2D spectral features"

Architecture: AST (Audio Spectrogram Transformer) + Wav2Vec2 + Co-Attention Fusion

Quick Start:
-----------
    from config import get_paper_config
    from model import create_model
    from train import train
    
    config = get_paper_config()
    model = create_model(config)
    model, metrics, history = train(config)

Modules:
--------
- config: Configuration management
- model: AST + Wav2Vec2 + Co-Attention model
- data_loader: ICBHI dataset loader
- train: Training and evaluation

For more information, see README.md
"""

__version__ = '1.0.0'
__author__ = 'RespirAI Team'

# Import main components for easy access
from .config import Config, get_paper_config, get_default_config, get_quick_test_config
from .model import ASTWav2Vec2Model, create_model
from .data_loader import ICBHIDataset, create_dataloaders
from .train import train, evaluate

__all__ = [
    # Configuration
    'Config',
    'get_paper_config',
    'get_default_config',
    'get_quick_test_config',
    
    # Model
    'ASTWav2Vec2Model',
    'create_model',
    
    # Data
    'ICBHIDataset',
    'create_dataloaders',
    
    # Training
    'train',
    'evaluate',
]
