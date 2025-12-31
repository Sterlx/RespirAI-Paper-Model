"""
Configuration file for RespirAI Paper Model Implementation
Implements the exact architecture from the paper:
"Respiratory sounds classification by fusing the time-domain and 2D spectral features"
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class ModelConfig:
    """Configuration for AST + Wav2Vec2 + Co-attention fusion model"""
    
    # Model Architecture
    model_name: str = 'ast'  # Audio Spectrogram Transformer
    model_size: str = 'base384'  # base384, base224, small224, tiny224
    
    # AST Configuration
    ast_fstride: int = 16  # Frequency stride for patch embedding
    ast_tstride: int = 16  # Time stride for patch embedding
    ast_input_fdim: int = 256  # Frequency dimension (128 mel bins -> 256 after resize)
    ast_input_tdim: int = 1024  # Time dimension (depends on audio length)
    
    # Pretrained Models
    imagenet_pretrain: bool = True  # Use ImageNet pretrained weights
    audioset_pretrain: bool = True  # Use AudioSet pretrained weights
    wav2vec2_model: str = 'facebook/wav2vec2-base-960h'  # Wav2Vec2 checkpoint
    
    # Co-attention Module
    coattention_embed_dim: int = 768  # Embedding dimension for both modalities
    coattention_heads: int = 8  # Number of attention heads
    coattention_dropout: float = 0.1  # Dropout rate
    
    # Fusion Configuration
    fusion_type: str = 'coattention'  # 'coattention', 'concat', 'add'
    
    # Classification
    num_classes: int = 4  # 4 classes: normal, crackle, wheeze, both
    classifier_hidden: int = 768  # Hidden dimension before final layer
    

@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing"""
    
    # Dataset
    dataset: str = 'icbhi'  # 'icbhi' or 'sprsound'
    data_folder: str = './data/ICBHI2017/audio/'
    annotation_file: str = './data/ICBHI2017/ICBHI_final_database.txt'
    
    # Audio Processing
    sample_rate: int = 16000  # Hz
    desired_length: int = 8  # seconds (paper uses 8 seconds)
    max_audio_length: int = 128000  # sample_rate * desired_length
    
    # Mel-Spectrogram
    n_fft: int = 1024
    hop_length: int = 512  # n_fft // 2
    n_mels: int = 128
    f_min: int = 50  # Hz
    f_max: int = 2000  # Hz
    
    # Butterworth Filter
    butterworth_order: int = 4
    butterworth_lowcut: int = 50  # Hz
    butterworth_highcut: int = 2000  # Hz
    
    # Data Split
    test_fold: str = 'official'  # 'official' for 60-40 split
    train_split: float = 0.6  # 60% train, 40% test
    
    # Class Configuration
    class_split: str = 'lungsound'  # 'lungsound' or 'diagnosis'
    n_cls: int = 4
    cls_list: List[str] = field(default_factory=lambda: ['normal', 'crackle', 'wheeze', 'both'])
    
    # Padding Strategy
    pad_type: str = 'repeat'  # 'zero', 'repeat', 'aug'
    
    # Augmentation
    raw_augment: int = 2  # Number of VTLP augmented samples per cycle
    vtlp_alpha: Tuple[float, float] = (0.9, 1.1)  # VTLP warping factor range
    

@dataclass
class TrainingConfig:
    """Configuration for training"""
    
    # Optimization
    optimizer: str = 'adam'  # 'adam', 'adamw', 'sgd'
    learning_rate: float = 5e-5  # Paper uses 5e-5
    weight_decay: float = 1e-6
    momentum: float = 0.9  # For SGD
    
    # Learning Rate Schedule
    scheduler: str = 'cosine'  # 'cosine', 'step', 'reduce_on_plateau'
    cosine: bool = True
    warmup: bool = True
    warm_epochs: int = 5
    
    # Training
    epochs: int = 50  # Paper uses 50 epochs
    batch_size: int = 8  # Paper uses batch size 8
    num_workers: int = 4
    
    # Loss Function
    loss_type: str = 'ce'  # 'ce', 'focal', 'supcon', 'supcon_ce'
    weighted_loss: bool = True  # Weight loss by class frequency
    
    # Weighted Sampler
    weighted_sampler: bool = False  # Use weighted random sampling
    
    # SpecAugment
    specaug_policy: str = 'icbhi_ast_sup'  # SpecAugment policy
    specaug_mask: str = 'mean'  # 'mean' or 'zero'
    freq_mask_param: int = 48  # Max frequency mask width
    time_mask_param: int = 192  # Max time mask width
    num_freq_masks: int = 2  # Number of frequency masks
    num_time_masks: int = 2  # Number of time masks
    
    # PatchMix (for advanced training)
    use_patchmix: bool = False  # Enable PatchMix augmentation
    mix_beta: float = 1.0  # Beta parameter for mixup
    time_domain_patchmix: bool = False  # Apply PatchMix in time domain
    
    # Contrastive Learning (optional)
    use_contrastive: bool = False  # Use supervised contrastive loss
    temperature: float = 0.06  # Temperature for contrastive loss
    alpha: float = 0.5  # Weight between CE and contrastive loss
    
    # Moving Average
    use_ma: bool = True  # Use moving average for model weights
    ma_beta: float = 0.5  # Moving average momentum
    
    # Regularization
    dropout: float = 0.1
    
    # Mixed Precision
    mixed_precision: bool = True  # Use automatic mixed precision
    
    # Checkpointing
    save_freq: int = 5  # Save every N epochs
    print_freq: int = 10  # Print every N batches
    
    # Validation
    val_freq: int = 1  # Validate every N epochs
    early_stopping_patience: int = 15  # Stop if no improvement
    

@dataclass
class Config:
    """Main configuration class combining all configs"""
    
    # Sub-configurations
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    # Experiment
    experiment_name: str = 'ast_wav2vec2_coattention'
    seed: int = 1
    
    # Paths
    save_dir: str = './checkpoints'
    log_dir: str = './logs'
    results_dir: str = './results'
    pretrained_dir: str = './pretrained_models'
    
    # Device
    device: str = 'cuda'  # 'cuda' or 'cpu'
    gpu_ids: List[int] = field(default_factory=lambda: [0])
    
    # Logging
    use_tensorboard: bool = True
    use_wandb: bool = False
    wandb_project: str = 'respirai-paper-model'
    
    # Evaluation
    eval_only: bool = False  # Only run evaluation
    resume_checkpoint: str = None  # Path to checkpoint to resume
    
    def __post_init__(self):
        """Create directories and validate configuration"""
        # Create directories
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.pretrained_dir, exist_ok=True)
        
        # Update class list based on n_cls
        if self.data.n_cls == 2 and self.data.class_split == 'lungsound':
            self.data.cls_list = ['normal', 'abnormal']
        elif self.data.n_cls == 3 and self.data.class_split == 'diagnosis':
            self.data.cls_list = ['healthy', 'chronic_diseases', 'non-chronic_diseases']
        
        # Update model configuration
        self.model.num_classes = self.data.n_cls
        
        # Validate
        self._validate()
    
    def _validate(self):
        """Validate configuration"""
        assert self.model.model_size in ['tiny224', 'small224', 'base224', 'base384'], \
            "model_size must be one of: tiny224, small224, base224, base384"
        
        assert self.data.n_cls in [2, 3, 4], \
            "n_cls must be 2, 3, or 4"
        
        assert self.training.batch_size > 0, \
            "batch_size must be positive"
        
        assert 0 < self.training.learning_rate < 1, \
            "learning_rate must be between 0 and 1"
    
    def save(self, path: str):
        """Save configuration to JSON file"""
        import json
        with open(path, 'w') as f:
            json.dump(self.__dict__, f, indent=4, default=str)
    
    @classmethod
    def load(cls, path: str):
        """Load configuration from JSON file"""
        import json
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls(**config_dict)
    
    def to_dict(self):
        """Convert config to dictionary"""
        return {
            'model': self.model.__dict__,
            'data': self.data.__dict__,
            'training': self.training.__dict__,
            'experiment_name': self.experiment_name,
            'seed': self.seed,
            'save_dir': self.save_dir,
            'log_dir': self.log_dir,
            'results_dir': self.results_dir,
            'device': self.device,
        }
    
    def __str__(self):
        """Pretty print configuration"""
        lines = ["=" * 80]
        lines.append("RespirAI Paper Model Configuration")
        lines.append("=" * 80)
        
        lines.append("\n[Model Configuration]")
        for k, v in self.model.__dict__.items():
            lines.append(f"  {k}: {v}")
        
        lines.append("\n[Data Configuration]")
        for k, v in self.data.__dict__.items():
            lines.append(f"  {k}: {v}")
        
        lines.append("\n[Training Configuration]")
        for k, v in self.training.__dict__.items():
            lines.append(f"  {k}: {v}")
        
        lines.append("\n[Experiment Configuration]")
        lines.append(f"  experiment_name: {self.experiment_name}")
        lines.append(f"  seed: {self.seed}")
        lines.append(f"  device: {self.device}")
        
        lines.append("=" * 80)
        return "\n".join(lines)


def get_default_config():
    """Get default configuration"""
    return Config()


def get_quick_test_config():
    """Get configuration for quick testing (small model, few epochs)"""
    config = Config()
    config.model.model_size = 'tiny224'
    config.training.epochs = 5
    config.training.batch_size = 4
    config.data.raw_augment = 0
    return config


def get_paper_config():
    """Get exact configuration from paper"""
    config = Config()
    config.model.model_size = 'base384'
    config.model.imagenet_pretrain = True
    config.model.audioset_pretrain = True
    config.training.learning_rate = 5e-5
    config.training.epochs = 50
    config.training.batch_size = 8
    config.training.weighted_loss = True
    config.training.use_ma = True
    config.data.desired_length = 8
    config.data.raw_augment = 2
    return config


if __name__ == '__main__':
    # Test configuration
    config = get_default_config()
    print(config)
    
    # Test save/load
    config.save('test_config.json')
    loaded_config = Config.load('test_config.json')
    print("\nConfiguration loaded successfully!")
