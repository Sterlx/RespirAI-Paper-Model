"""
AST (Audio Spectrogram Transformer) + Wav2Vec2 + Co-Attention Fusion Model
Implements the exact architecture from the paper:
"Respiratory sounds classification by fusing the time-domain and 2D spectral features"
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
import timm
from transformers import Wav2Vec2Model, Wav2Vec2Config
from timm.models.layers import to_2tuple, trunc_normal_
import numpy as np


class PatchEmbed(nn.Module):
    """
    2D Image to Patch Embedding
    Override timm's PatchEmbed to handle flexible input shapes
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=1, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]
        return x


class CoAttentionFusion(nn.Module):
    """
    Co-Attention Fusion Module
    Fuses time-domain features (Wav2Vec2) and spectral features (AST)
    using cross-attention mechanism
    """
    def __init__(self, embed_dim=768, num_heads=8, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.scale = embed_dim ** -0.5
        
        # Query, Key, Value projections for cross-attention
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        
        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
    
    def forward(self, spectral_features, time_features):
        """
        Args:
            spectral_features: [B, N, D] from AST
            time_features: [B, M, D] from Wav2Vec2
        Returns:
            fused_features: [B, D]
        """
        B = spectral_features.shape[0]
        
        # Normalize inputs
        spectral_features = self.norm1(spectral_features)
        time_features = self.norm2(time_features)
        
        # Cross-attention: Query from spectral, Key & Value from time
        Q = self.q_proj(spectral_features)  # [B, N, D]
        K = self.k_proj(time_features)       # [B, M, D]
        V = self.v_proj(time_features)       # [B, M, D]
        
        # Compute attention scores
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [B, N, M]
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        
        # Apply attention to values
        fused = torch.matmul(attn, V)  # [B, N, D]
        fused = self.out_proj(fused)
        fused = self.proj_dropout(fused)
        
        # Global average pooling
        fused = fused.mean(dim=1)  # [B, D]
        
        return fused


class ASTWav2Vec2Model(nn.Module):
    """
    Complete model combining AST, Wav2Vec2, and Co-Attention Fusion
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Model parameters (will be updated by _init_ast)
        self.embed_dim = 768  # Default, updated based on model size
        self.num_classes = config.model.num_classes
        
        # Initialize AST (Audio Spectrogram Transformer)
        # This will update self.embed_dim to match the actual model
        self._init_ast()
        
        # Initialize Wav2Vec2 for time-domain features
        self._init_wav2vec2()
        
        # Projection layer to match Wav2Vec2 (768-dim) to AST embedding dimension
        self.wav2vec2_projection = nn.Linear(768, self.embed_dim) if self.embed_dim != 768 else nn.Identity()
        
        # Co-attention fusion module (use actual embedding dimension)
        self.coattention = CoAttentionFusion(
            embed_dim=self.embed_dim,
            num_heads=config.model.coattention_heads,
            dropout=config.model.coattention_dropout
        )
        
        # Classification head (use actual embedding dimension)
        classifier_hidden = config.model.classifier_hidden if config.model.classifier_hidden <= self.embed_dim else self.embed_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, classifier_hidden),
            nn.GELU(),
            nn.Dropout(config.training.dropout),
            nn.Linear(classifier_hidden, self.num_classes)
        )
        
        # For PatchMix
        self.mix_beta = config.training.mix_beta if config.training.use_patchmix else 0
    
    def _init_ast(self):
        """Initialize Audio Spectrogram Transformer"""
        config = self.config
        
        # Check timm version
        print(f'Using timm version: {timm.__version__}')
        
        # Override timm's PatchEmbed
        timm.models.vision_transformer.PatchEmbed = PatchEmbed
        
        # Create model based on size
        model_size = config.model.model_size
        imagenet_pretrain = config.model.imagenet_pretrain
        audioset_pretrain = config.model.audioset_pretrain
        
        print(f'Creating AST model: {model_size}')
        print(f'ImageNet pretrain: {imagenet_pretrain}')
        print(f'AudioSet pretrain: {audioset_pretrain}')
        
        if model_size == 'tiny224':
            self.ast = timm.create_model('vit_deit_tiny_distilled_patch16_224', pretrained=imagenet_pretrain)
        elif model_size == 'small224':
            self.ast = timm.create_model('vit_deit_small_distilled_patch16_224', pretrained=imagenet_pretrain)
        elif model_size == 'base224':
            self.ast = timm.create_model('vit_deit_base_distilled_patch16_224', pretrained=imagenet_pretrain)
        elif model_size == 'base384':
            self.ast = timm.create_model('vit_deit_base_distilled_patch16_384', pretrained=imagenet_pretrain)
        else:
            raise ValueError(f'Unknown model size: {model_size}')
        
        # Store original parameters
        self.original_num_patches = self.ast.patch_embed.num_patches
        self.original_hw = int(self.original_num_patches ** 0.5)
        self.original_embedding_dim = self.ast.pos_embed.shape[2]
        
        # Update embed_dim to match actual model (tiny=192, small=384, base=768)
        self.embed_dim = self.original_embedding_dim
        
        # Calculate new patch dimensions
        fstride = config.model.ast_fstride
        tstride = config.model.ast_tstride
        input_fdim = config.model.ast_input_fdim
        input_tdim = config.model.ast_input_tdim
        
        f_dim, t_dim = self._get_ast_shape(fstride, tstride, input_fdim, input_tdim)
        num_patches = f_dim * t_dim
        
        print(f'Frequency stride: {fstride}, Time stride: {tstride}')
        print(f'Number of patches: {num_patches} ({f_dim} x {t_dim})')
        
        self.ast.patch_embed.num_patches = num_patches
        
        # Update patch embedding projection (from 3 channels to 1 channel for spectrogram)
        new_proj = nn.Conv2d(1, self.original_embedding_dim, kernel_size=(16, 16), 
                            stride=(fstride, tstride))
        if imagenet_pretrain:
            # Average RGB weights to grayscale
            new_proj.weight = nn.Parameter(
                torch.sum(self.ast.patch_embed.proj.weight, dim=1).unsqueeze(1)
            )
            new_proj.bias = self.ast.patch_embed.proj.bias
        self.ast.patch_embed.proj = new_proj
        
        # Update positional embedding
        self._update_positional_embedding(f_dim, t_dim, num_patches, imagenet_pretrain)
        
        # Load AudioSet pretrained weights if specified
        if audioset_pretrain:
            self._load_audioset_weights(f_dim, t_dim, num_patches)
    
    def _get_ast_shape(self, fstride, tstride, input_fdim, input_tdim):
        """Calculate output shape after patch embedding"""
        test_input = torch.randn(1, 1, input_fdim, input_tdim)
        test_proj = nn.Conv2d(1, self.original_embedding_dim, kernel_size=(16, 16), 
                             stride=(fstride, tstride))
        test_out = test_proj(test_input)
        f_dim = test_out.shape[2]
        t_dim = test_out.shape[3]
        return f_dim, t_dim
    
    def _update_positional_embedding(self, f_dim, t_dim, num_patches, imagenet_pretrain):
        """Update positional embedding for new input size"""
        if imagenet_pretrain:
            # Get positional embedding from pretrained model (skip cls and dist tokens)
            new_pos_embed = self.ast.pos_embed[:, 2:, :].detach().reshape(
                1, self.original_num_patches, self.original_embedding_dim
            ).transpose(1, 2).reshape(
                1, self.original_embedding_dim, self.original_hw, self.original_hw
            )
            
            # Interpolate to new size
            if t_dim <= self.original_hw:
                # Cut from middle
                start = int(self.original_hw / 2) - int(t_dim / 2)
                new_pos_embed = new_pos_embed[:, :, :, start:start + t_dim]
            else:
                # Interpolate
                new_pos_embed = F.interpolate(
                    new_pos_embed, size=(self.original_hw, t_dim), mode='bilinear'
                )
            
            if f_dim <= self.original_hw:
                # Cut from middle
                start = int(self.original_hw / 2) - int(f_dim / 2)
                new_pos_embed = new_pos_embed[:, :, start:start + f_dim, :]
            else:
                # Interpolate
                new_pos_embed = F.interpolate(
                    new_pos_embed, size=(f_dim, t_dim), mode='bilinear'
                )
            
            # Flatten and concatenate with cls and dist tokens
            new_pos_embed = new_pos_embed.reshape(
                1, self.original_embedding_dim, num_patches
            ).transpose(1, 2)
            self.ast.pos_embed = nn.Parameter(
                torch.cat([self.ast.pos_embed[:, :2, :].detach(), new_pos_embed], dim=1)
            )
        else:
            # Random initialization
            new_pos_embed = nn.Parameter(
                torch.zeros(1, num_patches + 2, self.original_embedding_dim)
            )
            self.ast.pos_embed = new_pos_embed
            trunc_normal_(self.ast.pos_embed, std=0.02)
    
    def _load_audioset_weights(self, f_dim, t_dim, num_patches):
        """Load AudioSet pretrained weights"""
        pretrained_path = os.path.join(
            self.config.pretrained_dir, 'audioset_16_16_0.4422.pth'
        )
        
        if not os.path.exists(pretrained_path):
            print(f'Warning: AudioSet weights not found at {pretrained_path}')
            print('Model will use only ImageNet pretrained weights')
            return
        
        print(f'Loading AudioSet pretrained weights from {pretrained_path}')
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = torch.load(pretrained_path, map_location=device)
        
        # Load weights
        current_state = self.ast.state_dict()
        loaded_keys = []
        
        for k in weights.keys():
            # Remove 'module.' prefix if present
            key = k.replace('module.v.', '') if 'module.v.' in k else k
            
            if key in current_state and current_state[key].size() == weights[k].size():
                current_state[key] = weights[k]
                loaded_keys.append(key)
        
        self.ast.load_state_dict(current_state, strict=False)
        print(f'Loaded {len(loaded_keys)} keys from AudioSet pretrained model')
    
    def _init_wav2vec2(self):
        """Initialize Wav2Vec2 for time-domain features"""
        print(f'Loading Wav2Vec2 model: {self.config.model.wav2vec2_model}')
        
        try:
            self.wav2vec2 = Wav2Vec2Model.from_pretrained(
                self.config.model.wav2vec2_model
            )
            print('Wav2Vec2 loaded successfully from HuggingFace')
        except Exception as e:
            print(f'Error loading Wav2Vec2 from HuggingFace: {e}')
            
            # Try local path
            local_path = os.path.join(
                self.config.pretrained_dir, 
                'wav2vec2-base-960h'
            )
            print(f'Checking local cache at: {local_path}')
            
            if os.path.exists(local_path) and os.path.isdir(local_path):
                try:
                    print('Loading from local cache (this may take a minute)...')
                    self.wav2vec2 = Wav2Vec2Model.from_pretrained(
                        local_path,
                        local_files_only=True
                    )
                    print('Wav2Vec2 loaded successfully from local cache')
                except Exception as local_e:
                    print(f'Error loading from local cache: {local_e}')
                    print('Creating Wav2Vec2 from config (randomly initialized)')
                    wav2vec2_config = Wav2Vec2Config()
                    self.wav2vec2 = Wav2Vec2Model(wav2vec2_config)
                    print('Warning: Using randomly initialized Wav2Vec2 (performance will be reduced)')
            else:
                print('Local cache not found, creating from config (randomly initialized)')
                wav2vec2_config = Wav2Vec2Config()
                self.wav2vec2 = Wav2Vec2Model(wav2vec2_config)
                print('Warning: Using randomly initialized Wav2Vec2 (performance will be reduced)')
        
        # Freeze Wav2Vec2 (optional - can be fine-tuned)
        # for param in self.wav2vec2.parameters():
        #     param.requires_grad = False
    
    def forward_ast(self, x):
        """Forward pass through AST"""
        # x: [B, 1, F, T] spectrogram
        B = x.shape[0]
        
        # Transpose for correct patch embedding
        x = x.transpose(2, 3)  # [B, 1, T, F]
        
        # Patch embedding
        x = self.ast.patch_embed(x)  # [B, num_patches, embed_dim]
        
        # Add cls and dist tokens
        cls_tokens = self.ast.cls_token.expand(B, -1, -1)
        dist_token = self.ast.dist_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, dist_token, x), dim=1)  # [B, 2+num_patches, embed_dim]
        
        # Add positional embedding
        x = x + self.ast.pos_embed
        x = self.ast.pos_drop(x)
        
        # Transformer blocks
        for blk in self.ast.blocks:
            x = blk(x)
        
        x = self.ast.norm(x)  # [B, 2+num_patches, embed_dim]
        
        return x
    
    def forward_wav2vec2(self, audio):
        """Forward pass through Wav2Vec2"""
        # audio: [B, T] or [B, 1, T]
        if audio.dim() == 3:
            audio = audio.squeeze(1)  # [B, T]
        
        # Wav2Vec2 forward (always outputs 768-dim)
        outputs = self.wav2vec2(audio)
        time_features = outputs.last_hidden_state  # [B, num_frames, 768]
        
        # Project to match AST embedding dimension
        time_features = self.wav2vec2_projection(time_features)  # [B, num_frames, embed_dim]
        
        return time_features
    
    @autocast()
    def forward(self, spectrogram, audio, labels=None, use_patchmix=False):
        """
        Forward pass
        
        Args:
            spectrogram: [B, 1, F, T] mel-spectrogram
            audio: [B, T] raw audio waveform
            labels: [B] class labels (optional, for PatchMix)
            use_patchmix: whether to use PatchMix augmentation
        
        Returns:
            logits: [B, num_classes] classification logits
            or (logits, mixup_info) if use_patchmix=True
        """
        # Extract features
        spectral_features = self.forward_ast(spectrogram)  # [B, N, D]
        time_features = self.forward_wav2vec2(audio)       # [B, M, D]
        
        # Co-attention fusion
        fused_features = self.coattention(spectral_features, time_features)  # [B, D]
        
        # Classification
        logits = self.classifier(fused_features)  # [B, num_classes]
        
        if use_patchmix:
            # Return mixup info for loss calculation
            return logits, None  # Placeholder
        else:
            return logits
    
    def extract_features(self, spectrogram, audio):
        """
        Extract fused features without classification
        Useful for visualization or transfer learning
        """
        with torch.no_grad():
            spectral_features = self.forward_ast(spectrogram)
            time_features = self.forward_wav2vec2(audio)
            fused_features = self.coattention(spectral_features, time_features)
        return fused_features


def create_model(config):
    """Factory function to create model"""
    model = ASTWav2Vec2Model(config)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print('=' * 80)
    print('Model created successfully!')
    print(f'Total parameters: {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}')
    print('=' * 80)
    
    return model


if __name__ == '__main__':
    # Test model creation
    from config import get_default_config
    
    config = get_default_config()
    model = create_model(config)
    
    # Test forward pass
    batch_size = 2
    spec = torch.randn(batch_size, 1, 256, 1024)  # [B, 1, F, T]
    audio = torch.randn(batch_size, 128000)        # [B, T]
    
    print('\nTesting forward pass...')
    output = model(spec, audio)
    print(f'Input spectrogram shape: {spec.shape}')
    print(f'Input audio shape: {audio.shape}')
    print(f'Output shape: {output.shape}')
    print('\nModel test successful!')
