"""
Training script for AST + Wav2Vec2 + Co-Attention Model
Implements training loop with SpecAugment, weighted loss, and evaluation metrics
"""

import os
import time
import json
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from config import Config, get_paper_config
from model import create_model
from data_loader import create_dataloaders


class SpecAugment(nn.Module):
    """
    SpecAugment: A Simple Data Augmentation Method for ASR
    Applies frequency and time masking to spectrograms
    """
    def __init__(self, freq_mask_param=48, time_mask_param=192, 
                 num_freq_masks=2, num_time_masks=2, mask_value='mean'):
        super().__init__()
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        self.mask_value = mask_value
    
    def forward(self, spec):
        """
        Args:
            spec: [B, 1, F, T] spectrogram
        Returns:
            masked_spec: [B, 1, F, T] masked spectrogram
        """
        B, C, F, T = spec.shape
        
        # Clone to avoid modifying original
        masked_spec = spec.clone()
        
        # Get mask value
        if self.mask_value == 'mean':
            mask_val = masked_spec.mean()
        else:
            mask_val = 0.0
        
        for b in range(B):
            # Frequency masking
            for _ in range(self.num_freq_masks):
                f = int(np.random.uniform(0, self.freq_mask_param))
                f0 = int(np.random.uniform(0, F - f))
                masked_spec[b, :, f0:f0+f, :] = mask_val
            
            # Time masking
            for _ in range(self.num_time_masks):
                t = int(np.random.uniform(0, self.time_mask_param))
                t0 = int(np.random.uniform(0, T - t))
                masked_spec[b, :, :, t0:t0+t] = mask_val
        
        return masked_spec


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def set_seed(seed):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def get_icbhi_score(hits, counts):
    """
    Calculate ICBHI evaluation score
    Args:
        hits: array of correct predictions per class
        counts: array of total samples per class
    Returns:
        sp: specificity (normal class accuracy)
        se: sensitivity (abnormal classes accuracy)
        score: average of sp and se
    """
    sp = hits[0] / (counts[0] + 1e-10) * 100  # Normal accuracy
    se = sum(hits[1:]) / (sum(counts[1:]) + 1e-10) * 100  # Abnormal accuracy
    score = (sp + se) / 2.0
    return sp, se, score


def train_epoch(model, train_loader, criterion, optimizer, config, epoch, scaler=None):
    """Train for one epoch"""
    model.train()
    
    losses = AverageMeter()
    batch_time = AverageMeter()
    
    # Create SpecAugment
    if config.training.specaug_policy:
        specaug = SpecAugment(
            freq_mask_param=config.training.freq_mask_param,
            time_mask_param=config.training.time_mask_param,
            num_freq_masks=config.training.num_freq_masks,
            num_time_masks=config.training.num_time_masks,
            mask_value=config.training.specaug_mask
        ).to(config.device)
    else:
        specaug = None
    
    end = time.time()
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{config.training.epochs}')
    
    for batch_idx, (spec, labels, audio) in enumerate(pbar):
        # Move to device
        spec = spec.to(config.device)
        labels = labels.to(config.device)
        audio = audio.to(config.device)
        
        # Apply SpecAugment during training
        if specaug is not None:
            spec = specaug(spec)
        
        # Forward pass with mixed precision
        if config.training.mixed_precision and scaler is not None:
            with autocast():
                logits = model(spec, audio)
                loss = criterion(logits, labels)
            
            # Backward pass
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(spec, audio)
            loss = criterion(logits, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # Update metrics
        losses.update(loss.item(), spec.size(0))
        batch_time.update(time.time() - end)
        end = time.time()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{losses.avg:.4f}',
            'time': f'{batch_time.avg:.2f}s'
        })
    
    return losses.avg


@torch.no_grad()
def evaluate(model, test_loader, criterion, config):
    """Evaluate model on test set"""
    model.eval()
    
    losses = AverageMeter()
    all_preds = []
    all_labels = []
    all_probs = []
    
    pbar = tqdm(test_loader, desc='Evaluating')
    
    for spec, labels, audio in pbar:
        # Move to device
        spec = spec.to(config.device)
        labels = labels.to(config.device)
        audio = audio.to(config.device)
        
        # Forward pass
        logits = model(spec, audio)
        loss = criterion(logits, labels)
        
        # Get predictions
        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        
        # Store results
        losses.update(loss.item(), spec.size(0))
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
    
    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds) * 100
    
    # Per-class metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average=None, zero_division=0
    )
    
    # Calculate ICBHI score
    hits = np.zeros(config.data.n_cls)
    counts = np.zeros(config.data.n_cls)
    for i in range(config.data.n_cls):
        mask = (all_labels == i)
        counts[i] = mask.sum()
        hits[i] = ((all_preds == i) & mask).sum()
    
    sp, se, icbhi_score = get_icbhi_score(hits, counts)
    
    # Calculate confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    metrics = {
        'loss': losses.avg,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'sp': sp,  # Specificity
        'se': se,  # Sensitivity
        'icbhi_score': icbhi_score,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs
    }
    
    return metrics


def print_metrics(metrics, config):
    """Pretty print evaluation metrics"""
    print('\n' + '='*80)
    print('EVALUATION METRICS')
    print('='*80)
    print(f'Loss:         {metrics["loss"]:.4f}')
    print(f'Accuracy:     {metrics["accuracy"]:.2f}%')
    print(f'ICBHI Score:  {metrics["icbhi_score"]:.2f}%')
    print(f'Specificity:  {metrics["sp"]:.2f}%')
    print(f'Sensitivity:  {metrics["se"]:.2f}%')
    
    print('\nPer-Class Metrics:')
    print(f'{"Class":<15} {"Precision":>10} {"Recall":>10} {"F1-Score":>10}')
    print('-'*50)
    for i, cls_name in enumerate(config.data.cls_list):
        print(f'{cls_name:<15} {metrics["precision"][i]:>10.4f} '
              f'{metrics["recall"][i]:>10.4f} {metrics["f1"][i]:>10.4f}')
    
    print('\nConfusion Matrix:')
    cm = metrics['confusion_matrix']
    print(f'{"":>15}', end='')
    for cls_name in config.data.cls_list:
        print(f'{cls_name:>10}', end='')
    print()
    for i, cls_name in enumerate(config.data.cls_list):
        print(f'{cls_name:>15}', end='')
        for j in range(len(config.data.cls_list)):
            print(f'{cm[i, j]:>10}', end='')
        print()
    print('='*80 + '\n')


def save_checkpoint(model, optimizer, epoch, metrics, config, filename='checkpoint.pth'):
    """Save model checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
        'config': config.to_dict()
    }
    
    filepath = os.path.join(config.save_dir, filename)
    torch.save(checkpoint, filepath)
    print(f'Checkpoint saved: {filepath}')


def load_checkpoint(model, optimizer, config, filename='checkpoint.pth'):
    """Load model checkpoint"""
    filepath = os.path.join(config.save_dir, filename)
    
    if not os.path.exists(filepath):
        print(f'Checkpoint not found: {filepath}')
        return 0, {}
    
    print(f'Loading checkpoint: {filepath}')
    checkpoint = torch.load(filepath, map_location=config.device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    epoch = checkpoint['epoch']
    metrics = checkpoint.get('metrics', {})
    
    print(f'Checkpoint loaded (epoch {epoch})')
    return epoch, metrics


def train(config):
    """Main training function"""
    
    print('\n' + '='*80)
    print('TRAINING CONFIGURATION')
    print('='*80)
    print(config)
    
    # Set random seed
    set_seed(config.seed)
    
    # Create data loaders
    train_loader, test_loader, class_weights = create_dataloaders(config)
    
    # Create model
    model = create_model(config)
    model = model.to(config.device)
    
    # Create loss function
    if config.training.weighted_loss:
        class_weights = class_weights.to(config.device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print(f'\nUsing weighted CrossEntropyLoss')
    else:
        criterion = nn.CrossEntropyLoss()
        print(f'\nUsing CrossEntropyLoss')
    
    # Create optimizer
    if config.training.optimizer == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay
        )
    elif config.training.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay
        )
    elif config.training.optimizer == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config.training.learning_rate,
            momentum=config.training.momentum,
            weight_decay=config.training.weight_decay
        )
    else:
        raise ValueError(f'Unknown optimizer: {config.training.optimizer}')
    
    print(f'Optimizer: {config.training.optimizer}')
    
    # Create learning rate scheduler
    if config.training.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.training.epochs
        )
    elif config.training.scheduler == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=20, gamma=0.1
        )
    elif config.training.scheduler == 'reduce_on_plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', patience=5, factor=0.5
        )
    else:
        scheduler = None
    
    # Mixed precision training
    scaler = GradScaler() if config.training.mixed_precision else None
    
    # Load checkpoint if resuming
    start_epoch = 0
    best_score = 0
    if config.resume_checkpoint:
        start_epoch, _ = load_checkpoint(model, optimizer, config, config.resume_checkpoint)
        start_epoch += 1
    
    # Training history
    history = {
        'train_loss': [],
        'test_loss': [],
        'test_accuracy': [],
        'test_icbhi_score': []
    }
    
    # Training loop
    print('\n' + '='*80)
    print('STARTING TRAINING')
    print('='*80 + '\n')
    
    for epoch in range(start_epoch, config.training.epochs):
        # Train
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, config, epoch+1, scaler
        )
        
        # Evaluate
        if (epoch + 1) % config.training.val_freq == 0:
            test_metrics = evaluate(model, test_loader, criterion, config)
            
            # Print metrics
            print_metrics(test_metrics, config)
            
            # Update history
            history['train_loss'].append(train_loss)
            history['test_loss'].append(test_metrics['loss'])
            history['test_accuracy'].append(test_metrics['accuracy'])
            history['test_icbhi_score'].append(test_metrics['icbhi_score'])
            
            # Save best model
            if test_metrics['icbhi_score'] > best_score:
                best_score = test_metrics['icbhi_score']
                save_checkpoint(
                    model, optimizer, epoch+1, test_metrics, config, 
                    'best_model.pth'
                )
                print(f'New best model! ICBHI Score: {best_score:.2f}%\n')
            
            # Save checkpoint
            if (epoch + 1) % config.training.save_freq == 0:
                save_checkpoint(
                    model, optimizer, epoch+1, test_metrics, config,
                    f'checkpoint_epoch_{epoch+1}.pth'
                )
        
        # Update learning rate
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(test_metrics['icbhi_score'])
            else:
                scheduler.step()
        
        # Print learning rate
        current_lr = optimizer.param_groups[0]['lr']
        print(f'Learning rate: {current_lr:.6f}\n')
    
    # Final evaluation
    print('\n' + '='*80)
    print('FINAL EVALUATION')
    print('='*80)
    
    # Load best model
    load_checkpoint(model, optimizer, config, 'best_model.pth')
    
    # Evaluate
    final_metrics = evaluate(model, test_loader, criterion, config)
    print_metrics(final_metrics, config)
    
    # Save history
    history_path = os.path.join(config.save_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        history_json = {k: [float(v) for v in vals] for k, vals in history.items()}
        json.dump(history_json, f, indent=4)
    print(f'Training history saved: {history_path}')
    
    print('\n' + '='*80)
    print('TRAINING COMPLETED')
    print('='*80)
    print(f'Best ICBHI Score: {best_score:.2f}%')
    print(f'Final ICBHI Score: {final_metrics["icbhi_score"]:.2f}%')
    print('='*80 + '\n')
    
    return model, final_metrics, history


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train AST+Wav2Vec2 model')
    parser.add_argument('--config', type=str, default='paper', 
                       choices=['default', 'paper', 'quick'],
                       help='Configuration preset')
    parser.add_argument('--data_folder', type=str, default=None,
                       help='Path to ICBHI dataset')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=None,
                       help='Learning rate')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from checkpoint')
    parser.add_argument('--eval_only', action='store_true',
                       help='Only run evaluation')
    
    args = parser.parse_args()
    
    # Load configuration
    if args.config == 'paper':
        config = get_paper_config()
    else:
        from config import get_default_config, get_quick_test_config
        if args.config == 'quick':
            config = get_quick_test_config()
        else:
            config = get_default_config()
    
    # Override with command line arguments
    if args.data_folder:
        config.data.data_folder = args.data_folder
    if args.epochs:
        config.training.epochs = args.epochs
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.learning_rate:
        config.training.learning_rate = args.learning_rate
    if args.resume:
        config.resume_checkpoint = args.resume
    if args.eval_only:
        config.eval_only = True
    
    # Train
    if config.eval_only:
        print('Evaluation only mode')
        # Create data loaders
        _, test_loader, class_weights = create_dataloaders(config)
        
        # Create model
        model = create_model(config)
        model = model.to(config.device)
        
        # Create loss function
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(config.device))
        
        # Create optimizer (needed for loading checkpoint)
        optimizer = torch.optim.Adam(model.parameters())
        
        # Load checkpoint
        load_checkpoint(model, optimizer, config, config.resume_checkpoint or 'best_model.pth')
        
        # Evaluate
        metrics = evaluate(model, test_loader, criterion, config)
        print_metrics(metrics, config)
    else:
        train(config)
