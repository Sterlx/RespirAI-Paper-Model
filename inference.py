"""
Example: Using Trained Model for Inference
===========================================

This script demonstrates how to load a trained model and make predictions
on new respiratory sound recordings.
"""

import torch
import torchaudio
import numpy as np
from config import Config
from model import create_model


def load_trained_model(checkpoint_path, device='cuda'):
    """
    Load a trained model from checkpoint
    
    Args:
        checkpoint_path: Path to .pth checkpoint file
        device: 'cuda' or 'cpu'
    
    Returns:
        model: Loaded model in eval mode
        config: Configuration used for training
    """
    print(f'Loading model from {checkpoint_path}...')
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Create model from saved config
    config = Config()
    if 'config' in checkpoint:
        # Update config from checkpoint
        for key, value in checkpoint['config'].items():
            if hasattr(config, key):
                setattr(config, key, value)
    
    # Create model
    model = create_model(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f'Model loaded successfully!')
    print(f'Trained for {checkpoint.get("epoch", "?")} epochs')
    if 'metrics' in checkpoint:
        metrics = checkpoint['metrics']
        print(f'Best ICBHI Score: {metrics.get("icbhi_score", "?"):.2f}%')
    
    return model, config


def preprocess_audio(audio_path, config):
    """
    Load and preprocess audio file
    
    Args:
        audio_path: Path to .wav file
        config: Configuration object
    
    Returns:
        spectrogram: [1, 1, F, T] tensor
        audio: [1, T] tensor
    """
    # Load audio
    audio, sr = torchaudio.load(audio_path)
    
    # Resample if necessary
    if sr != config.data.sample_rate:
        resampler = torchaudio.transforms.Resample(sr, config.data.sample_rate)
        audio = resampler(audio)
    
    # Pad or trim to desired length
    target_length = config.data.desired_length * config.data.sample_rate
    if audio.shape[1] < target_length:
        # Pad
        padding = target_length - audio.shape[1]
        audio = torch.nn.functional.pad(audio, (0, padding))
    else:
        # Trim
        audio = audio[:, :target_length]
    
    # Generate mel-spectrogram
    spectrogram = torchaudio.compliance.kaldi.fbank(
        audio,
        htk_compat=True,
        sample_frequency=config.data.sample_rate,
        use_energy=False,
        window_type='hanning',
        num_mel_bins=config.data.n_mels,
        dither=0.0,
        frame_shift=10
    )
    
    # Normalize (same as training)
    mean = -4.2677393
    std = 4.5689974
    spectrogram = (spectrogram - mean) / (std * 2)
    
    # Add batch and channel dimensions: [T, F] -> [1, 1, F, T]
    spectrogram = spectrogram.unsqueeze(0).transpose(2, 3)
    
    # Prepare audio for Wav2Vec2: [1, T] -> [1, T]
    audio = audio.squeeze(0).unsqueeze(0)
    
    return spectrogram, audio


@torch.no_grad()
def predict(model, spectrogram, audio, config, device='cuda'):
    """
    Make prediction on preprocessed audio
    
    Args:
        model: Trained model
        spectrogram: [1, 1, F, T] tensor
        audio: [1, T] tensor
        config: Configuration object
        device: 'cuda' or 'cpu'
    
    Returns:
        class_idx: Predicted class index
        class_name: Predicted class name
        probabilities: Class probabilities (numpy array)
    """
    # Move to device
    spectrogram = spectrogram.to(device)
    audio = audio.to(device)
    
    # Forward pass
    logits = model(spectrogram, audio)
    
    # Get probabilities
    probs = torch.softmax(logits, dim=1)
    probs_np = probs.cpu().numpy()[0]
    
    # Get prediction
    pred_idx = torch.argmax(probs, dim=1).item()
    pred_name = config.data.cls_list[pred_idx]
    
    return pred_idx, pred_name, probs_np


def predict_audio_file(model, audio_path, config, device='cuda'):
    """
    Complete pipeline: load audio, preprocess, and predict
    
    Args:
        model: Trained model
        audio_path: Path to .wav file
        config: Configuration object
        device: 'cuda' or 'cpu'
    
    Returns:
        results: Dictionary with prediction results
    """
    print(f'\nProcessing: {audio_path}')
    
    # Preprocess
    spectrogram, audio = preprocess_audio(audio_path, config)
    
    # Predict
    class_idx, class_name, probs = predict(model, spectrogram, audio, config, device)
    
    # Format results
    results = {
        'file': audio_path,
        'predicted_class': class_name,
        'predicted_idx': class_idx,
        'probabilities': {
            name: float(prob)
            for name, prob in zip(config.data.cls_list, probs)
        },
        'confidence': float(probs[class_idx])
    }
    
    return results


def print_prediction(results):
    """Pretty print prediction results"""
    print('\n' + '='*60)
    print('PREDICTION RESULTS')
    print('='*60)
    print(f'File: {results["file"]}')
    print(f'\nPredicted Class: {results["predicted_class"].upper()}')
    print(f'Confidence: {results["confidence"]*100:.2f}%')
    
    print('\nClass Probabilities:')
    for class_name, prob in results['probabilities'].items():
        bar_length = int(prob * 40)
        bar = '█' * bar_length + '░' * (40 - bar_length)
        print(f'  {class_name:>10}: {bar} {prob*100:>5.2f}%')
    print('='*60 + '\n')


def main():
    """Example usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Respiratory Sound Classification - Inference')
    parser.add_argument('--audio', type=str, required=True,
                       help='Path to audio file (.wav)')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to use')
    
    args = parser.parse_args()
    
    # Check CUDA
    if args.device == 'cuda' and not torch.cuda.is_available():
        print('Warning: CUDA not available, using CPU')
        args.device = 'cpu'
    
    # Load model
    model, config = load_trained_model(args.checkpoint, args.device)
    
    # Make prediction
    results = predict_audio_file(model, args.audio, config, args.device)
    
    # Print results
    print_prediction(results)
    
    return results


if __name__ == '__main__':
    # Example usage:
    # python inference.py --audio ./data/ICBHI2017/audio/101_1b1_Al_sc_Meditron.wav
    
    results = main()
    
    # Example: Process multiple files
    """
    model, config = load_trained_model('checkpoints/best_model.pth')
    
    audio_files = [
        './data/ICBHI2017/audio/101_1b1_Al_sc_Meditron.wav',
        './data/ICBHI2017/audio/102_1b1_Ar_sc_Meditron.wav',
        # ... more files
    ]
    
    for audio_file in audio_files:
        results = predict_audio_file(model, audio_file, config)
        print_prediction(results)
    """
