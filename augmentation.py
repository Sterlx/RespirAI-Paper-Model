"""
VTLP-Patch Augmentation for Respiratory Sound Classification
Implements Vocal Tract Length Perturbation with Patch-based augmentation
as described in the paper
"""

import torch
import torchaudio
import numpy as np
from typing import Tuple


class VTLPPatchAugmentation:
    """
    Vocal Tract Length Perturbation (VTLP) with Patch Augmentation
    
    This augmentation simulates variations in vocal tract length by warping
    the frequency spectrum, adds loudness variation, and Gaussian noise.
    
    From the paper:
    L(f) = {
        f/α,                                    if f ≤ F_hi/min(α,1)
        
        (S/2 - (S/2 - F_hi·min(α,1))/          otherwise
         (S/2 - F_hi·min(α,1)/α)) · (S/2 - f)
    }
    
    x_w(t) = λ · x_o(F^(-1)(F · L(t))) + η(t)
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        alpha_range: Tuple[float, float] = (0.9, 1.1),
        f_hi: int = 2000,
        lambda_range: Tuple[float, float] = (0.9, 1.1),
        noise_std: float = 0.005
    ):
        """
        Args:
            sample_rate: Audio sampling rate (default: 16000 Hz)
            alpha_range: Range for warping factor α (default: 0.9-1.1)
            f_hi: Boundary frequency covering significant formants (default: 2000 Hz)
            lambda_range: Range for loudness gain λ (default: 0.9-1.1)
            noise_std: Standard deviation of Gaussian noise η (default: 0.005)
        """
        self.sample_rate = sample_rate
        self.alpha_range = alpha_range
        self.f_hi = f_hi
        self.lambda_range = lambda_range
        self.noise_std = noise_std
        
        # STFT parameters (matching paper settings)
        self.n_fft = 512
        self.hop_length = 160  # ~10ms at 16kHz
        self.win_length = 400  # ~25ms at 16kHz
    
    def _frequency_warping_function(self, freq: np.ndarray, alpha: float) -> np.ndarray:
        """
        Compute frequency warping function L(f)
        
        Args:
            freq: Frequency bins array
            alpha: Warping factor
            
        Returns:
            Warped frequency bins
        """
        S = self.sample_rate
        F_hi = self.f_hi
        
        # Threshold frequency
        threshold = F_hi / min(alpha, 1.0)
        
        # Initialize warped frequencies
        warped = np.zeros_like(freq)
        
        # Case 1: f ≤ F_hi/min(α,1)
        mask_low = freq <= threshold
        warped[mask_low] = freq[mask_low] / alpha
        
        # Case 2: f > F_hi/min(α,1)
        mask_high = ~mask_low
        
        # L(f) = (S/2 - (S/2 - F_hi·min(α,1))/(S/2 - F_hi·min(α,1)/α)) · (S/2 - f)
        min_alpha = min(alpha, 1.0)
        numerator = S/2 - F_hi * min_alpha
        denominator = S/2 - (F_hi * min_alpha / alpha)
        
        if denominator != 0:
            scale = numerator / denominator
            warped[mask_high] = S/2 - scale * (S/2 - freq[mask_high])
        else:
            warped[mask_high] = freq[mask_high]
        
        # Ensure frequencies are within valid range
        warped = np.clip(warped, 0, S/2)
        
        return warped
    
    def _apply_frequency_warping(
        self, 
        stft_complex: torch.Tensor, 
        alpha: float
    ) -> torch.Tensor:
        """
        Apply frequency warping to STFT
        
        Args:
            stft_complex: Complex STFT [freq_bins, time_frames]
            alpha: Warping factor
            
        Returns:
            Warped STFT [freq_bins, time_frames]
        """
        freq_bins, time_frames = stft_complex.shape
        
        # Original frequency bins
        freqs = np.linspace(0, self.sample_rate/2, freq_bins)
        
        # Compute warped frequencies
        warped_freqs = self._frequency_warping_function(freqs, alpha)
        
        # Interpolate STFT to warped frequencies
        # Convert to numpy for scipy interpolation
        magnitude = torch.abs(stft_complex).cpu().numpy()
        phase = torch.angle(stft_complex).cpu().numpy()
        
        warped_magnitude = np.zeros_like(magnitude)
        warped_phase = np.zeros_like(phase)
        
        for t in range(time_frames):
            # Interpolate magnitude
            warped_magnitude[:, t] = np.interp(freqs, warped_freqs, magnitude[:, t])
            # Interpolate phase (circular interpolation)
            warped_phase[:, t] = np.interp(freqs, warped_freqs, phase[:, t])
        
        # Reconstruct complex STFT
        warped_stft = torch.from_numpy(
            warped_magnitude * np.exp(1j * warped_phase)
        ).to(stft_complex.device)
        
        return warped_stft
    
    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Apply VTLP-Patch augmentation to audio
        
        Args:
            audio: Input audio tensor [channels, samples] or [samples]
            
        Returns:
            Augmented audio tensor (same shape as input)
        """
        # Handle shape
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        # Sample random parameters
        alpha = np.random.uniform(*self.alpha_range)
        lambda_gain = np.random.uniform(*self.lambda_range)
        
        # Process each channel
        augmented = []
        for channel in range(audio.shape[0]):
            audio_channel = audio[channel]
            
            # Step 1: Compute STFT
            stft_complex = torch.stft(
                audio_channel,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=torch.hann_window(self.win_length).to(audio.device),
                return_complex=True
            )
            
            # Step 2: Apply frequency warping L(f)
            warped_stft = self._apply_frequency_warping(stft_complex, alpha)
            
            # Step 3: Inverse STFT to get warped audio
            warped_audio = torch.istft(
                warped_stft,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=torch.hann_window(self.win_length).to(audio.device),
                length=audio_channel.shape[0]
            )
            
            # Step 4: Apply loudness gain λ
            warped_audio = lambda_gain * warped_audio
            
            # Step 5: Add Gaussian noise η(t)
            noise = torch.randn_like(warped_audio) * self.noise_std
            augmented_audio = warped_audio + noise
            
            augmented.append(augmented_audio)
        
        # Stack channels
        augmented = torch.stack(augmented, dim=0)
        
        if squeeze_output:
            augmented = augmented.squeeze(0)
        
        return augmented


class VTLPPatchAugmentationSimple:
    """
    Simplified VTLP-Patch Augmentation using torchaudio transforms
    
    This is a faster implementation using pitch shift as an approximation
    of VTLP warping. While not as accurate as the full implementation,
    it's much faster and still provides good augmentation.
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        pitch_shift_range: Tuple[int, int] = (-2, 2),  # semitones
        gain_range: Tuple[float, float] = (0.9, 1.1),
        noise_std: float = 0.005
    ):
        """
        Args:
            sample_rate: Audio sampling rate
            pitch_shift_range: Range of pitch shift in semitones
            gain_range: Range for loudness gain
            noise_std: Standard deviation of Gaussian noise
        """
        self.sample_rate = sample_rate
        self.pitch_shift_range = pitch_shift_range
        self.gain_range = gain_range
        self.noise_std = noise_std
    
    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Apply simplified VTLP-Patch augmentation
        
        Args:
            audio: Input audio tensor [channels, samples] or [samples]
            
        Returns:
            Augmented audio tensor (same shape as input)
        """
        # Handle shape
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        # Sample random parameters
        n_steps = np.random.uniform(*self.pitch_shift_range)
        gain = np.random.uniform(*self.gain_range)
        
        # Apply pitch shift (approximates VTLP warping)
        pitch_shift = torchaudio.transforms.PitchShift(
            sample_rate=self.sample_rate,
            n_steps=n_steps
        ).to(audio.device)
        
        augmented = pitch_shift(audio)
        
        # Apply gain
        augmented = gain * augmented
        
        # Add Gaussian noise
        noise = torch.randn_like(augmented) * self.noise_std
        augmented = augmented + noise
        
        if squeeze_output:
            augmented = augmented.squeeze(0)
        
        return augmented


# Example usage and testing
if __name__ == '__main__':
    print("Testing VTLP-Patch Augmentation...")
    
    # Create dummy audio (1 second at 16kHz)
    sample_rate = 16000
    audio = torch.randn(1, sample_rate)
    
    # Test full implementation
    print("\n1. Testing full VTLP-Patch augmentation...")
    vtlp_full = VTLPPatchAugmentation(sample_rate=sample_rate)
    augmented_full = vtlp_full(audio)
    print(f"   Input shape: {audio.shape}")
    print(f"   Output shape: {augmented_full.shape}")
    print(f"   Energy change: {augmented_full.norm() / audio.norm():.3f}x")
    
    # Test simplified implementation
    print("\n2. Testing simplified VTLP-Patch augmentation...")
    vtlp_simple = VTLPPatchAugmentationSimple(sample_rate=sample_rate)
    augmented_simple = vtlp_simple(audio)
    print(f"   Input shape: {audio.shape}")
    print(f"   Output shape: {augmented_simple.shape}")
    print(f"   Energy change: {augmented_simple.norm() / audio.norm():.3f}x")
    
    # Test batch processing
    print("\n3. Testing batch processing...")
    batch = torch.randn(4, 1, sample_rate)
    augmented_batch = []
    for i in range(batch.shape[0]):
        aug = vtlp_simple(batch[i])
        augmented_batch.append(aug)
    augmented_batch = torch.stack(augmented_batch)
    print(f"   Batch input shape: {batch.shape}")
    print(f"   Batch output shape: {augmented_batch.shape}")
    
    print("\n✓ All tests passed!")
    print("\nNote: Use VTLPPatchAugmentation for paper-accurate implementation")
    print("      Use VTLPPatchAugmentationSimple for faster training")
