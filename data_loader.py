"""
Data Loader for ICBHI 2017 Respiratory Sound Database
Implements cycle extraction and preprocessing as per the paper
"""

import os
import math
import random
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import List, Tuple, Dict

import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
from torchaudio import transforms as T
import librosa

from augmentation import VTLPPatchAugmentationSimple


class ICBHIDataset(Dataset):
    """
    ICBHI 2017 Dataset with cycle extraction
    """
    def __init__(self, config, split='train', transform=None, verbose=True):
        """
        Args:
            config: Configuration object
            split: 'train' or 'test'
            transform: Optional transforms for spectrograms
            verbose: Print dataset information
        """
        self.config = config
        self.split = split
        self.transform = transform
        self.verbose = verbose
        
        # Configuration
        self.data_folder = config.data.data_folder
        self.sample_rate = config.data.sample_rate
        self.desired_length = config.data.desired_length
        self.n_cls = config.data.n_cls
        self.cls_list = config.data.cls_list
        self.pad_type = config.data.pad_type
        self.n_mels = config.data.n_mels
        
        # VTLP-Patch Augmentation (only for training)
        self.use_vtlp = (split == 'train' and config.data.raw_augment > 0)
        if self.use_vtlp:
            # Use simplified version for faster training
            alpha_min, alpha_max = config.data.vtlp_alpha
            # Convert alpha range to pitch shift range (alpha ~ 2^(semitones/12))
            # alpha=0.9 ≈ -2 semitones, alpha=1.1 ≈ +2 semitones
            semitones_min = 12 * np.log2(alpha_min)
            semitones_max = 12 * np.log2(alpha_max)
            
            self.vtlp_augmentor = VTLPPatchAugmentationSimple(
                sample_rate=self.sample_rate,
                pitch_shift_range=(semitones_min, semitones_max),
                gain_range=(0.9, 1.1),
                noise_std=0.005
            )
            self.num_augment = config.data.raw_augment
            
            if self.verbose:
                print(f'VTLP-Patch augmentation enabled: {self.num_augment} augmented samples per cycle')
        
        # Load dataset
        self._load_dataset()
        
        if self.verbose:
            self._print_info()
    
    def _load_dataset(self):
        """Load and process dataset"""
        # Get all audio files
        all_files = set([
            f.strip().split('.')[0] 
            for f in os.listdir(self.data_folder) 
            if '.wav' in f or '.txt' in f
        ])
        all_files = sorted(list(all_files))
        
        # Split into train/test
        train_files, test_files = self._split_dataset(all_files)
        
        # Select files for current split
        if self.split == 'train':
            self.filenames = train_files
        else:
            self.filenames = test_files
        
        if self.verbose:
            print(f'\n{"="*60}')
            print(f'Loading {self.split} dataset...')
            print(f'Total files: {len(self.filenames)}')
        
        # Load annotations
        self.annotations = self._load_annotations()
        
        # Extract individual breathing cycles
        self.cycles = []
        self.labels = []
        
        for filename in tqdm(self.filenames, desc=f'Extracting {self.split} cycles'):
            file_cycles = self._extract_cycles(filename)
            self.cycles.extend(file_cycles)
            self.labels.extend([cycle[1] for cycle in file_cycles])
        
        # Calculate class statistics
        self.class_nums = np.zeros(self.n_cls)
        for label in self.labels:
            self.class_nums[label] += 1
        self.class_ratio = self.class_nums / sum(self.class_nums) * 100
        
        # Pre-generate spectrograms
        if self.verbose:
            print(f'Generating spectrograms...')
        
        self.spectrograms = []
        for audio, label in tqdm(self.cycles, desc='Generating spectrograms'):
            spec = self._generate_spectrogram(audio)
            self.spectrograms.append((spec, label, audio))
    
    def _split_dataset(self, all_files):
        """Split dataset into train/test"""
        if self.config.data.test_fold == 'official':
            # Official 60-40 split
            indices = list(range(len(all_files)))
            random.Random(self.config.seed).shuffle(indices)
            
            train_size = int(len(indices) * self.config.data.train_split)
            train_idx = indices[:train_size]
            test_idx = indices[train_size:]
            
            train_files = [all_files[i] for i in train_idx]
            test_files = [all_files[i] for i in test_idx]
        else:
            raise NotImplementedError("Only 'official' split is currently supported")
        
        return train_files, test_files
    
    def _load_annotations(self):
        """Load annotation files"""
        annotations = {}
        
        for filename in self.filenames:
            ann_file = os.path.join(self.data_folder, filename + '.txt')
            
            if os.path.exists(ann_file):
                # Read annotation file
                ann = pd.read_csv(
                    ann_file, 
                    names=['Start', 'End', 'Crackles', 'Wheezes'],
                    delimiter='\t'
                )
                annotations[filename] = ann
            else:
                print(f'Warning: Annotation file not found for {filename}')
        
        return annotations
    
    def _extract_cycles(self, filename):
        """Extract individual breathing cycles from audio file"""
        # Load audio
        audio_path = os.path.join(self.data_folder, filename + '.wav')
        
        if not os.path.exists(audio_path):
            return []
        
        # Load audio with librosa (more reliable than torchaudio)
        data, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        
        # Convert to torch tensor and add channel dimension
        data = torch.FloatTensor(data).unsqueeze(0)  # [1, samples]
        
        # Apply fade in/out
        fade_samples = int(self.sample_rate / 16)
        fade = T.Fade(
            fade_in_len=fade_samples, 
            fade_out_len=fade_samples, 
            fade_shape='linear'
        )
        data = fade(data)
        
        # Get annotations
        if filename not in self.annotations:
            return []
        
        ann = self.annotations[filename]
        cycles = []
        
        # Extract each cycle
        for idx, row in ann.iterrows():
            start = row['Start']  # seconds
            end = row['End']      # seconds
            
            # Slice audio
            start_idx = int(start * self.sample_rate)
            end_idx = int(end * self.sample_rate)
            audio_chunk = data[:, start_idx:end_idx]
            
            # Get label
            if self.config.data.class_split == 'lungsound':
                crackles = row['Crackles']
                wheezes = row['Wheezes']
                label = self._get_lungsound_label(crackles, wheezes)
            else:
                raise NotImplementedError("Only 'lungsound' split is currently supported")
            
            # Pad/cut to desired length
            audio_chunk = self._pad_audio(audio_chunk)
            
            # Add original cycle
            cycles.append((audio_chunk, label))
            
            # Apply VTLP-Patch augmentation (only for training)
            if self.use_vtlp:
                for _ in range(self.num_augment):
                    augmented_audio = self.vtlp_augmentor(audio_chunk)
                    cycles.append((augmented_audio, label))
        
        return cycles
    
    def _get_lungsound_label(self, crackle, wheeze):
        """Convert crackle/wheeze annotations to class label"""
        if self.n_cls == 4:
            if crackle == 0 and wheeze == 0:
                return 0  # Normal
            elif crackle == 1 and wheeze == 0:
                return 1  # Crackle
            elif crackle == 0 and wheeze == 1:
                return 2  # Wheeze
            elif crackle == 1 and wheeze == 1:
                return 3  # Both
        elif self.n_cls == 2:
            if crackle == 0 and wheeze == 0:
                return 0  # Normal
            else:
                return 1  # Abnormal
        else:
            raise ValueError(f"Unsupported n_cls: {self.n_cls}")
    
    def _pad_audio(self, audio):
        """Pad or cut audio to desired length"""
        target_length = self.desired_length * self.sample_rate
        
        if audio.shape[-1] > target_length:
            # Cut
            audio = audio[..., :target_length]
        else:
            # Pad
            if self.pad_type == 'zero':
                # Zero padding (centered)
                tmp = torch.zeros(1, target_length, dtype=torch.float32)
                diff = target_length - audio.shape[-1]
                tmp[..., diff//2:audio.shape[-1]+diff//2] = audio
                audio = tmp
            
            elif self.pad_type == 'repeat':
                # Repeat padding
                ratio = math.ceil(target_length / audio.shape[-1])
                audio = audio.repeat(1, ratio)
                audio = audio[..., :target_length]
                
                # Fade out at the end
                fade_samples = int(self.sample_rate / 16)
                fade_out = T.Fade(
                    fade_in_len=0, 
                    fade_out_len=fade_samples, 
                    fade_shape='linear'
                )
                audio = fade_out(audio)
        
        return audio
    
    def _generate_spectrogram(self, audio):
        """Generate mel-spectrogram using Kaldi-compatible fbank"""
        # Use torchaudio's Kaldi fbank (same as paper)
        fbank = torchaudio.compliance.kaldi.fbank(
            audio,
            htk_compat=True,
            sample_frequency=self.sample_rate,
            use_energy=False,
            window_type='hanning',
            num_mel_bins=self.n_mels,
            dither=0.0,
            frame_shift=10
        )
        
        # Normalize (values from paper)
        mean = -4.2677393
        std = 4.5689974
        fbank = (fbank - mean) / (std * 2)
        
        # Add channel dimension: [T, F] -> [1, T, F]
        fbank = fbank.unsqueeze(0)
        
        return fbank
    
    def _print_info(self):
        """Print dataset information"""
        print(f'{"="*60}')
        print(f'[{self.split.upper()} Dataset Information]')
        print(f'Total cycles: {len(self.cycles)}')
        print(f'\nClass Distribution:')
        for i, (name, count, ratio) in enumerate(zip(
            self.cls_list, self.class_nums, self.class_ratio
        )):
            print(f'  Class {i} ({name:>10}): {int(count):>4} ({ratio:>5.1f}%)')
        print(f'{"="*60}\n')
    
    def __len__(self):
        return len(self.spectrograms)
    
    def __getitem__(self, idx):
        """
        Returns:
            spectrogram: [1, T, F] mel-spectrogram
            label: int class label
            audio: [1, T] raw audio waveform
        """
        spectrogram, label, audio = self.spectrograms[idx]
        
        # Apply transforms if specified
        if self.transform is not None:
            spectrogram = self.transform(spectrogram)
        
        # Transpose spectrogram to [1, F, T] for model input
        spectrogram = spectrogram.transpose(1, 2)
        
        return spectrogram, label, audio
    
    def get_class_weights(self):
        """Get class weights for weighted loss"""
        weights = 1.0 / (self.class_nums + 1e-6)
        weights = weights / weights.sum() * self.n_cls
        return torch.FloatTensor(weights)


def create_dataloaders(config):
    """Create train and test dataloaders"""
    
    print('\n' + '='*80)
    print('Creating Data Loaders')
    print('='*80)
    
    # Create transforms
    train_transform = None  # SpecAugment will be applied in training loop
    test_transform = None
    
    # Create datasets
    train_dataset = ICBHIDataset(
        config=config,
        split='train',
        transform=train_transform,
        verbose=True
    )
    
    test_dataset = ICBHIDataset(
        config=config,
        split='test',
        transform=test_transform,
        verbose=True
    )
    
    # Get class weights
    class_weights = train_dataset.get_class_weights()
    print(f'\nClass weights for weighted loss:')
    for i, (name, weight) in enumerate(zip(config.data.cls_list, class_weights)):
        print(f'  {name:>10}: {weight:.4f}')
    
    # Create samplers
    train_sampler = None
    if config.training.weighted_sampler:
        # Weighted random sampler (sample inversely proportional to class frequency)
        sample_weights = []
        for label in train_dataset.labels:
            sample_weights.append(1.0 / train_dataset.class_nums[label])
        sample_weights = torch.DoubleTensor(sample_weights)
        train_sampler = torch.utils.data.WeightedRandomSampler(
            sample_weights, 
            len(train_dataset)
        )
        print('\nUsing weighted random sampler for training')
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=config.training.num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=True
    )
    
    print(f'\nDataLoaders created:')
    print(f'  Train batches: {len(train_loader)}')
    print(f'  Test batches: {len(test_loader)}')
    print('='*80 + '\n')
    
    return train_loader, test_loader, class_weights


if __name__ == '__main__':
    # Test data loading
    from config import get_default_config
    
    config = get_default_config()
    
    # Update data path if needed
    config.data.data_folder = './data/ICBHI2017/audio/'
    
    try:
        train_loader, test_loader, class_weights = create_dataloaders(config)
        
        # Test batch
        print('\nTesting batch loading...')
        for spec, label, audio in train_loader:
            print(f'Spectrogram shape: {spec.shape}')
            print(f'Audio shape: {audio.shape}')
            print(f'Labels shape: {label.shape}')
            print(f'Label values: {label}')
            break
        
        print('\nData loader test successful!')
        
    except FileNotFoundError as e:
        print(f'\nError: {e}')
        print('Please make sure ICBHI dataset is downloaded and path is correct.')
    except Exception as e:
        print(f'\nError: {e}')
        import traceback
        traceback.print_exc()
