"""
Setup and Installation Test Script
Tests all dependencies and downloads required pretrained models
"""

import sys
import os


def test_imports():
    """Test all required imports"""
    print("\n" + "="*80)
    print("Testing Package Imports")
    print("="*80)
    
    packages = [
        ('torch', 'PyTorch'),
        ('torchvision', 'TorchVision'),
        ('torchaudio', 'TorchAudio'),
        ('timm', 'PyTorch Image Models'),
        ('transformers', 'HuggingFace Transformers'),
        ('librosa', 'Librosa'),
        ('numpy', 'NumPy'),
        ('scipy', 'SciPy'),
        ('pandas', 'Pandas'),
        ('sklearn', 'Scikit-learn'),
        ('matplotlib', 'Matplotlib'),
        ('tqdm', 'TQDM'),
    ]
    
    failed = []
    
    for module_name, package_name in packages:
        try:
            __import__(module_name)
            print(f"✓ {package_name:<30} OK")
        except ImportError as e:
            print(f"✗ {package_name:<30} FAILED: {e}")
            failed.append(package_name)
    
    if failed:
        print(f"\n❌ {len(failed)} package(s) failed to import:")
        for pkg in failed:
            print(f"   - {pkg}")
        print("\nPlease install missing packages:")
        print("   pip install -r requirements.txt")
        return False
    else:
        print(f"\n✅ All packages imported successfully!")
        return True


def test_versions():
    """Test specific version requirements"""
    print("\n" + "="*80)
    print("Checking Package Versions")
    print("="*80)
    
    import torch
    import timm
    import transformers
    
    print(f"PyTorch version:      {torch.__version__}")
    print(f"TIMM version:         {timm.__version__}")
    print(f"Transformers version: {transformers.__version__}")
    
    # Check TIMM version (must be 0.4.5)
    if timm.__version__ != '0.4.5':
        print(f"\n⚠️  WARNING: TIMM version should be 0.4.5, found {timm.__version__}")
        print("   The AST model may not work correctly with other versions.")
        print("   Please install the correct version:")
        print("   pip install timm==0.4.5")
        return False
    else:
        print("\n✅ All versions are compatible!")
        return True


def test_cuda():
    """Test CUDA availability"""
    print("\n" + "="*80)
    print("Testing CUDA")
    print("="*80)
    
    import torch
    
    if torch.cuda.is_available():
        print(f"✅ CUDA is available!")
        print(f"   CUDA version: {torch.version.cuda}")
        print(f"   Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
        return True
    else:
        print("⚠️  CUDA is not available. Training will use CPU (very slow).")
        print("   For GPU training, please install CUDA and PyTorch with CUDA support.")
        return False


def download_pretrained_models():
    """Download pretrained models"""
    print("\n" + "="*80)
    print("Downloading Pretrained Models")
    print("="*80)
    
    pretrained_dir = './pretrained_models'
    os.makedirs(pretrained_dir, exist_ok=True)
    
    # Wav2Vec2
    print("\n1. Downloading Wav2Vec2 model...")
    try:
        from transformers import Wav2Vec2Model
        print("   Downloading from HuggingFace...")
        model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")
        
        # Save locally
        local_path = os.path.join(pretrained_dir, 'wav2vec2-base-960h')
        model.save_pretrained(local_path)
        print(f"   ✅ Wav2Vec2 downloaded and saved to {local_path}")
    except Exception as e:
        print(f"   ⚠️  Failed to download Wav2Vec2: {e}")
        print("   The model will be downloaded automatically during first run.")
    
    # AudioSet pretrained AST
    print("\n2. AudioSet pretrained AST model:")
    audioset_path = os.path.join(pretrained_dir, 'audioset_16_16_0.4422.pth')
    
    if os.path.exists(audioset_path):
        print(f"   ✅ AudioSet model already exists at {audioset_path}")
    else:
        print(f"   ⚠️  AudioSet pretrained weights not found")
        print(f"   Please download manually from:")
        print(f"   https://www.dropbox.com/s/ca0b1v2nlxzyeb4/audioset_16_16_0.4422.pth")
        print(f"   And place it in: {audioset_path}")
        print(f"   (The model will work without it using only ImageNet pretrained weights)")
    
    print("\n✅ Pretrained models setup complete!")


def test_model_creation():
    """Test model creation"""
    print("\n" + "="*80)
    print("Testing Model Creation")
    print("="*80)
    
    try:
        from config import get_default_config
        from model import create_model
        
        print("Creating configuration...")
        config = get_default_config()
        config.model.model_size = 'tiny224'  # Use small model for testing
        config.model.audioset_pretrain = False  # Don't require AudioSet weights
        
        print("Creating model...")
        model = create_model(config)
        
        print("\n✅ Model created successfully!")
        
        # Test forward pass
        print("\nTesting forward pass...")
        import torch
        
        batch_size = 2
        spec = torch.randn(batch_size, 1, 256, 1024)
        audio = torch.randn(batch_size, 128000)
        
        with torch.no_grad():
            output = model(spec, audio)
        
        print(f"   Input spec shape: {spec.shape}")
        print(f"   Input audio shape: {audio.shape}")
        print(f"   Output shape: {output.shape}")
        print("\n✅ Forward pass successful!")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Model creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data_folder():
    """Test data folder"""
    print("\n" + "="*80)
    print("Testing Data Folder")
    print("="*80)
    
    data_folder = './data/ICBHI2017/audio/'
    
    if os.path.exists(data_folder):
        files = os.listdir(data_folder)
        wav_files = [f for f in files if f.endswith('.wav')]
        txt_files = [f for f in files if f.endswith('.txt')]
        
        print(f"✅ Data folder found: {data_folder}")
        print(f"   WAV files: {len(wav_files)}")
        print(f"   TXT files: {len(txt_files)}")
        
        if len(wav_files) > 0 and len(txt_files) > 0:
            print("\n✅ Dataset appears to be properly downloaded!")
            return True
        else:
            print("\n⚠️  Dataset folder exists but seems incomplete.")
            print("   Expected WAV and TXT files.")
            return False
    else:
        print(f"⚠️  Data folder not found: {data_folder}")
        print("\nPlease download the ICBHI 2017 dataset:")
        print("1. Visit: https://bhichallenge.med.auth.gr/")
        print("2. Download the ICBHI 2017 Respiratory Sound Database")
        print(f"3. Extract audio files to: {data_folder}")
        return False


def main():
    """Run all tests"""
    print("\n" + "="*80)
    print("RespirAI Paper Model - Installation Test")
    print("="*80)
    print("This script will test your installation and download pretrained models.")
    
    results = []
    
    # Test imports
    results.append(("Package Imports", test_imports()))
    
    # Test versions
    results.append(("Package Versions", test_versions()))
    
    # Test CUDA
    results.append(("CUDA Support", test_cuda()))
    
    # Download pretrained models
    try:
        download_pretrained_models()
        results.append(("Pretrained Models", True))
    except Exception as e:
        print(f"\n❌ Failed to download pretrained models: {e}")
        results.append(("Pretrained Models", False))
    
    # Test model creation
    results.append(("Model Creation", test_model_creation()))
    
    # Test data folder
    results.append(("Data Folder", test_data_folder()))
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    for name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{name:<25} {status}")
    
    all_passed = all(success for _, success in results[:4])  # First 4 are critical
    
    print("\n" + "="*80)
    if all_passed:
        print("✅ Installation test PASSED!")
        print("You can now start training with: python train.py")
    else:
        print("❌ Installation test FAILED!")
        print("Please fix the errors above before training.")
    print("="*80 + "\n")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
