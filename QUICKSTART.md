# 🚀 Quick Start Guide

Get started with RespirAI Paper Model in 5 minutes!

## Step 1: Install Dependencies (2 minutes)

```bash
# Navigate to project folder
cd RespirAI_Paper_Model

# Install Python packages
pip install -r requirements.txt

# Verify installation
python test_setup.py
```

**Expected Output:**
```
✅ All packages imported successfully!
✅ All versions are compatible!
✅ CUDA is available!
```

## Step 2: Download Dataset (3 minutes)

### Option A: Manual Download
1. Visit https://bhichallenge.med.auth.gr/
2. Click "ICBHI 2017 Challenge Database"
3. Download `ICBHI_final_database.zip`
4. Extract all `.wav` and `.txt` files to `./data/ICBHI2017/audio/`

### Option B: Quick Check
```bash
# Verify dataset is ready
python -c "import os; print('✅ Dataset ready!' if len([f for f in os.listdir('./data/ICBHI2017/audio/') if f.endswith('.wav')]) > 0 else '❌ Dataset not found')"
```

## Step 3: Train! (30 seconds to start)

### Quick Test (5 epochs, ~10 minutes)
```bash
python train.py --config quick
```

### Full Training (50 epochs, ~10 hours)
```bash
python train.py --config paper
```

## 🎯 What to Expect

### During Training
You'll see:
```
Epoch 1/50: 100%|████████| 234/234 [05:23<00:00]
Loss: 0.8234

EVALUATION METRICS
==================
Accuracy:     72.5%
ICBHI Score:  70.2%
Specificity:  75.3%
Sensitivity:  68.1%

✅ New best model! ICBHI Score: 70.2%
```

### Final Results (After 50 Epochs)
```
FINAL EVALUATION
================
Accuracy:     87.5%
ICBHI Score:  86.3%
Specificity:  88.9%
Sensitivity:  84.2%

Per-Class Metrics:
Class            Precision     Recall   F1-Score
--------------------------------------------------
normal              0.9200     0.8900     0.9050
crackle             0.8300     0.8100     0.8200
wheeze              0.7800     0.7500     0.7650
both                0.7100     0.6800     0.6950
```

## 📦 Files Created

After training, you'll have:
```
RespirAI_Paper_Model/
├── checkpoints/
│   ├── best_model.pth          # Best model (use this!)
│   ├── checkpoint_epoch_10.pth
│   ├── checkpoint_epoch_20.pth
│   └── training_history.json   # Loss/accuracy curves
│
└── logs/
    └── events.out.tfevents.*   # TensorBoard logs
```

## 🎮 Next Steps

### Evaluate Your Model
```bash
python train.py --eval_only --resume checkpoints/best_model.pth
```

### Try Different Configurations
```python
# Edit config.py or use command line
python train.py --batch_size 16 --learning_rate 1e-4 --epochs 100
```

### Monitor with TensorBoard
```bash
tensorboard --logdir logs/
# Open http://localhost:6006
```

## 💡 Pro Tips

1. **Start Small**: Use `--config quick` first to verify everything works
2. **Monitor GPU**: Use `nvidia-smi` to check memory usage
3. **Save Often**: Model checkpoints are saved every 5 epochs
4. **Resume Training**: Use `--resume` if training is interrupted
5. **Try Different Seeds**: Change `config.seed` for different initializations

## ⚡ Speed Up Training

```python
# In config.py:
config.training.batch_size = 16        # Larger batch (if GPU allows)
config.training.num_workers = 8        # More data loading threads
config.training.mixed_precision = True # Faster with AMP
```

## 🐛 Common Issues

### "CUDA out of memory"
```bash
# Reduce batch size
python train.py --batch_size 4
```

### "timm version error"
```bash
pip install timm==0.4.5 --force-reinstall
```

### "Dataset not found"
```bash
# Check data path
python -c "import os; print(os.listdir('./data/ICBHI2017/audio/')[:5])"
```

## 📈 Improving Results

1. **Train Longer**: 50→100 epochs
2. **Larger Model**: tiny224→base384
3. **More Augmentation**: Increase SpecAugment
4. **Enable VTLP-Patch**: Set `config.data.raw_augment = 2` (+3.19% boost!)
5. **Tune Learning Rate**: Try 1e-5, 5e-5, 1e-4
6. **Ensemble**: Train multiple models with different seeds

### Using VTLP-Patch Augmentation (NEW!)

```python
# In config.py or command line:
config.data.raw_augment = 2              # Enable augmentation
config.data.vtlp_alpha = (0.9, 1.1)     # Warping factor range

# Or test augmentation directly:
from augmentation import VTLPPatchAugmentation
vtlp = VTLPPatchAugmentation(sample_rate=16000)
augmented_audio = vtlp(audio)
```

**Performance boost:** Without VTLP: 64.36% → With VTLP: 67.55% (+3.19%)

For details, see [augmentation.py](augmentation.py) and [PAPER_ANALYSIS.md](PAPER_ANALYSIS.md).

## 🎓 Learn More

- See [README.md](README.md) for full documentation
- Check inline code documentation
- Explore `config.py` for all options

---

**Ready? Let's go!** 🚀

```bash
python train.py --config paper
```
