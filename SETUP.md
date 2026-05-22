# MedSync-Agent Setup and Deployment Guide

## Table of Contents
1. [System Requirements](#system-requirements)
2. [Installation](#installation)
3. [Verification](#verification)
4. [Configuration](#configuration)
5. [Running Examples](#running-examples)
6. [Troubleshooting](#troubleshooting)
7. [Production Deployment](#production-deployment)

## System Requirements

### Hardware
- **Minimum**: CPU-only (8GB RAM, 2+ cores)
- **Recommended**: GPU (16GB+ VRAM, NVIDIA CUDA 11.8+)
- **Optimal**: Multi-GPU (A100/V100 for large-scale)

### Software
- **Python**: 3.8 - 3.11
- **OS**: Linux, macOS, or Windows
- **CUDA**: 11.8+ (optional, for GPU acceleration)
- **cuDNN**: 8.6+ (with CUDA)

### Python Dependencies
All specified in `requirements.txt`

## Installation

### Step 1: Clone/Navigate to Repository

```bash
# If cloning
git clone <repository-url>
cd medsync-agent

# Or navigate to existing project
cd path/to/medsync-agent
```

### Step 2: Create Virtual Environment

#### Using venv (Recommended)
```bash
# Create environment
python3 -m venv venv

# Activate environment
# On Linux/macOS:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

#### Using conda (Alternative)
```bash
# Create environment
conda create -n medsync python=3.10

# Activate environment
conda activate medsync
```

### Step 3: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip setuptools wheel

# Install requirements
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}')"
python -c "import transformers; print(f'Transformers {transformers.__version__}')"
python -c "import networkx; print(f'NetworkX {nx.__version__}')"
```

## Verification

### Test Import
```bash
python -c "from config import DEFAULT_CONFIG; print(' Config import successful')"
python -c "from data_acquisition import load_clinical_dataset; print(' Data module import successful')"
python -c "from knowledge_graph import ClinicalKnowledgeGraph; print(' KG module import successful')"
python -c "from rag_model import ClinicalRAGModel; print(' RAG model import successful')"
```

### Quick Test Run
```bash
# Test with minimal dataset
python main.py --patients 50 --epochs 5 --no-demo
```

Expected output:
- Data loading: 
- KG construction: 
- Model training: (should complete in ~2-5 minutes)

## Configuration

### Basic Configuration

Edit `config.py` to modify:

```python
# Data settings
data=DataConfig(
 n_patients=500, # Number of patients to generate
 normalize_features=True, # Normalize numerical features
 scaling_method="standard", # "standard" or "minmax"
 missing_data_rate=0.15, # Proportion of missing data
)

# Training settings
training=TrainingConfig(
 n_epochs=50,
 batch_size=32,
 learning_rate=1e-4,
 device="cuda", # "cuda" or "cpu"
)

# Model settings
rag=RAGConfig(
 context_fusion="attention", # "concat", "attention", or "gating"
)
```

### GPU Configuration

#### Check CUDA Availability
```bash
python -c "import torch; print(f'GPU available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
```

#### Force CPU Usage
```python
# In config.py
training=TrainingConfig(device="cpu")

# Or via command line
python main.py --device cpu
```

#### Multi-GPU Setup
```python
# Use environment variable
export CUDA_VISIBLE_DEVICES=0,1

# Or in code
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'
```

## Running Examples

### Example 1: Quick Start (CPU)
```bash
python main.py --patients 50 --epochs 5 --device cpu --no-demo
```

Expected runtime: 3-5 minutes
Output: Basic model with evaluation metrics

### Example 2: Standard Run (GPU)
```bash
python main.py --patients 500 --epochs 40 --device cuda --demo
```

Expected runtime: 15-30 minutes (GPU), 60-120 minutes (CPU)
Output: Full pipeline with clinical demo

### Example 3: Large-Scale with Cross-Validation
```bash
python main.py --patients 1000 --epochs 50 --device cuda --cv
```

Expected runtime: 60-120 minutes
Output: Comprehensive cross-validation results

### Example 4: Custom Configuration
```bash
# Create script: custom_run.py
from main import *
from config import MedSyncConfig, DataConfig, TrainingConfig

config = MedSyncConfig(
 data=DataConfig(n_patients=300, normalize_features=True),
 training=TrainingConfig(n_epochs=100, batch_size=64, learning_rate=5e-5),
)

# Execute pipeline...
```

## Troubleshooting

### Issue: "CUDA out of memory"
**Solution**:
```bash
# Reduce batch size
python main.py --patients 500 --batch-size 16

# Use CPU
python main.py --device cpu

# Clear cache
python -c "import torch; torch.cuda.empty_cache()"
```

### Issue: "ModuleNotFoundError: No module named 'torch'"
**Solution**:
```bash
pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Issue: "Package installation fails"
**Solution**:
```bash
# Update pip, setuptools, wheel
pip install --upgrade pip setuptools wheel

# Try installing one by one
pip install torch
pip install transformers
# ... etc

# Or use pre-built environment file
conda env create -f environment.yml
```

### Issue: "Memory error with large datasets"
**Solution**:
```python
# In config.py, reduce dataset
data=DataConfig(n_patients=100) # Smaller dataset

# Reduce batch size
training=TrainingConfig(batch_size=8)

# Enable gradient accumulation (if supported)
```

### Issue: "Slow training on CPU"
**Solution**:
```bash
# Move to GPU
python main.py --device cuda

# Or reduce data/model size
python main.py --patients 100 --epochs 20
```

## Production Deployment

### Pre-Deployment Checklist

- [ ] Model trained and evaluated
- [ ] Validation metrics acceptable (AUC > 0.70)
- [ ] Cross-validation completed
- [ ] Fairness assessment across demographics
- [ ] Edge cases documented
- [ ] Privacy compliance verified (HIPAA, GDPR)
- [ ] Clinical expert review completed
- [ ] Monitoring plan established

### Model Saving

```python
import torch
from rag_model import ClinicalRAGModel

# Save model
model_path = "checkpoints/rag_model_final.pt"
torch.save({
 'model_state_dict': model.state_dict(),
 'config': config.to_dict(),
}, model_path)

# Load model
checkpoint = torch.load(model_path)
model.load_state_dict(checkpoint['model_state_dict'])
```

### API Deployment

```python
# api_server.py
from fastapi import FastAPI
from rag_model import ClinicalRAGModel
import torch

app = FastAPI()

# Load model
model = ClinicalRAGModel(...)
model.load_state_dict(torch.load("checkpoints/model.pt"))
model.eval()

@app.post("/predict")
async def predict(patient_data: dict):
 """Predict outcomes for patient."""
 # Preprocess inputs
 # Run model
 # Return predictions
 pass
```

### Docker Deployment

```dockerfile
# Dockerfile
FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0"]
```

Build and run:
```bash
docker build -t medsync-agent:v1 .
docker run -p 8000:8000 medsync-agent:v1
```

### Monitoring and Maintenance

#### Regular Retraining
```bash
# Monthly retraining with new data
python main.py --patients 1000 --epochs 50 --device cuda
```

#### Performance Monitoring
- Track AUC, F1-score monthly
- Monitor performance by patient demographic
- Log prediction errors for audit
- Assess calibration drift

#### Model Updates
- Retrain when AUC drops below 0.75
- Update evidence sources quarterly
- Validate on new clinical data
- Document all changes

### Security Considerations

1. **Data Encryption**: Encrypt patient data at rest and in transit
2. **Access Control**: Implement role-based access control
3. **Audit Logging**: Log all predictions for compliance
4. **Model Versioning**: Track all model versions and changes
5. **Validation**: Regular testing for adversarial inputs

### Compliance and Regulations

- **HIPAA**: Ensure patient data privacy compliance
- **GDPR**: Implement right-to-be-forgotten mechanisms
- **FDA**: If clinical device, follow FDA Software Validation guidelines
- **CE/ISO**: Medical device certification if applicable

## Advanced Configuration

### Distributed Training (Multi-GPU)
```python
from torch.nn import DataParallel

model = ClinicalRAGModel(...)
model = DataParallel(model, device_ids=[0, 1, 2]) # Use GPUs 0, 1, 2
```

### Mixed Precision Training
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for batch in train_loader:
 with autocast():
 output = model(batch)
 loss = criterion(output, targets)
 
 scaler.scale(loss).backward()
 scaler.step(optimizer)
 scaler.update()
```

### Custom Data Integration
```python
from data_acquisition import ClinicalDataGenerator

# Extend to load your own data
class CustomDataLoader(ClinicalDataGenerator):
 def load_from_database(self, connection_string):
 # Load from your database
 pass
```

## Support and Maintenance

### Getting Help
1. Check README.md for overview
2. Review config.py for parameters
3. Check code comments for implementation details
4. Review example usage in main.py

### Reporting Issues
- Document error messages
- Include hardware/software versions
- Provide minimal reproducible example
- Mention configuration used

### Updating Dependencies
```bash
# Check for updates
pip list --outdated

# Update specific package
pip install --upgrade torch

# Update all
pip install --upgrade -r requirements.txt
```

