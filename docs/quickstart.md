# Quick Start Guide

Get started with the LLM Fine-Tuning Lab in minutes!

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/SynthoraAI-AI-News-Content-Curator/LLM-Finetuning-Lab.git
cd LLM-Finetuning-Lab
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
make install
# or
pip install -r requirements.txt
pip install -e .
```

### 4. Set Up Environment Variables

```bash
cp .env.example .env
# Edit .env with your API keys
```

## Basic Usage

### Prepare Training Data

Fetch data from SynthoraAI API:

```bash
python scripts/prepare_data.py \
  --task summarization \
  --limit 1000 \
  --output datasets/processed/articles.json
```

### Train a Model

```bash
python scripts/train_summarizer.py \
  --config configs/summarization.yaml \
  --data datasets/processed/articles.json \
  --output checkpoints/my-model
```

### Evaluate the Model

```bash
python scripts/evaluate.py \
  --model checkpoints/my-model \
  --test-data datasets/processed/test.json \
  --task summarization
```

### Export for Production

```bash
python scripts/export.py \
  --model checkpoints/my-model \
  --output exports/my-model \
  --format onnx \
  --quantize
```

## Using Docker

### Build and Run

```bash
make docker-build
make docker-run
```

### Access Services

- Jupyter Lab: http://localhost:8888
- TensorBoard: http://localhost:6006

## Python API

### Quick Example

```python
from src.training import FineTuner
from src.data import DataLoader

# Load data
dataset = DataLoader.from_json("data.json")

# Initialize trainer
tuner = FineTuner(
    model_name="google/flan-t5-base",
    task="summarization"
)

# Train
tuner.train(dataset, epochs=3)

# Generate summary
summary = tuner.model.summarize("Your article text here")
print(summary)
```

## Next Steps

- Read the [Training Guide](training_guide.md)
- Check out [SynthoraAI Integration](synthoraai_integration.md)
- Explore [example notebooks](../notebooks/)
- Join our community on Discord

## Troubleshooting

### CUDA Not Available

If you see "CUDA not available" warnings:

```bash
# Check CUDA installation
nvidia-smi

# Install PyTorch with CUDA support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Out of Memory Errors

Reduce batch size in config files:

```yaml
training:
  batch_size: 4  # Reduce from 8
  gradient_accumulation_steps: 2  # Compensate
```

### Model Download Issues

Set Hugging Face cache directory:

```bash
export HF_HOME=/path/to/cache
export TRANSFORMERS_CACHE=/path/to/cache
```

## Getting Help

- [Documentation](../README.md)
- [GitHub Issues](https://github.com/SynthoraAI-AI-News-Content-Curator/LLM-Finetuning-Lab/issues)
- [Contributing Guide](../CONTRIBUTING.md)
