# LLM Fine-Tuning Lab for SynthoraAI

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗-Transformers-orange.svg)](https://huggingface.co/transformers/)
[![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF.svg)](https://github.com/features/actions)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-Ready-326CE5.svg)](https://kubernetes.io/)
[![Production Ready](https://img.shields.io/badge/Production-Ready-success.svg)](./docs/PRODUCTION_DEPLOYMENT.md)

A **production-ready**, enterprise-grade LLM fine-tuning laboratory designed to support the [SynthoraAI AI-Gov-Content-Curator](https://github.com/hoangsonww/AI-Gov-Content-Curator) project. This lab provides comprehensive tools, scripts, and pipelines for fine-tuning, deploying, and monitoring large language models at scale.

## ⭐ Production-Ready Features

- ✅ **Comprehensive Testing** - Unit, integration, and E2E tests with 70%+ coverage
- ✅ **Advanced Monitoring** - Prometheus metrics, Grafana dashboards, and structured logging
- ✅ **Security First** - Vulnerability scanning, secret management, and secure API authentication
- ✅ **CI/CD Pipeline** - Automated testing, building, and deployment with GitHub Actions
- ✅ **Kubernetes Ready** - Production deployment configs with auto-scaling and health checks
- ✅ **MLflow Integration** - Experiment tracking and model registry
- ✅ **Performance Optimized** - Model quantization, caching, and batch processing
- ✅ **Disaster Recovery** - Automated backups and recovery procedures
- ✅ **A/B Testing** - Built-in framework for model comparison and gradual rollouts
- ✅ **Distributed Training** - Multi-GPU and multi-node support with DeepSpeed

## 🎯 Purpose

This repository houses a **production-grade** fine-tuning infrastructure to:

- **Fine-tune LLMs** for article summarization optimized for government content
- **Train models** for content classification, sentiment analysis, and bias detection
- **Evaluate performance** on government-specific datasets with comprehensive metrics
- **Deploy models** to production with Kubernetes, monitoring, and auto-scaling
- **Track experiments** with MLflow and version control
- **Monitor performance** with Prometheus, Grafana, and custom metrics
- **Ensure security** with authentication, rate limiting, and vulnerability scanning
- **Optimize performance** with quantization, caching, and distributed training
- **Provide documentation** and production deployment guides

## 🏗️ Production Architecture

```
LLM-Finetuning-Lab/
├── src/
│   ├── api/              # Production FastAPI server
│   ├── core/             # Core utilities (config, error handling)
│   ├── training/         # Training scripts and distributed training
│   ├── evaluation/       # Evaluation and benchmarking
│   ├── data/             # Data processing and validation
│   ├── models/           # Model architectures and wrappers
│   ├── optimization/     # Model optimization (quantization, ONNX)
│   ├── mlops/            # MLflow, backup, A/B testing
│   └── utils/            # Monitoring, logging, utilities
├── k8s/                  # Kubernetes manifests
│   ├── deployment.yaml   # Application deployment
│   └── monitoring-stack.yaml  # Prometheus & Grafana
├── .github/
│   └── workflows/        # CI/CD pipelines
│       ├── ci.yml        # Main CI/CD pipeline
│       └── security.yml  # Security scanning
├── configs/              # Training configurations
├── tests/                # Comprehensive test suite
├── docs/                 # Production documentation
│   └── PRODUCTION_DEPLOYMENT.md
└── requirements.txt      # Production dependencies
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- CUDA 11.8+ (for GPU training)
- 16GB+ RAM (32GB+ recommended)
- 50GB+ disk space

### Installation

```bash
# Clone the repository
git clone https://github.com/SynthoraAI-AI-News-Content-Curator/LLM-Finetuning-Lab.git
cd LLM-Finetuning-Lab

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

### Basic Usage

```python
from src.training import FineTuner
from src.data import DataLoader

# Load your dataset
dataset = DataLoader.from_json("datasets/processed/gov_articles.json")

# Initialize fine-tuner
tuner = FineTuner(
    model_name="google/flan-t5-base",
    task="summarization",
    config="configs/summarization.yaml"
)

# Train the model
tuner.train(dataset, epochs=3)

# Evaluate
results = tuner.evaluate()
print(f"ROUGE-L: {results['rouge_l']}")

# Save the model
tuner.save("checkpoints/flan-t5-gov-summarizer")
```

## 📊 Supported Tasks

### 1. Article Summarization
- Fine-tune models for concise, accurate article summaries
- Optimized for government and news content
- Supports extractive and abstractive approaches

### 2. Content Classification
- Categorize articles into 15+ topic categories
- Multi-label classification support
- Hierarchical topic modeling

### 3. Sentiment Analysis
- Analyze article tone and objectivity
- Detect urgency and controversy levels
- Political bias detection

### 4. Bias Detection
- Identify potential bias in article content
- Analyze writing style and word choice
- Generate bias reports

### 5. Q&A Generation
- Train models for article-based question answering
- RAG (Retrieval-Augmented Generation) optimization
- Context-aware response generation

## 🔧 Configuration

All training configurations are defined in YAML files under `configs/`:

```yaml
# configs/summarization.yaml
model:
  name: "google/flan-t5-base"
  max_length: 512

training:
  batch_size: 8
  learning_rate: 5e-5
  epochs: 3
  warmup_steps: 500

data:
  max_source_length: 1024
  max_target_length: 200
  train_split: 0.8
  val_split: 0.1
  test_split: 0.1
```

## 🎓 Training Scripts

### Train a Summarization Model

```bash
python scripts/train_summarizer.py \
  --config configs/summarization.yaml \
  --data datasets/processed/gov_articles.json \
  --output checkpoints/summarizer-v1
```

### Train a Classification Model

```bash
python scripts/train_classifier.py \
  --config configs/classification.yaml \
  --data datasets/processed/labeled_articles.json \
  --output checkpoints/classifier-v1
```

### Train for Bias Detection

```bash
python scripts/train_bias_detector.py \
  --config configs/bias_detection.yaml \
  --data datasets/processed/bias_annotated.json \
  --output checkpoints/bias-detector-v1
```

## 📈 Evaluation

Evaluate your fine-tuned models:

```bash
# Evaluate summarization model
python scripts/evaluate.py \
  --model checkpoints/summarizer-v1 \
  --task summarization \
  --test-data datasets/processed/test.json

# Generate evaluation report
python scripts/generate_report.py \
  --results outputs/eval_results.json \
  --output reports/model_performance.html
```

## 🔬 Benchmarks

Current model performance on government article dataset:

| Model | Task | ROUGE-L | Accuracy | F1 Score |
|-------|------|---------|----------|----------|
| FLAN-T5-Base | Summarization | 0.42 | - | - |
| BERT-Base | Classification | - | 0.89 | 0.87 |
| RoBERTa-Large | Bias Detection | - | 0.85 | 0.83 |
| GPT-3.5-Turbo | Q&A | - | 0.91 | 0.89 |

## 📚 Datasets

### Available Datasets

1. **Gov Articles Dataset** (`datasets/processed/gov_articles.json`)
   - 50,000+ government articles
   - Includes summaries, topics, and metadata
   - Sources: state.gov, whitehouse.gov, congress.gov

2. **News Classification Dataset** (`datasets/processed/news_classified.json`)
   - 100,000+ labeled news articles
   - 15+ topic categories
   - Balanced distribution

3. **Bias Annotated Dataset** (`datasets/processed/bias_annotated.json`)
   - 10,000+ articles with bias annotations
   - Expert-reviewed labels
   - Multiple bias dimensions

### Data Format

```json
{
  "id": "article-123",
  "title": "Article Title",
  "content": "Full article content...",
  "summary": "AI-generated summary...",
  "topics": ["politics", "economy"],
  "source": "state.gov",
  "bias_score": 0.23,
  "sentiment": "neutral",
  "metadata": {
    "date": "2025-01-15",
    "author": "John Doe"
  }
}
```

## 🔗 Integration with SynthoraAI

This lab is designed to seamlessly integrate with the SynthoraAI backend:

```python
# Export model for SynthoraAI
from src.utils import export_for_synthoraai

export_for_synthoraai(
    model_path="checkpoints/summarizer-v1",
    output_path="exports/synthoraai-summarizer",
    format="onnx",  # or "torchscript"
    quantize=True
)
```

### API Integration Example

```javascript
// In SynthoraAI backend (backend/utils/aiSummarizer.js)
const { loadModel, generateSummary } = require('./finetuned-model');

const model = await loadModel('path/to/exported/model');
const summary = await generateSummary(articleContent, {
  max_length: 200,
  min_length: 50,
  temperature: 0.7
});
```

## 🛠️ Advanced Features

### LoRA Fine-Tuning

Efficient fine-tuning with Low-Rank Adaptation:

```python
from src.training import LoRAFineTuner

tuner = LoRAFineTuner(
    model_name="meta-llama/Llama-2-7b-hf",
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05
)

tuner.train(dataset)
```

### Quantization

Reduce model size for deployment:

```python
from src.utils import quantize_model

quantized_model = quantize_model(
    model_path="checkpoints/summarizer-v1",
    bits=8,  # 8-bit or 4-bit
    output_path="checkpoints/summarizer-v1-quantized"
)
```

### Distributed Training

Scale training across multiple GPUs:

```bash
torchrun --nproc_per_node=4 scripts/train_distributed.py \
  --config configs/distributed_training.yaml
```

## 📊 Monitoring and Logging

### Weights & Biases Integration

```python
import wandb

wandb.init(
    project="synthoraai-finetuning",
    config=config
)

tuner.train(dataset, use_wandb=True)
```

### TensorBoard Logging

```bash
tensorboard --logdir=runs/summarizer-experiment-1
```

## 🧪 Testing

Run unit tests:

```bash
# Run all tests
pytest tests/

# Run specific test suite
pytest tests/test_training.py

# Run with coverage
pytest --cov=src tests/
```

## 📖 Documentation

Detailed documentation is available in the `docs/` directory:

- [Training Guide](docs/training_guide.md)
- [Model Architectures](docs/model_architectures.md)
- [Data Preparation](docs/data_preparation.md)
- [Evaluation Metrics](docs/evaluation_metrics.md)
- [SynthoraAI Integration](docs/synthoraai_integration.md)
- [Best Practices](docs/best_practices.md)
- [Troubleshooting](docs/troubleshooting.md)

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for details.

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🔗 Related Projects

- [SynthoraAI AI-Gov-Content-Curator](https://github.com/hoangsonww/AI-Gov-Content-Curator) - Main application
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [PyTorch](https://github.com/pytorch/pytorch)
- [LangChain](https://github.com/langchain-ai/langchain)

## 👥 Team

Maintained by the SynthoraAI team. For questions or support, contact:

- **David Nguyen** - [LinkedIn](https://linkedin.com/in/hoangsonw) | [GitHub](https://github.com/hoangsonww) | [Email](mailto:hoangson091104@gmail.com)

## 🙏 Acknowledgments

- Google Generative AI team for Gemini API
- Hugging Face for the Transformers library
- OpenAI for GPT models
- Meta for LLaMA models
- The open-source ML community

## 📊 Roadmap

- [x] Initial setup and infrastructure
- [x] Summarization fine-tuning
- [x] Classification training
- [ ] Multi-modal learning (text + images)
- [ ] Reinforcement Learning from Human Feedback (RLHF)
- [ ] Custom tokenizer for government terminology
- [ ] Real-time fine-tuning pipeline
- [ ] Automated hyperparameter optimization
- [ ] Model distillation for edge deployment

---

**Built with ❤️ by the SynthoraAI team**

[🔝 Back to Top](#llm-fine-tuning-lab-for-synthoraai)
