# SynthoraAI Integration Guide

This guide explains how to integrate fine-tuned models from this lab into the SynthoraAI AI-Gov-Content-Curator project.

## Overview

The LLM Fine-Tuning Lab is designed to seamlessly integrate with the SynthoraAI backend for:

- Article summarization
- Content classification
- Bias detection
- Question answering

## Data Preparation

### Fetch Training Data from SynthoraAI

```python
from src.data import DatasetBuilder

# Initialize builder with SynthoraAI API
builder = DatasetBuilder(
    api_url="https://ai-content-curator-backend.vercel.app"
)

# Build summarization dataset
dataset = builder.build_summarization_dataset(limit=5000)

# Save for training
dataset.save("datasets/processed/gov_articles.json")
```

### Using the CLI

```bash
python scripts/prepare_data.py \
  --task summarization \
  --api-url https://ai-content-curator-backend.vercel.app \
  --limit 5000 \
  --output datasets/processed/gov_articles.json
```

## Training Models

### Summarization Model

```bash
python scripts/train_summarizer.py \
  --config configs/summarization.yaml \
  --data datasets/processed/gov_articles.json \
  --output checkpoints/synthoraai-summarizer
```

### Classification Model

```bash
python scripts/train_classifier.py \
  --config configs/classification.yaml \
  --data datasets/processed/labeled_articles.json \
  --output checkpoints/synthoraai-classifier
```

## Model Export

Export models for production deployment:

```bash
# Export to ONNX (recommended for SynthoraAI)
python scripts/export.py \
  --model checkpoints/synthoraai-summarizer \
  --output exports/summarizer \
  --format onnx \
  --quantize

# Export to TorchScript
python scripts/export.py \
  --model checkpoints/synthoraai-summarizer \
  --output exports/summarizer.pt \
  --format torchscript
```

## Integration with SynthoraAI Backend

### Option 1: Replace Google AI with Fine-Tuned Model

Update `backend/utils/aiSummarizer.js`:

```javascript
const ort = require('onnxruntime-node');

class FineTunedSummarizer {
  constructor(modelPath) {
    this.session = null;
    this.modelPath = modelPath;
  }

  async initialize() {
    this.session = await ort.InferenceSession.create(this.modelPath);
  }

  async summarize(content, instructions = '') {
    // Prepare input
    const inputs = this.tokenize(content);

    // Run inference
    const outputs = await this.session.run(inputs);

    // Decode output
    const summary = this.decode(outputs);

    return summary;
  }

  tokenize(text) {
    // Implement tokenization
    // Load tokenizer config from exports/summarizer/tokenizer.json
  }

  decode(outputs) {
    // Implement decoding
  }
}

module.exports = { FineTunedSummarizer };
```

### Option 2: Hybrid Approach

Use fine-tuned model as primary with Google AI as fallback:

```javascript
const { FineTunedSummarizer } = require('./fineTunedSummarizer');
const { GoogleGenerativeAI } = require('@google/generative-ai');

class HybridSummarizer {
  constructor() {
    this.fineTuned = new FineTunedSummarizer('exports/summarizer/model.onnx');
    this.googleAI = new GoogleGenerativeAI(process.env.GOOGLE_AI_API_KEY);
  }

  async summarize(content) {
    try {
      // Try fine-tuned model first
      return await this.fineTuned.summarize(content);
    } catch (error) {
      console.log('Falling back to Google AI:', error);
      // Fallback to Google AI
      const model = this.googleAI.getGenerativeModel({ model: 'gemini-pro' });
      const result = await model.generateContent(content);
      return result.response.text();
    }
  }
}
```

## API Endpoints

### Add Model Management Endpoints

Create `backend/api/models/route.js`:

```javascript
import { NextResponse } from 'next/server';
import { FineTunedSummarizer } from '@/utils/fineTunedSummarizer';

const summarizer = new FineTunedSummarizer('exports/summarizer/model.onnx');

export async function POST(request) {
  const { content } = await request.json();

  try {
    const summary = await summarizer.summarize(content);

    return NextResponse.json({
      success: true,
      summary,
      model: 'fine-tuned-flan-t5',
    });
  } catch (error) {
    return NextResponse.json(
      { success: false, error: error.message },
      { status: 500 }
    );
  }
}
```

## Environment Variables

Add to SynthoraAI backend `.env`:

```env
# Fine-Tuned Models
FINETUNED_MODEL_PATH=./models/summarizer/model.onnx
FINETUNED_TOKENIZER_PATH=./models/summarizer/tokenizer.json
USE_FINETUNED_MODEL=true

# Fallback
GOOGLE_AI_API_KEY=your_key_here
FALLBACK_TO_GOOGLE_AI=true
```

## Performance Optimization

### Caching

Implement caching for model inference:

```javascript
const redis = require('redis');
const client = redis.createClient();

async function getCachedSummary(articleId, content) {
  // Check cache
  const cached = await client.get(`summary:${articleId}`);
  if (cached) return JSON.parse(cached);

  // Generate summary
  const summary = await summarizer.summarize(content);

  // Cache result
  await client.setEx(
    `summary:${articleId}`,
    3600, // 1 hour
    JSON.stringify(summary)
  );

  return summary;
}
```

### Batch Processing

Process multiple articles efficiently:

```javascript
async function batchSummarize(articles) {
  const batchSize = 8;
  const results = [];

  for (let i = 0; i < articles.length; i += batchSize) {
    const batch = articles.slice(i, i + batchSize);
    const summaries = await Promise.all(
      batch.map(article => summarizer.summarize(article.content))
    );
    results.push(...summaries);
  }

  return results;
}
```

## Monitoring

Track model performance:

```javascript
const metrics = {
  requests: 0,
  errors: 0,
  avgLatency: 0,
};

async function monitoredSummarize(content) {
  const start = Date.now();
  metrics.requests++;

  try {
    const summary = await summarizer.summarize(content);
    const latency = Date.now() - start;

    // Update average latency
    metrics.avgLatency =
      (metrics.avgLatency * (metrics.requests - 1) + latency) /
      metrics.requests;

    return summary;
  } catch (error) {
    metrics.errors++;
    throw error;
  }
}
```

## Deployment

### Using Vercel Edge Functions

Deploy the fine-tuned model with Vercel:

1. Add model files to `public/models/`
2. Create edge function:

```javascript
// api/summarize/route.js
export const config = {
  runtime: 'edge',
};

export default async function handler(req) {
  const { content } = await req.json();

  // Load model (cached in edge runtime)
  const summary = await summarize(content);

  return new Response(JSON.stringify({ summary }), {
    headers: { 'content-type': 'application/json' },
  });
}
```

## Testing Integration

Test the integration:

```javascript
// __tests__/integration/finetuned-model.test.js
describe('Fine-Tuned Model Integration', () => {
  it('should summarize articles correctly', async () => {
    const article = {
      content: 'Test article content...',
    };

    const summary = await summarizer.summarize(article.content);

    expect(summary).toBeDefined();
    expect(summary.length).toBeGreaterThan(0);
    expect(summary.length).toBeLessThan(article.content.length);
  });

  it('should fallback to Google AI on error', async () => {
    // Mock fine-tuned model error
    jest.spyOn(fineTuned, 'summarize').mockRejectedValue(new Error('Model error'));

    const summary = await hybridSummarizer.summarize('Test content');

    expect(summary).toBeDefined();
    // Verify Google AI was called
  });
});
```

## Best Practices

1. **Always test models** before deploying to production
2. **Monitor performance** and latency
3. **Implement fallbacks** for reliability
4. **Cache results** to reduce inference costs
5. **Version your models** for easy rollback
6. **Log predictions** for quality monitoring

## Troubleshooting

### Model Loading Issues

```javascript
try {
  await model.initialize();
} catch (error) {
  console.error('Model loading failed:', error);
  // Check file paths, permissions, dependencies
}
```

### Performance Issues

- Use quantized models (8-bit or 4-bit)
- Implement request batching
- Enable caching
- Consider edge deployment

### Quality Issues

- Evaluate on test set
- Compare with baseline (Google AI)
- Monitor user feedback
- Retrain with more data if needed

## Support

For integration support:
- GitHub Issues: [Create an issue](https://github.com/SynthoraAI-AI-News-Content-Curator/LLM-Finetuning-Lab/issues)
- Email: hoangson091104@gmail.com
- Documentation: [Full docs](../README.md)
