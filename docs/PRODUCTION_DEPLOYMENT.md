## Production Deployment Guide

This guide covers deploying the LLM Fine-Tuning Lab to production environments.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Deployment Options](#deployment-options)
3. [Kubernetes Deployment](#kubernetes-deployment)
4. [Monitoring & Observability](#monitoring--observability)
5. [Security](#security)
6. [Backup & Recovery](#backup--recovery)
7. [Performance Optimization](#performance-optimization)
8. [Troubleshooting](#troubleshooting)

## Prerequisites

### Infrastructure Requirements

- **Compute**:
  - Minimum: 4 CPU cores, 16GB RAM
  - Recommended: 8+ CPU cores, 32GB+ RAM
  - GPU: NVIDIA GPU with 16GB+ VRAM (optional but recommended)

- **Storage**:
  - Models: 50GB+ SSD storage
  - Logs: 20GB+
  - Backups: 100GB+ (depending on retention policy)

- **Network**:
  - Ingress controller (NGINX, Traefik, etc.)
  - TLS/SSL certificates
  - Load balancer

### Software Requirements

```bash
# Kubernetes cluster (v1.24+)
kubectl version

# Helm (v3.0+)
helm version

# Docker (v20.0+)
docker version
```

## Deployment Options

### Option 1: Kubernetes with Helm

Best for production environments requiring scalability and high availability.

```bash
# Add Helm repository
helm repo add llm-lab https://synthoraai.github.io/llm-finetuning-lab

# Install chart
helm install llm-lab llm-lab/llm-finetuning-lab \
  --namespace llm-finetuning-lab \
  --create-namespace \
  --set api.replicas=3 \
  --set api.image.tag=v1.0.0 \
  --set monitoring.enabled=true
```

### Option 2: Docker Compose

Suitable for development and small-scale deployments.

```bash
# Clone repository
git clone https://github.com/SynthoraAI/LLM-Finetuning-Lab.git
cd LLM-Finetuning-Lab

# Configure environment
cp .env.example .env
# Edit .env with your configuration

# Start services
docker-compose up -d

# Check status
docker-compose ps
```

### Option 3: Direct Deployment

For custom environments or testing.

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export API_KEY="your-api-key"
export JWT_SECRET="your-jwt-secret"
export MODEL_NAME="google/flan-t5-base"

# Run API server
python -m src.api.app
```

## Kubernetes Deployment

### 1. Create Namespace

```bash
kubectl create namespace llm-finetuning-lab
```

### 2. Deploy Secrets

```bash
# Create secrets
kubectl create secret generic llm-secrets \
  --from-literal=api-key=your-api-key \
  --from-literal=jwt-secret=your-jwt-secret \
  --from-literal=wandb-api-key=your-wandb-key \
  --namespace llm-finetuning-lab
```

### 3. Deploy Application

```bash
# Apply Kubernetes manifests
kubectl apply -f k8s/deployment.yaml

# Verify deployment
kubectl get pods -n llm-finetuning-lab
kubectl get services -n llm-finetuning-lab
```

### 4. Configure Ingress

```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: llm-api-ingress
  namespace: llm-finetuning-lab
  annotations:
    cert-manager.io/cluster-issuer: letsencrypt-prod
    nginx.ingress.kubernetes.io/rate-limit: "100"
spec:
  tls:
  - hosts:
    - api.yourdomain.com
    secretName: llm-api-tls
  rules:
  - host: api.yourdomain.com
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: llm-api-service
            port:
              number: 80
```

## Monitoring & Observability

### Deploy Monitoring Stack

```bash
# Deploy Prometheus and Grafana
kubectl apply -f k8s/monitoring-stack.yaml

# Access Grafana
kubectl port-forward -n llm-finetuning-lab svc/grafana 3000:80

# Default credentials: admin/admin (change immediately)
```

### Configure Alerts

```yaml
# AlertManager configuration
receivers:
  - name: 'team-email'
    email_configs:
      - to: 'alerts@yourcompany.com'
        from: 'alertmanager@yourcompany.com'

  - name: 'slack'
    slack_configs:
      - api_url: 'YOUR_SLACK_WEBHOOK_URL'
        channel: '#alerts'
```

### Metrics to Monitor

1. **Application Metrics**:
   - Request rate
   - Error rate
   - Latency (p50, p95, p99)
   - Model inference time

2. **System Metrics**:
   - CPU usage
   - Memory usage
   - GPU utilization
   - Disk I/O

3. **Business Metrics**:
   - Daily active users
   - Predictions per day
   - Model accuracy

## Security

### 1. API Authentication

```python
# Enable API key authentication
export ENABLE_AUTH=true
export API_KEY="your-secure-api-key"
```

### 2. TLS/SSL

```bash
# Install cert-manager for automatic certificate management
kubectl apply -f https://github.com/cert-manager/cert-manager/releases/download/v1.13.0/cert-manager.yaml

# Create ClusterIssuer
kubectl apply -f k8s/cert-issuer.yaml
```

### 3. Network Policies

```yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: llm-api-network-policy
  namespace: llm-finetuning-lab
spec:
  podSelector:
    matchLabels:
      app: llm-api-server
  policyTypes:
  - Ingress
  - Egress
  ingress:
  - from:
    - namespaceSelector:
        matchLabels:
          name: ingress-nginx
    ports:
    - protocol: TCP
      port: 8000
```

### 4. Secrets Management

Use external secrets management:

```bash
# AWS Secrets Manager
aws secretsmanager create-secret \
  --name llm-api-key \
  --secret-string "your-api-key"

# Kubernetes External Secrets
kubectl apply -f k8s/external-secrets.yaml
```

## Backup & Recovery

### Automated Backups

```python
from src.mlops.backup_recovery import BackupManager, DisasterRecovery

# Create backup manager
backup_manager = BackupManager(
    backup_dir="backups",
    s3_bucket="your-s3-bucket",
    max_backups=10
)

# Create backup
backup_manager.create_backup(
    source_dir="models/production",
    compress=True
)

# Create recovery point
dr = DisasterRecovery(backup_manager)
dr.create_recovery_point(
    model_dir="models",
    checkpoint_dir="checkpoints",
    data_dir="data"
)
```

### Backup Schedule

```yaml
apiVersion: batch/v1
kind: CronJob
metadata:
  name: model-backup
  namespace: llm-finetuning-lab
spec:
  schedule: "0 2 * * *"  # Daily at 2 AM
  jobTemplate:
    spec:
      template:
        spec:
          containers:
          - name: backup
            image: synthoraai/llm-finetuning-lab:latest
            command:
            - python
            - -m
            - scripts.backup_models
          restartPolicy: OnFailure
```

## Performance Optimization

### 1. Model Optimization

```python
from src.optimization.model_optimizer import optimize_for_production

# Optimize model
optimize_for_production(
    model_path="models/my-model",
    output_dir="models/optimized",
    quantize=True,
    quantization_bits=8,
    convert_onnx=True,
    prune=True
)
```

### 2. Caching

```python
# Enable response caching
from src.optimization.model_optimizer import InferenceOptimizer

optimizer = InferenceOptimizer(model, tokenizer)
optimizer.enable_cache(max_size=1000)
```

### 3. Horizontal Pod Autoscaling

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: llm-api-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: llm-api-server
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
```

## Troubleshooting

### Common Issues

#### 1. Pod CrashLoopBackOff

```bash
# Check logs
kubectl logs -n llm-finetuning-lab <pod-name>

# Check events
kubectl describe pod -n llm-finetuning-lab <pod-name>

# Common causes:
# - Out of memory
# - Missing environment variables
# - Model loading failure
```

#### 2. High Latency

```bash
# Check resource usage
kubectl top pods -n llm-finetuning-lab

# Scale up if needed
kubectl scale deployment llm-api-server --replicas=5 -n llm-finetuning-lab

# Check if model is quantized
# Use model optimization tools
```

#### 3. Connection Timeouts

```bash
# Check service endpoints
kubectl get endpoints -n llm-finetuning-lab

# Verify ingress
kubectl get ingress -n llm-finetuning-lab

# Check network policies
kubectl get networkpolicies -n llm-finetuning-lab
```

### Health Checks

```bash
# API health
curl https://api.yourdomain.com/health

# Readiness
curl https://api.yourdomain.com/ready

# Metrics
curl https://api.yourdomain.com/metrics
```

## Best Practices

1. **Always use TLS/SSL** in production
2. **Enable authentication** and use strong API keys
3. **Monitor continuously** with Prometheus/Grafana
4. **Set up alerts** for critical errors
5. **Implement rate limiting** to prevent abuse
6. **Use horizontal scaling** for high availability
7. **Regular backups** of models and data
8. **Keep dependencies updated** for security
9. **Use resource limits** in Kubernetes
10. **Test disaster recovery** procedures regularly

## Production Checklist

- [ ] TLS/SSL certificates configured
- [ ] API authentication enabled
- [ ] Rate limiting configured
- [ ] Monitoring stack deployed
- [ ] Alerts configured
- [ ] Backup schedule created
- [ ] Disaster recovery tested
- [ ] Resource limits set
- [ ] Horizontal autoscaling enabled
- [ ] Network policies applied
- [ ] Secrets properly managed
- [ ] Logging configured
- [ ] Performance optimizations applied
- [ ] Health checks configured
- [ ] Documentation updated

## Support

For production support:
- Email: hoangson091104@gmail.com
- GitHub Issues: https://github.com/SynthoraAI/LLM-Finetuning-Lab/issues
- Documentation: https://docs.synthoraai.com
