# anaconda-sagemaker-runtime

A SageMaker-compatible inference container for
[Anaconda AI Catalog](https://anaconda.com) models. Pulls a curated GGUF
model from the Anaconda AI Catalog at endpoint startup and serves it via an
OpenAI-compatible API backed by [llama.cpp](https://github.com/ggml-org/llama.cpp).

```text
SageMaker → FastAPI adapter (:8080) → llama-server (:8081)
```

## Why?

The Anaconda AI Catalog provides curated, policy-governed models.
This container lets you deploy those models directly to SageMaker real-time
endpoints using your own AWS account. You may with to stage the model file onto
S3 or allow the container to pull from the catalog at endpoint startup using
your Anaconda API key.

## What It Does

- Serves `/ping` and `/invocations` as required by SageMaker
- Routes `/invocations` to `/v1/chat/completions` or `/v1/completions` based
  on the request body shape
- Supports streaming (`"stream": true`) via SSE pass-through
- Returns `503` from `/ping` while the model is loading, then `200` once
  llama-server is healthy — compatible with SageMaker's startup health check

### Model Loading Modes

The container supports two ways to get the model onto the instance:

**Mode A — S3 preload:** The model is pre-staged to S3 and
SageMaker downloads it to `/opt/ml/model/` via `ModelDataSource` *before* the
container starts. The entrypoint detects the file and skips any download.
This is the fastest cold-start path (~20-30 seconds for model load only after provisioning).

**Mode B — Catalog download:** Set `ANACONDA_MODEL_ID` and
`ANACONDA_AUTH_API_KEY` as environment variables. The container downloads the
model from the Anaconda AI Catalog at startup. Requires
`ContainerStartupHealthCheckTimeoutInSeconds=3600` to allow time for large
model downloads.

## Architecture

```text
Container startup
    ├── FastAPI adapter starts on :8080 → /ping returns 503
    ├── Model resolved (preloaded from /opt/ml/model/ or downloaded from catalog)
    ├── llama-server starts once model is on disk
    └── /ping returns 200 → SageMaker marks endpoint InService

Runtime
    POST /invocations → llama-server /v1/chat/completions or /v1/completions
    GET  /ping        → health check
```

## Repository Structure

```text
anaconda-sagemaker-runtime/
├── Dockerfile            # Based on ghcr.io/ggml-org/llama.cpp:server-cuda-b{N}
├── requirements.txt      # Python deps for the FastAPI adapter
└── adapter/
    ├── entrypoint.sh     # Startup orchestration
    ├── download_model.py # Downloads GGUF via anaconda-ai (ai-catalyst backend)
    └── app.py            # FastAPI adapter — /ping and /invocations
```

## Prerequisites

- Docker with NVIDIA GPU support
  ([nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html))
- An [Anaconda AI Catalyst](https://anaconda.com) subscription and API key
- An AWS account with SageMaker access
- A SageMaker execution IAM role
- An ECR repository to push the image to

## Quickstart

### 1. Clone

```bash
git clone https://github.com/<your-org>/anaconda-sagemaker-runtime
cd anaconda-sagemaker-runtime
```

### 2. Build

```bash
docker build \
  -t anaconda-sagemaker-runtime:latest \
  -f Dockerfile \
  .
```

> **Base image note:** The Dockerfile is pinned to a specific daily llama.cpp
> build (`server-cuda-b{N}`). See [Updating the base image](#updating-the-base-image)
> if you need a different version.

### 3. Test locally

```bash
docker run --rm --gpus all \
  -p 8080:8080 \
  -e ANACONDA_MODEL_ID="Qwen2.5-7B-Instruct/Q4_K_M" \
  -e ANACONDA_AUTH_API_KEY="ana_xxxxxxxxxxxx" \
  anaconda-sagemaker-runtime:latest
```

Once the model has downloaded and `/ping` returns `200`:

```bash
# Health check
curl http://localhost:8080/ping

# Chat completion
curl -s http://localhost:8080/invocations \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What is conda?"}],
    "max_tokens": 128
  }' | python3 -m json.tool

# Streaming
curl -s http://localhost:8080/invocations \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Count to 5."}],
    "max_tokens": 64,
    "stream": true
  }'
```

### 4. Push to ECR

```bash
AWS_ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
AWS_REGION=us-east-1
ECR_REPO=anaconda-sagemaker-runtime

# Create the repository if it does not exist
aws ecr create-repository \
  --repository-name ${ECR_REPO} \
  --region ${AWS_REGION} 2>/dev/null || true

# Authenticate
aws ecr get-login-password --region ${AWS_REGION} \
  | docker login --username AWS --password-stdin \
    ${AWS_ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com

# Tag and push
docker tag anaconda-sagemaker-runtime:latest \
  ${AWS_ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}:latest

docker push \
  ${AWS_ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}:latest
```

### 5. Deploy to SageMaker

There are two deployment modes. Choose the one that fits your workflow.

#### Mode A — S3 preload

Pre-stage the GGUF to S3, then point SageMaker's `ModelDataSource` at it.
SageMaker downloads the model to `/opt/ml/model/` before the container starts.
No API key needed in the container environment. Here the model is stored in the
S3 prefix path with the filename `model.gguf`.

```bash
IMAGE_URI=${AWS_ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}:latest
ROLE_ARN=arn:aws:iam::${AWS_ACCOUNT}:role/SageMakerExecution
MODEL_NAME=qwen2-5-7b-q4
ENDPOINT_NAME=qwen2-5-7b-q4-endpoint
MODEL_S3_PREFIX=s3://my-bucket/anaconda-models/Qwen2.5-7B-Instruct/Q4_K_M/

aws sagemaker create-model \
  --model-name ${MODEL_NAME} \
  --execution-role-arn ${ROLE_ARN} \
  --primary-container '{
    "Image": "'"${IMAGE_URI}"'",
    "ModelDataSource": {
      "S3DataSource": {
        "S3Uri": "'"${MODEL_S3_PREFIX}"'",
        "S3DataType": "S3Prefix",
        "CompressionType": "None"
      }
    }
  }'

aws sagemaker create-endpoint-config \
  --endpoint-config-name ${MODEL_NAME}-config \
  --production-variants '[{
    "VariantName":                                 "primary",
    "ModelName":                                   "'"${MODEL_NAME}"'",
    "InstanceType":                                "ml.g5.2xlarge",
    "InitialInstanceCount":                        1,
    "ModelDataDownloadTimeoutInSeconds":            1200,
    "ContainerStartupHealthCheckTimeoutInSeconds":  600
  }]'

aws sagemaker create-endpoint \
  --endpoint-name ${ENDPOINT_NAME} \
  --endpoint-config-name ${MODEL_NAME}-config
```

#### Mode B — Catalog download

The container downloads the model from the Anaconda AI Catalog at startup.
Simpler setup but slower cold start.

**Important:** `ContainerStartupHealthCheckTimeoutInSeconds` must be set high
enough for the model to download before SageMaker's health check times out.
`3600` (1 hour) is recommended for all but the smallest models.

> **Fast failure:** If the model is blocked by organization policy, requires
> license acceptance, or does not exist in the catalog, the container will exit
> immediately and SageMaker will mark the endpoint as **Failed** within seconds.
> Check CloudWatch Logs for the specific reason.

```bash
IMAGE_URI=${AWS_ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}:latest
ROLE_ARN=arn:aws:iam::${AWS_ACCOUNT}:role/SageMakerExecution
MODEL_NAME=qwen2-5-7b-q4
ENDPOINT_NAME=qwen2-5-7b-q4-endpoint

aws sagemaker create-model \
  --model-name ${MODEL_NAME} \
  --execution-role-arn ${ROLE_ARN} \
  --primary-container '{
    "Image": "'"${IMAGE_URI}"'",
    "Environment": {
      "ANACONDA_MODEL_ID": "Qwen2.5-7B-Instruct/Q4_K_M",
      "ANACONDA_AUTH_API_KEY":  "ana_xxxxxxxxxxxx"
    }
  }'

aws sagemaker create-endpoint-config \
  --endpoint-config-name ${MODEL_NAME}-config \
  --production-variants '[{
    "VariantName":                                 "primary",
    "ModelName":                                   "'"${MODEL_NAME}"'",
    "InstanceType":                                "ml.g5.2xlarge",
    "InitialInstanceCount":                        1,
    "ContainerStartupHealthCheckTimeoutInSeconds": 3600
  }]'

aws sagemaker create-endpoint \
  --endpoint-name ${ENDPOINT_NAME} \
  --endpoint-config-name ${MODEL_NAME}-config
```

### 6. Invoke the endpoint

```python
import boto3, json

runtime = boto3.client("sagemaker-runtime")

response = runtime.invoke_endpoint(
    EndpointName="qwen2-5-7b-q4-endpoint",
    ContentType="application/json",
    Body=json.dumps({
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user",   "content": "What is conda?"},
        ],
        "max_tokens": 512,
    }),
)

print(json.loads(response["Body"].read()))
```

Raw completions (non-chat) are also supported:

```python
response = runtime.invoke_endpoint(
    EndpointName="qwen2-5-7b-q4-endpoint",
    ContentType="application/json",
    Body=json.dumps({
        "prompt":     "The capital of France is",
        "max_tokens": 64,
    }),
)
```

#### Using sagemaker-core (v3 SDK)

If you have `sagemaker-core` installed (`pip install sagemaker-core`), you can
use the object-oriented API:

```python
from sagemaker.core.resources import Endpoint
import boto3, json

endpoint = Endpoint.get(
    "qwen2-5-7b-q4-endpoint",
    session=boto3.Session(),
    region="us-east-1",
)

# Chat completion
response = endpoint.invoke(
    body=json.dumps({
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user",   "content": "What is conda?"},
        ],
        "max_tokens": 512,
    }),
    content_type="application/json",
)
print(json.loads(response.body))

# Streaming
response = endpoint.invoke_with_response_stream(
    body=json.dumps({
        "messages": [{"role": "user", "content": "Explain conda in detail."}],
        "max_tokens": 1024,
        "stream": True,
    }),
    content_type="application/json",
)
for event in response["Body"]:
    chunk = event.get("PayloadPart", {}).get("Bytes", b"")
    if chunk:
        print(chunk.decode("utf-8"), end="", flush=True)
```

## Environment Variables

### Required for Mode B (catalog download)

Not needed when using Mode A (S3 preload via `ModelDataSource`).

| Variable | Description |
|---|---|
| `ANACONDA_MODEL_ID` | Model and quantization, e.g. `Qwen2.5-7B-Instruct/Q4_K_M` |
| `ANACONDA_AUTH_API_KEY` | Your Anaconda API key |

### Optional

| Variable | Default | Description |
|---|---|---|
| `ANACONDA_AUTH_DOMAIN` | `anaconda.com` | Anaconda API domain |
| `LLAMA_ARG_CTX_SIZE` | `8192` | Context window size in tokens |
| `LLAMA_ARG_PARALLEL` | `4` | Number of parallel inference sequences |
| `LLAMA_ARG_N_GPU_LAYERS` | `999` | GPU layers to offload (999 = all) |
| `INFERENCE_TIMEOUT_SECONDS` | `300` | Max seconds to wait for a response |
| `HEALTH_TIMEOUT_SECONDS` | `600` | Max seconds to wait for llama-server startup |
| `LOG_REQUEST_BODY` | `0` | Set to `1` to log request bodies to CloudWatch |

> ⚠️ Enabling `LOG_REQUEST_BODY` writes all prompts to CloudWatch Logs.
> Ensure log retention is configured appropriately for your data policy.

All [llama-server arguments](https://github.com/ggml-org/llama.cpp/tree/master/tools/server#usage)
that support environment variables can be passed as `LLAMA_ARG_*` container
environment variables. For example: `LLAMA_ARG_BATCH=4096`,
`LLAMA_ARG_CACHE_TYPE_K=q8_0`, `LLAMA_ARG_FLASH_ATTN=on`,
`LLAMA_ARG_JINJA=1`.

## Supported Instance Types

GPU is required. Recommended instance families:

| Instance | GPU | VRAM | Suitable for |
|---|---|---|---|
| `ml.g4dn.xlarge` | Tesla T4 | 16 GB | Models up to ~8B Q4 |
| `ml.g5.2xlarge` | A10G | 24 GB | Models up to ~13B Q4 |
| `ml.g5.12xlarge` | 4× A10G | 96 GB | Models up to ~70B Q4 |
| `ml.g5.48xlarge` | 8× A10G | 192 GB | Largest models |

## Model Identifiers

For Mode B (pull models at runtime) models are identified using the format:

```text
<ModelName>/<Quantization>
```

Supported quantization methods: `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`

Examples:

```text
Qwen2.5-7B-Instruct/Q4_K_M
Llama-3.2-3B-Instruct/Q5_K_M
```

See the [Anaconda AI Catalog](https://anaconda.com) for the full list of
available models.

## Updating the Base Image

The Dockerfile is pinned to a specific daily llama.cpp build for
reproducibility. To update:

1. Check https://github.com/orgs/ggml-org/packages/container/package/llama.cpp
   for the latest `server-cuda-b{N}` tag
2. Verify locally:
   ```bash
   docker run --rm --gpus all ghcr.io/ggml-org/llama.cpp:server-cuda-b{N} \
     --version 2>&1 | grep "build"
   ```
3. Update the `FROM` line in `Dockerfile`
4. Rebuild and retest before pushing

## License

[Apache 2.0](LICENSE)
