# Solidity LLM Ops: End-to-End Inference Engine

![Build Status](https://img.shields.io/badge/build-passing-brightgreen)
![Docker](https://img.shields.io/badge/container-dockerized-blue)
![Stack](https://img.shields.io/badge/tech-PyTorch%20%7C%20FastAPI%20%7C%20Tiktoken-orange)

An industrial-grade MLOps implementation of a generative language model for Solidity smart contracts.

## 🏗 Architecture

This project demonstrates a complete **Data -> Train -> Deploy** lifecycle:

* **Core Model**: Custom Decoder-only Transformer (54M params) with Rotary Positional Embeddings.
* **Data Pipeline**: Recursive crawler for **OpenZeppelin** libraries with **Tiktoken (BPE)** optimization (4x compression rate).
* **Infrastructure**: 
    * **Inference**: Asynchronous serving via **FastAPI**.
    * **Deployment**: Fully containerized with **Docker** (using PyTorch base images for stability).
    * **CI/CD**: Reproducible build environment via multi-stage Dockerfiles.

## 🚀 Quick Start

```bash
# 1. Pull the image
docker pull (your-docker-id)/solidity-gpt:v2

# 2. Run the microservice
docker run -p 8000:8000 --name gpt-engine (your-docker-id)/solidity-gpt:v2

# 3. Test API
curl -X POST "http://localhost:8000/generate" \
     -H "Content-Type: application/json" \
     -d '{"prompt": "contract ERC20", "max_tokens": 100}'
