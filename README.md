# InspectAI

### Intelligent Industrial Inspection & Maintenance Copilot

![Status](https://img.shields.io/badge/status-in_development-orange)
![Python](https://img.shields.io/badge/Python-ML-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-red)
![Docker](https://img.shields.io/badge/Docker-Deployment-blue)

## Overview

InspectAI is an end-to-end industrial AI inspection platform
designed to detect visual manufacturing anomalies and assist
technicians through evidence-grounded technical recommendations.

The project combines Computer Vision, Deep Learning,
Retrieval-Augmented Generation, Large Language Models,
Full-Stack Development and MLOps.

The initial use case focuses on printed circuit board inspection.

## Problem statement

Manual industrial inspection can be time-consuming, inconsistent
and difficult to scale.

Traditional supervised defect detection systems also require
representative examples of different defect types.

InspectAI explores anomaly detection approaches that learn from
normal product images and identify deviations from expected
visual patterns.

The system combines inspection results with technical documentation
through a RAG-powered maintenance assistant.

## Planned features

- PCB visual anomaly detection.
- Unsupervised anomaly detection using PatchCore.
- Comparative evaluation using EfficientAD.
- Anomaly maps and segmentation masks.
- Interactive inspection visualization.
- Technical PDF document ingestion.
- Semantic and hybrid document retrieval.
- LLM-powered maintenance assistant with source citations.
- Historical inspection analytics.
- Model benchmarking and experiment tracking.
- Containerized application deployment.
- Optional optimized edge inference.

## Technology stack

### AI and Machine Learning

- Python
- PyTorch
- Anomalib
- OpenCV
- scikit-learn
- PatchCore
- EfficientAD

### Generative AI

- Retrieval-Augmented Generation
- Large Language Models
- Sentence Transformers
- Qdrant
- Ollama
- PyMuPDF

### Backend

- FastAPI
- Pydantic
- SQLAlchemy
- PostgreSQL
- Alembic

### Frontend

- React
- TypeScript
- Vite
- Tailwind CSS
- Recharts

### MLOps and Infrastructure

- MLflow
- Docker
- Docker Compose
- GitHub Actions
- ONNX Runtime

## Planned architecture

The platform follows a modular architecture with independent
computer vision, knowledge retrieval, application and
presentation layers.

See [Architecture](docs/architecture.md).

## Dataset

The initial computer vision experiments use the Amazon
Visual Anomaly Dataset (VisA).

Dataset repository:
https://github.com/amazon-science/spot-diff

Initial category: pcb1.

Datasets and trained model artifacts are not committed
to the repository.

## Repository structure

    inspectai/
    ├── backend/
    ├── frontend/
    ├── ml/
    ├── rag/
    ├── notebooks/
    ├── docs/
    ├── scripts/
    ├── data/
    └── artifacts/

Directories will be introduced progressively during development.

## Development roadmap

See [Roadmap](docs/roadmap.md).

## Installation

Installation instructions will be added and verified during
the relevant implementation milestones.

## Model performance

Evaluation results will be published after completing
reproducible experiments.

No performance claims are currently made.

## Future extensions

- Multimodal vision-language models.
- Agentic AI workflows.
- Real-time camera inspection.
- IoT sensor integration.
- Predictive maintenance.
- Embedded Edge AI deployment.
- NVIDIA Jetson integration.

## Project status

Under development.

## Disclaimer

InspectAI is an educational engineering project and research
prototype. It is not a certified industrial quality assurance
or maintenance system.
