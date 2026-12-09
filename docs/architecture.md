# InspectAI — System Architecture

## 1. Architecture overview

InspectAI uses a modular monolith architecture for the MVP.

The application is divided into the following logical layers:

1. Presentation layer
2. Application and API layer
3. Computer vision engine
4. RAG and LLM engine
5. Persistence layer
6. MLOps and deployment infrastructure

## 2. System diagram

```mermaid
flowchart TD
    User[User] --> UI[React Frontend]
    UI --> API[FastAPI Backend]

    API --> Inspection[Inspection Service]
    API --> Documents[Document Service]
    API --> Copilot[AI Copilot]

    Inspection --> CV[Computer Vision Engine]
    CV --> Model[PatchCore / EfficientAD]
    Model --> Results[Anomaly Results]

    Inspection --> PostgreSQL[(PostgreSQL)]
    Results --> Inspection
    Inspection --> Copilot

    Documents --> Parser[PDF Extraction]
    Parser --> Chunker[Text Chunking]
    Chunker --> Embeddings[Embedding Model]
    Embeddings --> Qdrant[(Qdrant)]

    Copilot --> Retrieval[Retrieval Pipeline]
    Retrieval --> Qdrant
    Retrieval --> LLM[Local LLM]
    LLM --> Report[Grounded Report]
    Report --> Copilot

    Inspection --> Storage[File Storage]
    Documents --> Storage

    Training[ML Training Pipeline] --> Artifacts[Model Artifacts]
    Training --> MLflow[MLflow Tracking]
    Artifacts --> Model
```

## 3. Computer vision engine

Responsibilities:

- Dataset loading and validation.
- Image preprocessing.
- Feature extraction.
- Anomaly detection.
- Anomaly map generation.
- Threshold-based decisions.
- Model evaluation.
- Inference benchmarking.

Initial models:

- Pretrained feature-distance baseline.
- PatchCore.
- EfficientAD.

Training must remain separate from application inference.

## 4. RAG engine

Offline ingestion:

PDF documents
-> Text extraction
-> Chunking
-> Embedding generation
-> Qdrant indexing

Online generation:

User question and inspection context
-> Query embedding
-> Document retrieval
-> Prompt construction
-> LLM inference
-> Citation validation
-> Structured response

Retrieved document content must be treated as untrusted data.

## 5. Backend

FastAPI exposes versioned REST endpoints.

Business logic belongs in application services.
Database operations belong in repositories.
Request and response contracts use Pydantic schemas.

## 6. Frontend

React and TypeScript provide:

- Dashboard
- New Inspection
- Inspection History
- AI Copilot
- Knowledge Base
- Model Performance

The frontend communicates with the backend through REST APIs.

## 7. Persistence

PostgreSQL:

- Inspections
- Model versions
- Generated reports
- Document metadata

Qdrant:

- Document embeddings
- Text chunks
- Retrieval metadata

Filesystem:

- Uploaded images
- Uploaded documents
- Anomaly visualizations
- Model checkpoints
- Experiment artifacts

## 8. Infrastructure

Development starts locally on Windows.

Docker Desktop with WSL 2 provides Linux container execution.

Docker Compose will manage application services when the
required components have been implemented.

GPU acceleration is optional and depends on available hardware.

## 9. Architectural constraints

- No microservices for the initial MVP.
- No Kubernetes for the initial MVP.
- No mandatory paid external services.
- No fabricated evaluation results.
- No unsupported diagnostic claims.
- No public deployment without authorization.

## 10. Future extensions

- Multimodal vision-language models.
- Tool-using AI assistants.
- Hybrid retrieval and reranking.
- Real-time camera inspection.
- Sensor-based anomaly detection.
- MQTT integration.
- Edge AI deployment.

## 11. Architectural decisions

Record significant architectural changes here, including:

- Decision
- Technical motivation
- Alternatives considered
- Trade-offs
- Date
