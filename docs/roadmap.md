# InspectAI — Development Roadmap

## Current milestone

M0 — Repository Foundation

## Project milestones

### M0 — Repository Foundation

Status: Not started

- [ ] Assess development environment.
- [ ] Verify Python, Node.js, Git and Docker.
- [ ] Inspect GPU and CUDA availability.
- [ ] Establish dependency management.
- [ ] Configure environment variables.
- [ ] Create initial repository structure.
- [ ] Configure linting and testing.
- [ ] Implement FastAPI health endpoint.
- [ ] Run automated smoke tests.

Acceptance criteria:

The development environment is documented and the minimal
application runs with passing smoke tests.

### M1 — Dataset Preparation

Status: Not started

- [ ] Obtain Amazon VisA dataset.
- [ ] Inspect pcb1 images and annotations.
- [ ] Validate dataset integrity.
- [ ] Preserve official test separation.
- [ ] Define validation methodology.
- [ ] Implement reusable preprocessing.
- [ ] Create exploration notebook.
- [ ] Implement dataset validation tests.

Acceptance criteria:

Dataset loading and preprocessing are reproducible,
documented and tested.

### M2 — Computer Vision Pipeline

Status: Not started

- [ ] Implement feature-distance baseline.
- [ ] Implement PatchCore.
- [ ] Fit model on normal images.
- [ ] Calibrate thresholds.
- [ ] Implement inference pipeline.
- [ ] Generate anomaly maps and masks.
- [ ] Generate visual overlays.
- [ ] Save model artifacts.

Acceptance criteria:

A real fitted model produces anomaly predictions and
visualizations on unseen PCB images.

### M3 — Evaluation and MLOps

Status: Not started

- [ ] Implement EfficientAD.
- [ ] Implement evaluation metrics.
- [ ] Measure image-level AUROC.
- [ ] Measure pixel-level AUROC and AUPRO.
- [ ] Measure precision, recall and F1.
- [ ] Benchmark inference latency.
- [ ] Measure memory consumption.
- [ ] Integrate MLflow.
- [ ] Compare models.
- [ ] Select deployment candidate.

Acceptance criteria:

A reproducible comparison of actual model performance
is documented.

### M4 — RAG and LLM

Status: Not started

- [ ] Collect legally usable technical documents.
- [ ] Implement PDF parsing.
- [ ] Implement token-aware chunking.
- [ ] Configure embedding model.
- [ ] Configure Qdrant.
- [ ] Implement document indexing.
- [ ] Implement semantic retrieval.
- [ ] Integrate local LLM provider.
- [ ] Implement grounded generation.
- [ ] Validate source citations.
- [ ] Evaluate retrieval and answer quality.

Acceptance criteria:

The assistant retrieves relevant documents, generates grounded
answers and abstains when supporting evidence is unavailable.

### M5 — Backend Integration

Status: Not started

- [ ] Configure PostgreSQL.
- [ ] Implement database models.
- [ ] Configure Alembic migrations.
- [ ] Implement inspection endpoints.
- [ ] Implement document endpoints.
- [ ] Implement copilot endpoints.
- [ ] Implement analytics endpoints.
- [ ] Integrate ML and RAG components.
- [ ] Implement upload security.
- [ ] Run API integration tests.

Acceptance criteria:

The API supports the complete inspection and report
generation workflow.

### M6 — Frontend

Status: Not started

- [ ] Initialize React and TypeScript.
- [ ] Build dashboard.
- [ ] Build image inspection interface.
- [ ] Implement heatmap visualization.
- [ ] Build inspection history.
- [ ] Build AI copilot interface.
- [ ] Build knowledge base.
- [ ] Build model performance page.
- [ ] Integrate real backend endpoints.
- [ ] Run end-to-end tests.

Acceptance criteria:

The application supports complete user workflows
through a functional web interface.

### M7 — Deployment and Optimization

Status: Not started

- [ ] Create Dockerfiles.
- [ ] Configure Docker Compose.
- [ ] Configure persistent volumes.
- [ ] Configure GitHub Actions.
- [ ] Attempt compatible model export.
- [ ] Validate optimized inference.
- [ ] Benchmark performance.
- [ ] Document deployment commands.

Acceptance criteria:

The application can be deployed reproducibly and
verified through automated checks.

### M8 — Final Audit and Portfolio

Status: Not started

- [ ] Audit repository quality.
- [ ] Resolve verified bugs.
- [ ] Run complete test suite.
- [ ] Finalize architecture documentation.
- [ ] Create model card.
- [ ] Publish evaluation report.
- [ ] Update README with actual results.
- [ ] Capture application screenshots.
- [ ] Record demonstration video.
- [ ] Prepare quantified CV descriptions.

Acceptance criteria:

The project is reproducible, documented, tested
and ready for technical portfolio presentation.

## Future milestones

These are outside the initial MVP.

- V2: Multimodal vision-language models.
- V3: Agentic AI and tool calling.
- V4: Embedded Edge AI deployment.
- V5: Sensor-based predictive maintenance.

## Development log

For each completed milestone, record:

- Completion date
- Implemented functionality
- Files changed
- Tests executed
- Actual results
- Architectural decisions
- Known limitations
- Remaining blockers
