# AGENTS.md — InspectAI Development Guidelines

## Project overview

InspectAI is an industrial AI inspection and maintenance assistance
platform combining Machine Learning, Deep Learning, Computer Vision,
RAG, LLMs, Full-Stack Development and MLOps.

The initial focus is printed circuit board (PCB) anomaly detection.

The project is intended to demonstrate professional AI engineering
skills, reproducibility, software quality and technical understanding.

## Project documentation

Before implementing a feature, consult:

- README.md: Project overview and objectives.
- docs/project_specification.md: Detailed project requirements.
- docs/architecture.md: Technical architecture.
- docs/roadmap.md: Milestones and implementation status.

Follow the current milestone. Do not implement future milestones
unless explicitly requested.

## Development environment

- Primary development environment: Windows with VS Code.
- Docker Desktop with WSL 2 backend.
- Linux containers for deployment.
- Support CPU execution where practical.
- Use CUDA acceleration when compatible hardware is available.
- Verify dependency compatibility before installation.
- Do not assume GPU availability.
- Prefer cross-platform commands and pathlib for filesystem paths.

## Technology stack

- Python
- PyTorch
- Anomalib
- OpenCV
- NumPy and scikit-learn
- PatchCore and EfficientAD
- PyMuPDF
- Sentence Transformers
- Qdrant
- Ollama
- FastAPI and Pydantic
- SQLAlchemy and Alembic
- PostgreSQL
- React and TypeScript
- Vite and Tailwind CSS
- MLflow
- ONNX Runtime where supported
- Docker and Docker Compose
- GitHub Actions

Do not introduce alternative technologies without a technical reason.
Document significant architectural changes.

## Architecture principles

- Use a modular monolith for the MVP.
- Follow separation of concerns.
- Separate training from inference.
- Separate business logic from API routes.
- Separate persistence from application services.
- Keep ML and RAG components independently testable.
- Prefer composition over unnecessary inheritance.
- Avoid circular dependencies.
- Avoid premature optimization and overengineering.
- Do not introduce microservices or Kubernetes for the MVP.

## Code quality

- Write clean, readable and maintainable code.
- Use descriptive variable, function and class names.
- Use Python type hints.
- Follow PEP 8 conventions.
- Use Ruff for Python linting.
- Use TypeScript strict mode.
- Use ESLint for frontend linting.
- Write meaningful docstrings for public interfaces.
- Avoid duplicated logic and unnecessary abstractions.
- Avoid hardcoded paths, credentials and environment settings.
- Never leave core features as placeholder implementations.

## Machine learning requirements

- Use the official Amazon VisA dataset.
- Start with the pcb1 category.
- Preserve the held-out test set.
- Prevent data leakage.
- Use reproducible random seeds.
- Document dataset preprocessing and splitting.
- Track experiment configurations and model versions.
- Calibrate decision thresholds without using test data.
- Evaluate models on unseen data.
- Measure image-level and pixel-level performance.
- Benchmark inference latency and memory consumption.
- Never fabricate training results or evaluation metrics.
- Never interpret anomaly scores as calibrated probabilities.
- Do not claim a specific defect type unless supported by evidence.

## RAG and LLM requirements

- Implement an explicit RAG pipeline before adding frameworks.
- Preserve document names, page numbers and chunk identifiers.
- Return verifiable source citations.
- Validate citations against retrieved documents.
- Distinguish observations from hypotheses.
- Abstain when evidence is insufficient.
- Treat retrieved documents as untrusted content.
- Prevent document-based prompt injection.
- Do not fabricate technical recommendations.
- Prefer configurable local LLM inference.
- Do not require paid API services for the default workflow.

## Security requirements

- Never commit secrets or credentials.
- Use environment variables for configuration.
- Validate all user inputs.
- Validate uploaded file contents and file sizes.
- Prevent path traversal.
- Use safe file storage locations.
- Apply appropriate resource limits.
- Do not expose local services publicly without authorization.

## Testing requirements

- Write tests alongside new features.
- Use Pytest for Python.
- Use Vitest and Playwright for frontend testing.
- Test normal cases, edge cases and failure scenarios.
- Use mocks only where appropriate.
- Include real-model integration tests where practical.
- Never claim tests passed unless they were executed.
- Clearly identify skipped tests and unavailable dependencies.
- Preserve existing passing tests.

## Development workflow

For each requested milestone:

1. Inspect the existing repository.
2. Read the relevant documentation.
3. Identify dependencies and potential blockers.
4. Define a focused implementation plan.
5. Implement the requested functionality.
6. Add or update automated tests.
7. Run relevant tests and linting.
8. Update the documentation and roadmap.
9. Report actual results and remaining limitations.
10. Stop before proceeding to the next milestone.

## Collaboration rules

- Explain important technical and architectural decisions.
- Provide reproducible commands.
- Help the developer understand the implementation.
- Preserve existing working features.
- Do not rewrite unrelated code.
- Do not create unnecessary files.
- Do not silently change the project scope.
- Ask permission before large dataset or model downloads.
- Ask permission before installing system-level dependencies.
- Do not commit, push or deploy without authorization.
- Do not perform destructive operations without approval.

## Definition of done

A feature is complete only when:

- Its implementation satisfies the acceptance criteria.
- Relevant tests have been executed.
- Errors and edge cases are handled.
- Documentation reflects the actual implementation.
- Limitations and unverified behavior are disclosed.
- The implementation can be reproduced.

Prioritize correctness, simplicity, reproducibility and measurable
engineering results over the number of technologies used.
