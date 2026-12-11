# M0 development setup

## Scope and acceptance criteria

M0 establishes an assessed environment, installable Python package, validated
environment configuration, a minimal FastAPI application, smoke tests and Ruff.
It is complete when the environment is documented and the application runs with
passing smoke tests. The detailed specification is
[project_specification.md](project_specification.md); persistent engineering rules
remain in [Agents.md](../Agents.md), and implementation progress is recorded in
[roadmap.md](roadmap.md).

The source tree introduced for M0 is:

```text
backend/
  src/inspectai_backend/
    __init__.py
    __main__.py      # validated local server launcher
    config.py        # environment and .env settings
    health.py        # liveness route and response schema
    main.py          # application factory
  tests/
pyproject.toml
requirements-dev.lock
```

Only needed components are created. ML, RAG, frontend, datasets, artifacts,
containers and CI are introduced in their assigned milestones. Additional Python
packages can be registered in the root packaging configuration as those
components are implemented; no `sys.path` manipulation is needed.

## Environment assessment: 2026-12-09

| Component | Observed result | Implication |
| --- | --- | --- |
| OS / shell | Windows 10 build 19045, x64; Windows PowerShell 5.1 | Native Windows development verified. |
| Python | Microsoft Store Python 3.11.9; project venv initially has pip 24.0 | Use `py -3.11` and the explicit venv executable. |
| CPU | AMD Ryzen 5 3600, 6 cores / 12 logical processors | CPU execution is available. |
| RAM | 17,103,028,224 bytes, about 15.9 GiB | Reassess memory use before ML fitting. |
| Free disk | C: about 147 GiB; D: about 269 GiB; E: about 463 GiB | Snapshot only; check again before any approved dataset download. |
| Node.js / npm | Node v22.17.0; `npm.cmd` 11.6.4 | Frontend not installed or tested in M0. |
| Git | 2.45.1.windows.1 | Repository inspection available. |
| GPU | NVIDIA GeForce RTX 3050, 8,192 MiB VRAM | GPU hardware detected; ML memory requirements remain unmeasured. |
| NVIDIA driver | 617.14; `nvidia-smi` reports CUDA UMD 13.4 | Driver capability is not proof of an installed CUDA toolkit or a working PyTorch CUDA build. |
| Existing PyTorch | Global installation 2.11.0+cpu; `torch.version.cuda` is `None`; `torch.cuda.is_available()` is false | CUDA execution is unavailable in that installation; PyTorch is not installed into the M0 venv. |
| CUDA toolkit | `nvcc` not found on PATH | Toolkit installation is unverified; do not infer CUDA compatibility from the GPU alone. |
| Docker | CLI not on PATH; usual Docker Desktop CLI path absent | Containers and Docker Compose unverified, not required for M0. |
| WSL | Outside the sandbox, `wsl --status` reports default distribution Ubuntu-18.04 and default version 1 | WSL 2 backend readiness is unverified; the reported default does not meet the planned WSL 2 setup. |

The agent sandbox could not launch the Store Python interpreter or query some
hardware through CIM. Approved execution outside the sandbox was needed to
create the venv and run Python checks. No system packages or drivers were
installed. `npm` resolves to a PowerShell script blocked by the current execution
policy; `npm.cmd` works without changing that policy.
The WSL status check succeeded outside the sandbox; no distribution was started
or modified. Docker Desktop and a working WSL 2 backend must be verified before
container work, and changing or installing them requires separate permission.

Git initially refused inspection because the sandbox account does not own the
repository. Agent checks use `git -c safe.directory=D:/work/InspectAI ...` for
this invocation only; no global trust configuration was changed.

## Reproduce on Windows

Run from the repository root with a working Python 3.11 installation:

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m inspectai_backend
```

In another terminal, run
`Invoke-RestMethod http://127.0.0.1:8000/api/v1/health`.
The expected body is `{"status":"ok"}` with HTTP 200.
The server runs in the foreground until Ctrl+C. The installed `inspectai-api`
entry point invokes the same launcher.

## Linux / macOS command equivalents

These commands are provided for portability; Windows is the assessed platform.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.lock
.venv/bin/python -m pip install --no-deps -e .
test -f .env || cp .env.example .env
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
.venv/bin/python -m pip check
.venv/bin/python -m inspectai_backend
# In another terminal:
curl --fail http://127.0.0.1:8000/api/v1/health
```

Linux containers and other Python versions have not been tested in M0.

## Configuration and health semantics

Pydantic Settings reads `.env` from the **current working directory**, with
process environment variables taking precedence. Run from the repository root
to use the repository's `.env`. Secrets and generated files are excluded by the
existing `.gitignore`; the example contains demonstration values only.

| Variable | Default / validation |
| --- | --- |
| `APP_NAME` | `InspectAI`; must be nonempty after trimming. |
| `APP_ENV` | `development`; accepts `development`, `test`, `production`. |
| `APP_HOST` | `127.0.0.1`; accepts only `127.0.0.1`, `::1`, `localhost`. |
| `APP_PORT` | `8000`; integer from 1 through 65535. |
| `LOG_LEVEL` | `INFO`; accepts `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`. |

Invalid active settings fail startup before the launcher opens a socket. Other
`.env` keys are ignored for now, so future settings do not cause M0 startup to
fail. `APP_ENV` is descriptive in M0; it does not enable production features.
Use the provided launcher to apply host, port and logging settings.

`GET /api/v1/health` is a liveness endpoint with a typed Pydantic response. It
does not query optional services, inspect the GPU, load weights, or claim that
inspection functionality is ready. Unversioned `/health` is not an alias.
OpenAPI and interactive documentation use FastAPI's standard `/openapi.json`
and `/docs` paths. HTTP errors currently use FastAPI's standard JSON `detail`
response. Authentication and authorization must be designed before any public
deployment; the M0 launcher restricts binding to loopback.

## Dependency policy and risks

`pyproject.toml` declares bounded direct runtime and development dependencies,
Python 3.11 as the initial supported interpreter, and a pinned setuptools build
backend. `requirements-dev.lock` records the exact resolved runtime and test
dependency versions from the isolated Windows venv; it excludes the editable
project and is installed before the local package. It is a pip requirements
snapshot, not a hash-verified multi-platform lock. Other platforms still require
validation. Do not install into the existing global environment, whose packages
were not selected as a compatible InspectAI set.

Before installation, `pip install --dry-run -e '.[dev]'` successfully resolved
Python 3.11 compatible metadata and wheels. Package selection is verified by
executed checks recorded in the roadmap, not by resolver success alone.
The first smoke run exposed Starlette 1.10's deprecation of `httpx` in its test
client. The development dependency uses `httpx2`, as required by the installed
Starlette implementation; warnings remain errors rather than being suppressed.

To intentionally update dependencies in a clean venv, resolve and install
`.[data,dev,notebooks]` for the current M1 tooling, run the checks, then regenerate
the snapshot:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade -e '.[data,dev,notebooks]'
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "from pathlib import Path; import subprocess, sys; result = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze', '--exclude-editable'], text=True); Path('requirements-dev.lock').write_text(result, encoding='utf-8')"
```

Review the snapshot diff and validate a fresh installation before accepting an
update. Recheck the pinned build backend separately when updating packaging.

M1 adds NumPy, Pillow and notebook tooling; see [dataset.md](dataset.md).
Model dependency compatibility (PyTorch, torchvision, Anomalib and CUDA) remains
unresolved until M2. Reassess supported versions and
device requirements together before installing anything. The observed 8 GiB
VRAM and 16 GiB RAM may constrain later experiment configurations; no training
or inference capacity has been measured. Dataset and model downloads require
explicit permission. Docker/WSL provisioning and all system installations also
remain separate from M0.

Implementation references consulted:
[FastAPI testing](https://fastapi.tiangolo.com/tutorial/testing/),
[FastAPI settings](https://fastapi.tiangolo.com/advanced/settings/),
[Ruff configuration](https://docs.astral.sh/ruff/configuration/), and
[setuptools configuration](https://setuptools.pypa.io/en/latest/userguide/pyproject_config.html).
