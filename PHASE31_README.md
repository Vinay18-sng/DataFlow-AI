# Phase 31 — Containerization and CI/CD

This package does **not overwrite** your existing `docker-compose.yml` or model. It adds two local-only application services. It is a deployment starting point; launch depends on imports and file paths in your existing `api/main.py` and `dashboard/app.py` (not provided in this conversation).

## Install

Extract the archive into `D:\DataFlow-AI` preserving folder paths. `models/`, `data/`, `artifacts/` must exist on your Windows host. Run:

```powershell
cd D:\DataFlow-AI
.\.venv\Scripts\python.exe .\deploy\check_phase31.py
docker compose -f compose.apps.yml config --quiet
docker compose -f compose.apps.yml build
docker compose -f compose.apps.yml up -d
docker compose -f compose.apps.yml ps
docker compose -f compose.apps.yml logs --tail 80 api dashboard
```

API: http://localhost:8000/docs (FastAPI docs, if app boots), dashboard: http://localhost:8501.

## Important compatibility considerations

* scikit-learn is pinned to 1.6.1 to match the original saved model. Python 3.11 is used in containers.
* The original model, archived data, and artifacts are host mounted read-only; they are not stored in the Docker image or GitHub CI.
* Application scripts with hardcoded `D:\DataFlow-AI` paths or `localhost` API references **may require adapting to `/app` and `http://api:8000`** for the container. `DATAFLOW_API_URL` is provided to the dashboard, but its code must read that environment variable to use it.
* If the API needs extra libraries, add them to `deploy/requirements-container.txt` and rebuild.
* If your existing API needs more than a model and data folder, add explicit mounts. SQLite is mounted read-only to avoid concurrent writes or corrupting the known working database; run monitoring on your host for now.
* CI checks Python syntax, Phase 30 controller safety tests, and Docker build. It deliberately does not claim to test real inference without model artifacts.
* Use local-only port bindings. Do not expose this demonstration directly to the public internet without authentication and infrastructure hardening.
* Do not push model artifacts, private datasets, SQLite databases, environment files or credentials to GitHub. Add them to your existing `.gitignore` if not already ignored.

## Stop just the app services

```powershell
docker compose -f compose.apps.yml down
```

Your existing Kafka Compose project is not changed. Since Compose files can merge or override services, use `-f compose.apps.yml` alone for the app stack until configuration is verified.

## GitHub Actions

Commit the workflow and code to your own GitHub repository. The workflow will run on push and pull requests. If your repo uses different API entrypoint paths, adjust the Dockerfile and CI syntax-check command. The workflow does not publish containers or deploy to a server.
