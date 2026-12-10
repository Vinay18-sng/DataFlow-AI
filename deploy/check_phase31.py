"""Local non-destructive prerequisite check, run from any working directory."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
items = {
    'Forecasting API': ROOT/'api/main.py',
    'Streamlit entrypoint': ROOT/'dashboard/app.py',
    'Baseline model': ROOT/'models/dataflow_random_forest_v1.joblib',
    'Phase 30 controller tests': ROOT/'src/training/test_retraining_controller.py',
    'Dockerfile': ROOT/'deploy/Dockerfile',
    'Apps compose': ROOT/'compose.apps.yml',
}
print('=== DATAFLOW AI PHASE 31 PRECHECK ===')
missing=[]
for name, path in items.items():
    ok=path.is_file()
    print(f'{name}: {"FOUND" if ok else "MISSING"}')
    if not ok: missing.append(name)
try:
    result=subprocess.run(['docker','compose','-f','compose.apps.yml','config','--quiet'],cwd=ROOT, capture_output=True,text=True, timeout=20)
    print('Docker Compose config:', 'PASS' if result.returncode==0 else 'FAILED')
    if result.returncode: print(result.stderr.strip())
except (OSError, subprocess.TimeoutExpired) as exc:
    print('Docker Compose config: UNAVAILABLE', str(exc))
print('Precheck:', 'PASS' if not missing else f'CHECK REQUIRED ({", ".join(missing)})')
