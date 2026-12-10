"""DataFlow AI: safe retraining decision controller.

Reads an existing monitoring snapshot and decides whether to run an experiment.
It NEVER promotes or overwrites the approved model.

Examples (from D:\\DataFlow-AI):
  .\\.venv\\Scripts\\python.exe .\\src\\training\\retraining_controller.py --status
  .\\.venv\\Scripts\\python.exe .\\src\\training\\retraining_controller.py --execute
  .\\.venv\\Scripts\\python.exe .\\src\\training\\retraining_controller.py --force-experiment

The --execute mode requires genuinely live monitoring data and a threshold breach;
historical replay snapshots are never treated as evidence of current drift.
The --force-experiment mode explicitly runs the training/logging workflow for
practice without declaring model drift or automatically deploying anything.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
import math
import sqlite3
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MONITOR_DB = PROJECT_ROOT / 'data' / 'streaming' / 'performance_monitor.db'
REPORT_FILE = PROJECT_ROOT / 'artifacts' / 'retraining_candidate_v2.json'
DECISION_DB = PROJECT_ROOT / 'data' / 'streaming' / 'retraining_decisions.db'
TRAIN_SCRIPT = PROJECT_ROOT / 'src' / 'training' / 'retrain_model.py'
LOG_SCRIPT = PROJECT_ROOT / 'src' / 'training' / 'log_retraining.py'
MODEL_PYTHON = PROJECT_ROOT / '.venv-model' / 'Scripts' / 'python.exe'
LOG_PYTHON = PROJECT_ROOT / '.venv' / 'Scripts' / 'python.exe'

# Conservative *illustrative* trigger thresholds, not tuned to production.
MAE_TRIGGER_MW = 150.0
MIN_EVALUATED = 100
MAX_SNAPSHOT_AGE_MINUTES = 120
MIN_IMPROVEMENT_PCT = 2.0


@dataclass(frozen=True)
class Decision:
    should_train: bool
    reason: str
    metrics: dict[str, Any]


def parse_timestamp(value: str) -> datetime:
    value = value.replace('Z', '+00:00')
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError('Monitoring timestamp must include UTC offset')
    return stamp.astimezone(timezone.utc)


def read_latest_monitor(db_path: Path) -> dict[str, Any] | None:
    if not db_path.is_file():
        return None
    with closing(sqlite3.connect(db_path)) as db:
        try:
            row = db.execute(
                'SELECT details_json FROM snapshots ORDER BY id DESC LIMIT 1'
            ).fetchone()
        except sqlite3.OperationalError as exc:
            raise ValueError('Monitoring database has no expected snapshots table') from exc
    if row is None:
        return None
    snapshot = json.loads(row[0])
    if not isinstance(snapshot, dict):
        raise ValueError('Snapshot JSON must be an object')
    return snapshot


def decide(snapshot: dict[str, Any] | None,
           now: datetime | None = None) -> Decision:
    if snapshot is None:
        return Decision(False, 'NO_MONITORING_SNAPSHOT', {})
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError('Current time must be timezone-aware')

    try:
        timestamp = parse_timestamp(str(snapshot['timestamp_utc']))
        evaluated = int(snapshot['evaluated'])
        mae = float(snapshot['mae_mw'])
        mode = str(snapshot.get('evaluation_mode', '')).strip().lower()
    except (KeyError, TypeError, ValueError) as exc:
        return Decision(False, f'INVALID_MONITORING_DATA: {exc}', snapshot)

    # Historical replay is not live operational drift monitoring.
    if mode != 'live':
        return Decision(False, f'NON_LIVE_EVALUATION_MODE: {mode or "missing"}', snapshot)
    age = now - timestamp
    if age < timedelta(minutes=-5) or age > timedelta(minutes=MAX_SNAPSHOT_AGE_MINUTES):
        return Decision(False, 'STALE_OR_FUTURE_MONITORING_SNAPSHOT', snapshot)
    if evaluated < MIN_EVALUATED:
        return Decision(False, 'INSUFFICIENT_EVALUATED_FORECASTS', snapshot)
    if not math.isfinite(mae) or mae < 0:
        return Decision(False, 'INVALID_MAE_VALUE', snapshot)
    if mae <= MAE_TRIGGER_MW:
        return Decision(False, 'MAE_WITHIN_CONFIGURED_THRESHOLD', snapshot)

    # Data completeness checks are prerequisites; more safeguards (sustained
    # errors and drift attribution) should be added before production automation.
    for flag in snapshot.get('flags', []):
        if flag in {'INSUFFICIENT_EVALUATION_DATA', 'INVALID_DATA', 'WEATHER_UNAVAILABLE'}:
            return Decision(False, 'DATA_QUALITY_FLAG_PRESENT', snapshot)
    return Decision(True, 'MAE_THRESHOLD_BREACHED_IN_LIVE_SNAPSHOT', snapshot)


def assess_candidate(report_path: Path = REPORT_FILE) -> dict[str, Any]:
    if not report_path.is_file():
        return {'available': False, 'eligible_for_review': False,
                'reason': 'CANDIDATE_REPORT_NOT_FOUND'}
    with report_path.open(encoding='utf-8') as handle:
        report = json.load(handle)
    try:
        base_mae = float(report['original_validation_mae_mw'])
        new_mae = float(report['candidate_validation_mae_mw'])
        base_rmse = float(report['original_validation_rmse_mw'])
        new_rmse = float(report['candidate_validation_rmse_mw'])
        improvement = (base_mae - new_mae) / base_mae * 100
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError(f'Invalid candidate report: {exc}') from exc
    if not all(map(math.isfinite, (base_mae, new_mae, base_rmse, new_rmse))):
        raise ValueError('Candidate report contains non-finite metrics')
    if min(base_mae, base_rmse) <= 0 or min(new_mae, new_rmse) < 0:
        raise ValueError('Candidate report contains invalid metric values')
    eligible = improvement >= MIN_IMPROVEMENT_PCT and new_rmse <= base_rmse
    return {'available': True,
            'eligible_for_review': eligible,
            'reason': 'ELIGIBLE_FOR_MANUAL_REVIEW' if eligible else 'BELOW_PROMOTION_GATE',
            'improvement_pct': round(improvement, 4),
            'baseline_mae_mw': base_mae,
            'candidate_mae_mw': new_mae,
            'baseline_rmse_mw': base_rmse,
            'candidate_rmse_mw': new_rmse}


def store_decision(result: dict[str, Any], destination: Path = DECISION_DB) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(destination, timeout=30)) as db:
        db.execute('''CREATE TABLE IF NOT EXISTS decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at_utc TEXT NOT NULL,
            action TEXT NOT NULL,
            reason TEXT NOT NULL,
            details_json TEXT NOT NULL
        )''')
        db.execute('''INSERT INTO decisions
            (created_at_utc, action, reason, details_json)
            VALUES (?, ?, ?, ?)''', (
            datetime.now(timezone.utc).isoformat(),
            str(result['action']), str(result['reason']),
            json.dumps(result, sort_keys=True, default=str)
        ))
        db.commit()


def execute_scripts() -> None:
    for interpreter, script in ((MODEL_PYTHON, TRAIN_SCRIPT), (LOG_PYTHON, LOG_SCRIPT)):
        if not interpreter.is_file():
            raise FileNotFoundError(f'Interpreter does not exist: {interpreter}')
        if not script.is_file():
            raise FileNotFoundError(f'Required script does not exist: {script}')
    for interpreter, script in ((MODEL_PYTHON, TRAIN_SCRIPT), (LOG_PYTHON, LOG_SCRIPT)):
        print(f'\nRunning {script.name} ...', flush=True)
        subprocess.run([str(interpreter), str(script)], cwd=PROJECT_ROOT, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Safe retraining workflow controller')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--status', action='store_true', help='Default: evaluate decision only')
    modes.add_argument('--execute', action='store_true', help='Run only for live threshold breach')
    modes.add_argument('--force-experiment', action='store_true',
                       help='Explicitly run a historical experiment; never deploy')
    args = parser.parse_args(argv)

    try:
        snapshot = read_latest_monitor(MONITOR_DB)
        decision = decide(snapshot)
        before = assess_candidate()
        print('\n========== DATAFLOW RETRAINING CONTROLLER ==========')
        print('Monitoring decision:', decision.reason)
        print('Retraining recommended:', decision.should_train)
        if before['available']:
            print('Current candidate improvement:', f"{before['improvement_pct']:.2f}%")
            print('Candidate eligible for manual review:', before['eligible_for_review'])

        mode = ('force-experiment' if args.force_experiment else
                'execute' if args.execute else 'status')
        if mode == 'status':
            action, reason = 'NO_TRAINING', 'STATUS_ONLY'
        elif mode == 'execute' and not decision.should_train:
            action, reason = 'SKIPPED', decision.reason
        else:
            execute_scripts()
            after = assess_candidate()
            print('\n========== CANDIDATE GATE ==========')
            print('Candidate MAE improvement:', f"{after['improvement_pct']:.2f}%")
            print('Eligible for manual review:', after['eligible_for_review'])
            print('Automated model promotion: DISABLED')
            action, reason = 'EXPERIMENT_COMPLETED', after['reason']

        outcome = {
            'mode': mode, 'action': action, 'reason': reason,
            'monitor_decision': decision.reason,
            'promotion_performed': False,
        }
        store_decision(outcome)
        print('\nAction:', action)
        print('Reason:', reason)
        print('Approved baseline model: UNCHANGED')
        print('Decision database:', DECISION_DB)
        return 0
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
