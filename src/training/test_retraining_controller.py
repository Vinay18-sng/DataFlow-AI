"""Run: python -m unittest -v test_retraining_controller.py"""
import json
from contextlib import closing
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from retraining_controller import (decide, read_latest_monitor, assess_candidate,
                                   store_decision)


class RetrainingControllerTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.snapshot = {
            'timestamp_utc': self.now.isoformat(),
            'evaluation_mode': 'live',
            'evaluated': 250,
            'mae_mw': 170.0,
            'flags': [],
        }

    def test_live_high_error_can_trigger(self):
        self.assertTrue(decide(self.snapshot, self.now).should_train)

    def test_historical_replay_does_not_trigger(self):
        self.snapshot['evaluation_mode'] = 'historical_replay'
        self.assertFalse(decide(self.snapshot, self.now).should_train)

    def test_healthy_error_does_not_trigger(self):
        self.snapshot['mae_mw'] = 60.0
        self.assertFalse(decide(self.snapshot, self.now).should_train)

    def test_stale_data_does_not_trigger(self):
        self.snapshot['timestamp_utc'] = (self.now - timedelta(days=1)).isoformat()
        self.assertFalse(decide(self.snapshot, self.now).should_train)

    def test_insufficient_observations_does_not_trigger(self):
        self.snapshot['evaluated'] = 50
        self.assertFalse(decide(self.snapshot, self.now).should_train)

    def test_error_flag_does_not_trigger(self):
        self.snapshot['flags'] = ['INVALID_DATA']
        self.assertFalse(decide(self.snapshot, self.now).should_train)

    def test_reject_candidate_below_two_percent(self):
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / 'report.json'
            report.write_text(json.dumps({
                'original_validation_mae_mw': 59.08,
                'candidate_validation_mae_mw': 58.03,
                'original_validation_rmse_mw': 80.09,
                'candidate_validation_rmse_mw': 79.18
            }), encoding='utf-8')
            result = assess_candidate(report)
            self.assertFalse(result['eligible_for_review'])
            self.assertAlmostEqual(result['improvement_pct'], 1.7773, places=3)

    def test_decision_store_and_monitor_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / 'decisions.db'
            store_decision({'action': 'SKIPPED', 'reason': 'TEST'}, destination)
            with closing(sqlite3.connect(destination)) as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM decisions').fetchone()[0], 1)
            source = Path(folder) / 'monitor.db'
            with closing(sqlite3.connect(source)) as db:
                db.execute('CREATE TABLE snapshots (id INTEGER PRIMARY KEY, details_json TEXT)')
                db.execute('INSERT INTO snapshots (details_json) VALUES (?)', (json.dumps(self.snapshot),))
                db.commit()
            self.assertEqual(read_latest_monitor(source)['evaluated'], 250)


if __name__ == '__main__':
    unittest.main()
