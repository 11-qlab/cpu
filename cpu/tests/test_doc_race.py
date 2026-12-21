"""The audit must distinguish a race from real drift.

Three times an audit reported a document-count mismatch that was caused by editing the
documents while it ran, not by the documents being wrong. Both need different responses,
so the audit now hashes the documents at start and again at the end.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import verify_claims as V


def test_snapshot_then_no_change_reports_nothing():
    V._snapshot_docs()
    assert V._docs_changed_since_start() == []


def test_a_changed_document_is_detected(tmp_path, monkeypatch):
    """Touching a document between snapshot and check must be reported."""
    fake = tmp_path / 'paper.js'
    fake.write_text('v1')
    monkeypatch.setattr(V, '_doc_paths', lambda: [fake])
    V._snapshot_docs()
    fake.write_text('v2')
    changed = V._docs_changed_since_start()
    assert changed == ['paper.js']
