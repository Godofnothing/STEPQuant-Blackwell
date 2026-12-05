"""A fresh --no-checkout clone is not a user-modified working tree."""
import json
import subprocess

import pytest
from stepquant.evaluation import upstream


def test_fresh_checkout_then_reject_edits(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir()
    def git(*args):
        return subprocess.check_output(['git', '-C', str(source), *args], text=True).strip()
    git('init')
    git('config', 'user.email', 'test@example.invalid')
    git('config', 'user.name', 'Test')
    (source / 'file.txt').write_text('pinned\n')
    git('add', '.')
    git('commit', '-m', 'initial')
    revision = git('rev-parse', 'HEAD')
    lock = tmp_path / 'lock.json'
    lock.write_text(json.dumps({'test': dict(url=source.as_uri(), revision=revision)}))
    monkeypatch.setattr(upstream, 'LOCK', lock)
    target = upstream.checkout('test', tmp_path / 'upstream')
    assert (target / 'file.txt').read_text() == 'pinned\n'
    assert upstream.checkout('test', tmp_path / 'upstream') == target
    (target / 'file.txt').write_text('local edit\n')
    with pytest.raises(ValueError, match='local tracked changes'):
        upstream.checkout('test', tmp_path / 'upstream')
