import connections
import storage


def test_every_connection_is_checked_and_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'DATA', tmp_path / 'notes')  # not in a Git repository: Sync is off
    (tmp_path / 'notes').mkdir()
    storage.create_topic('Transformer', [])
    rows = {row['name']: row for row in connections.check_all(['http://127.0.0.1:8080'])}
    assert list(rows) == ['StudyMap', 'Your topics', 'GitHub (Sync)', 'PyTorch (running boards)',
                          'AI (GitHub Copilot)', 'reMarkable']
    assert rows['StudyMap']['state'] is True and '127.0.0.1:8080' in rows['StudyMap']['text']
    assert rows['Your topics']['state'] is True and rows['Your topics']['text'].startswith('1 topic in')
    assert rows['GitHub (Sync)']['state'] is None and 'Off' in rows['GitHub (Sync)']['text']
    assert all(row['text'] for row in rows.values())
