"""Sync with real Git: a bare repository plays GitHub, two clones play two computers."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

import storage
import sync

pytestmark = pytest.mark.skipif(shutil.which('git') is None, reason='needs git')
ME = ['-c', 'user.name=Test', '-c', 'user.email=test@example.com']


def git(cwd: Path, *args: str) -> str:
    result = subprocess.run(['git', *ME, *args], cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setattr(sync, 'state', {'busy': False, 'when': 0.0, 'ok': None, 'message': '', 'waiting': 0,
                                        'update': None})


@pytest.fixture
def computers(tmp_path, monkeypatch):
    """GitHub (a bare repository) with StudyMap and one topic, and two computers that cloned it."""
    github = tmp_path / 'github.git'
    git(tmp_path, 'init', '--quiet', '--bare', '-b', 'main', str(github))
    seed = tmp_path / 'seed'
    (seed / 'topics' / 'vit').mkdir(parents=True)
    (seed / 'app.py').write_text('print("StudyMap")\n')
    (seed / '.gitignore').write_text('topics/.history/\ntopics/.trash/\n')
    (seed / 'topics' / 'vit' / 'part.json').write_text('{"title": "ViT"}\n')
    git(tmp_path, 'init', '--quiet', '-b', 'main', str(seed))
    git(seed, 'add', '-A')
    git(seed, 'commit', '--quiet', '-m', 'StudyMap')
    git(seed, 'push', '--quiet', str(github), 'main')
    clones = {}
    for name in ('windows', 'mac'):
        git(tmp_path, 'clone', '--quiet', str(github), name)
        clones[name] = tmp_path / name
        git(clones[name], 'config', 'user.name', name)
        git(clones[name], 'config', 'user.email', f'{name}@example.com')
    monkeypatch.setattr(storage, 'DATA', clones['windows'] / 'topics')
    monkeypatch.setattr(storage, 'TOPICS', clones['windows'] / 'topics')

    def on(name: str) -> Path:
        monkeypatch.setattr(storage, 'DATA', clones[name] / 'topics')
        monkeypatch.setattr(storage, 'TOPICS', clones[name] / 'topics')  # StudyMap's own topics folder there
        return clones[name] / 'topics'

    return on, github


def title(topics: Path) -> str:
    return json.loads((topics / 'vit' / 'part.json').read_text())['title']


def test_a_topic_changed_on_one_computer_shows_up_on_the_other(computers):
    on, _ = computers
    windows = on('windows')
    (windows / 'vit' / 'part.json').write_text('{"title": "Vision Transformer"}\n')
    (windows / 'detr').mkdir()
    (windows / 'detr' / 'part.json').write_text('{"title": "DETR"}\n')
    (windows / '.history').mkdir()
    (windows / '.history' / 'old.json').write_text('{}')  # stays on this computer
    report = sync.sync()
    assert report['ok'] and 'sent 2 changes' in report['message'] and sync.changes() == 0
    mac = on('mac')
    report = sync.sync()
    assert report['ok'] and report['topics_changed'] and not report['app_updated']
    assert title(mac) == 'Vision Transformer' and (mac / 'detr' / 'part.json').exists()
    assert not (mac / '.history').exists()


def test_a_file_changed_on_both_computers_keeps_this_ones_and_saves_the_other(computers):
    on, _ = computers
    (on('windows') / 'vit' / 'part.json').write_text('{"title": "ViT, from Windows"}\n')
    assert sync.sync()['ok']
    mac = on('mac')
    (mac / 'vit' / 'part.json').write_text('{"title": "ViT, from the Mac"}\n')
    (mac.parent / 'scratch.py').write_text('not committed')  # work in progress survives the merge
    report = sync.sync()
    assert report['ok'] and 'changed on both computers' in report['message']
    assert title(mac) == 'ViT, from the Mac' and (mac.parent / 'scratch.py').read_text() == 'not committed'
    saved = list((mac / '.history' / 'vit').glob('part-from-GitHub-*.json'))
    assert len(saved) == 1 and 'from Windows' in saved[0].read_text()
    assert sync.sync(take_in=True)['message'] == 'Up to date.'
    windows = on('windows')
    assert sync.sync()['ok'] and title(windows) == 'ViT, from the Mac'  # the Mac's version went to GitHub


def test_only_topics_are_sent_while_studymap_code_waits_here(computers):
    on, github = computers
    windows = on('windows')
    repo = windows.parent
    (repo / 'app.py').write_text('print("new, not ready")\n')
    git(repo, 'commit', '--quiet', '-am', 'Work in progress')  # code that is not on GitHub yet
    (repo / 'notes.txt').write_text('typing, not saved')  # and a file not even committed
    (windows / 'vit' / 'part.json').write_text('{"title": "Vision Transformer"}\n')
    report = sync.sync()
    assert report['ok'] and 'sent' in report['message']
    on_github = git(repo, 'show', 'origin/main:app.py')
    assert on_github == 'print("StudyMap")' and 'Vision Transformer' in git(repo, 'show', 'origin/main:topics/vit/part.json')
    assert (repo / 'app.py').read_text() == 'print("new, not ready")\n'  # still here
    assert (repo / 'notes.txt').read_text() == 'typing, not saved'
    assert 'Work in progress' not in git(github.parent, f'--git-dir={github}', 'log', '--format=%s', 'main')


def test_automatic_sends_wait_for_you_when_the_other_computer_sent_something(computers):
    on, _ = computers
    (on('windows') / 'vit' / 'part.json').write_text('{"title": "from Windows"}\n')
    assert sync.sync()['ok']
    mac = on('mac')
    (mac / 'detr').mkdir()
    (mac / 'detr' / 'part.json').write_text('{"title": "DETR"}\n')
    report = sync.sync(take_in=False)  # the automatic one, while a page may be open
    assert 'waiting' in report['message'] and title(mac) == 'ViT' and sync.summary()[0] == 'Changes waiting'
    report = sync.sync()  # the Sync button
    assert report['ok'] and title(mac) == 'from Windows' and sync.state['waiting'] == 0


def test_a_new_studymap_on_github_waits_until_you_update(computers):
    on, _ = computers
    windows = on('windows')
    (windows.parent / 'requirements.txt').write_text('nicegui\n')
    (windows.parent / 'version.py').write_text("VERSION = '1.1.0'\n")
    (windows.parent / 'CHANGELOG.md').write_text('# Changes\n\n## [1.1.0] - 2027-01-02\n\n- Voice notes\n\n'
                                                 '## [1.0.0] - 2026-12-31\n\n- The first version\n')
    git(windows.parent, 'add', '-A')
    git(windows.parent, 'commit', '--quiet', '-m', 'Voice notes')
    git(windows.parent, 'push', '--quiet', 'origin', 'main')
    mac = on('mac')
    report = sync.sync()  # StudyMap's own code changed: it doesn't come in by itself
    assert report['update'] == {'version': '1.1.0', 'changes': ['Voice notes'], 'notes': '- Voice notes'}
    assert not (mac.parent / 'requirements.txt').exists() and sync.summary()[0] == 'Update available'
    report = sync.sync(update_app=True)  # “Update StudyMap”
    assert report['app_updated'] and report['needs_install'] and 'install.py' in report['message']
    assert (mac.parent / 'version.py').exists() and sync.state['update'] is None


def test_offline_keeps_the_changes_here_and_says_so(computers):
    on, _ = computers
    windows = on('windows')
    git(windows.parent, 'remote', 'set-url', 'origin', str(windows.parent.parent / 'nowhere.git'))
    (windows / 'vit' / 'part.json').write_text('{"title": "offline edit"}\n')
    report = sync.sync()
    assert report['ok'] is False and report['message'].startswith('Saved here (1 changes)')
    assert sync.changes() == 0  # committed here, waiting to be sent


def test_notes_outside_a_repository_do_not_sync(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'DATA', tmp_path / 'notes')
    (tmp_path / 'notes').mkdir()
    report = sync.sync()
    assert report['ok'] is False and sync.where() is None


def test_studymap_code_changed_on_both_computers_stops_safely(computers):
    on, _ = computers
    windows = on('windows')
    (windows.parent / 'app.py').write_text('print("Windows version")\n')
    git(windows.parent, 'commit', '--quiet', '-am', 'Code on Windows')
    git(windows.parent, 'push', '--quiet', 'origin', 'main')
    mac = on('mac')
    (mac.parent / 'app.py').write_text('print("Mac version")\n')
    git(mac.parent, 'commit', '--quiet', '-am', 'Code on the Mac')
    (mac / 'vit' / 'part.json').write_text('{"title": "edited on the Mac"}\n')
    report = sync.sync(update_app=True)
    assert report['ok'] is False and 'StudyMap’s own files changed' in report['message']
    assert not (mac.parent / '.git' / 'MERGE_HEAD').exists()  # no half-done merge left behind
    assert (mac.parent / 'app.py').read_text() == 'print("Mac version")\n' and title(mac) == 'edited on the Mac'


def test_a_block_renamed_differently_on_each_computer_keeps_both_and_syncs_on(computers):
    on, _ = computers
    for name, new in (('windows', 'self-attention'), ('mac', 'mha')):
        topics = on(name)
        (topics / 'vit' / 'parts' / 'attention').mkdir(parents=True, exist_ok=True)
        (topics / 'vit' / 'parts' / 'attention' / 'notes.md').write_text('heads\n')
        if name == 'windows':
            assert sync.sync()['ok']
    on('mac')
    assert sync.sync()['ok']  # the Mac has the attention part now too
    for name, new in (('windows', 'self-attention'), ('mac', 'mha')):  # each renames it its own way
        topics = on(name)
        if name == 'windows':
            sync.sync()
        (topics / 'vit' / 'parts' / 'attention').rename(topics / 'vit' / 'parts' / new)
        if name == 'windows':
            assert sync.sync()['ok']
    mac = on('mac')
    report = sync.sync()
    assert report['ok'], report['message']
    assert {path.name for path in (mac / 'vit' / 'parts').iterdir()} == {'self-attention', 'mha'}
    assert not (mac.parent / '.git' / 'MERGE_HEAD').exists() and sync.sync()['ok']


def test_file_names_beyond_english_are_topics_too(computers):
    on, _ = computers
    windows = on('windows')
    (windows / 'vit' / 'files').mkdir()
    (windows / 'vit' / 'files' / 'Ölçüm çay.png').write_bytes(b'\x89PNG')
    assert sync.sync()['ok']
    mac = on('mac')
    report = sync.sync()
    assert report['ok'] and report['update'] is None and report['topics_changed'] and not report['app_updated']
    assert (mac / 'vit' / 'files' / 'Ölçüm çay.png').exists()


def test_a_computer_without_a_git_name_still_merges(computers, monkeypatch, tmp_path):
    on, _ = computers
    (on('windows') / 'vit' / 'part.json').write_text('{"title": "from Windows"}\n')
    assert sync.sync()['ok']
    mac = on('mac')
    git(mac.parent, 'config', '--unset', 'user.email')
    git(mac.parent, 'config', '--unset', 'user.name')
    (tmp_path / 'empty.gitconfig').write_text('')
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', str(tmp_path / 'empty.gitconfig'))  # a computer where Git has no name
    (mac / 'detr').mkdir()
    (mac / 'detr' / 'part.json').write_text('{"title": "DETR"}\n')
    report = sync.sync()  # a real merge: both computers changed something
    assert report['ok'], report['message']
    assert title(mac) == 'from Windows' and 'StudyMap on' in git(mac.parent, 'log', '-1', '--format=%an')


def test_update_waits_while_studymap_files_have_changes_not_committed(computers):
    on, _ = computers
    windows = on('windows')
    (windows.parent / 'app.py').write_text('print("1.1")\n')
    git(windows.parent, 'commit', '--quiet', '-am', 'Version 1.1')
    git(windows.parent, 'push', '--quiet', 'origin', 'main')
    mac = on('mac')
    (mac.parent / 'app.py').write_text('print("trying something")\n')  # not committed
    report = sync.sync(update_app=True)
    assert report['ok'] is False and 'aren’t committed (app.py)' in report['message']
    assert (mac.parent / 'app.py').read_text() == 'print("trying something")\n'


def test_only_studymaps_own_topics_folder_syncs(computers, monkeypatch, tmp_path):
    on, _ = computers
    windows = on('windows')
    elsewhere = windows.parent / 'my-other-notes'  # notes kept in another folder, inside some Git repository
    elsewhere.mkdir()
    monkeypatch.setattr(storage, 'DATA', elsewhere)
    assert sync.where() is None and sync.sync()['ok'] is False
