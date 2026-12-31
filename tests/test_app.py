"""The app itself: it starts, shows your topics and a topic's page (as its window would), and says its version."""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import storage
import version

HERE = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=20) as answer:  # nosec B310: the app on this computer
        return answer.read().decode('utf-8', errors='replace')


def test_the_app_starts_and_shows_a_topic(tmp_path, monkeypatch):
    notes = tmp_path / 'notes'
    monkeypatch.setattr(storage, 'DATA', notes)
    notes.mkdir()
    slug = storage.create_topic('7 · Smoke Test Topic', ['Tokenizer', 'Transformer block'])
    storage.new_file_path(slug, 'style.xsl').write_text('<x:script xmlns:x="http://www.w3.org/1999/xhtml"/>')
    storage.new_file_path(slug, 'photo.png').write_bytes(b'\x89PNG\r\n\x1a\n')
    port = free_port()
    env = {**os.environ, 'STUDYMAP_DATA': str(notes), 'STUDYMAP_SYNC': 'off', 'APPDATA': str(tmp_path / 'app'),
           'XDG_CONFIG_HOME': str(tmp_path / 'app'), 'HOME': str(tmp_path / 'home'), 'PYTHONIOENCODING': 'utf-8'}
    env.pop('PYTEST_CURRENT_TEST', None)  # else NiceGUI thinks it is in its own tests, not the real app
    (tmp_path / 'home').mkdir()
    server = subprocess.Popen([sys.executable, str(HERE / 'main.py'), '--server', '--port', str(port)], cwd=HERE,
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                              errors='replace')
    try:
        home = ''
        for _ in range(120):  # up to a minute: the first start compiles a lot
            try:
                home = get(f'http://127.0.0.1:{port}/')
                break
            except OSError:
                if server.poll() is not None:
                    break
                time.sleep(0.5)
        assert home, f'StudyMap did not start:\n{server.stdout.read() if server.poll() is not None else ""}'
        assert 'Smoke Test Topic' in home and 'Topics' in home
        page = get(f'http://127.0.0.1:{port}/t/{slug}')
        assert 'Smoke Test Topic' in page and 'Tokenizer' in page
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/files/{slug}/style.xsl', timeout=10) as answer:  # nosec B310
            assert answer.headers['Content-Security-Policy'].startswith('sandbox')  # anything that could run
            assert answer.headers['Content-Disposition'].startswith('attachment')
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/files/{slug}/photo.png', timeout=10) as answer:  # nosec B310
            assert 'Content-Security-Policy' not in answer.headers  # a picture shows as it is
        rebound = urllib.request.Request(f'http://127.0.0.1:{port}/', headers={'Host': 'attacker.example'})
        try:
            urllib.request.urlopen(rebound, timeout=10)  # nosec B310: the app on this computer
            raise AssertionError('a page under another name (DNS rebinding) must not reach StudyMap')
        except urllib.error.HTTPError as error:
            assert error.code == 400
        refused = urllib.request.Request(f'http://127.0.0.1:{port}/_studymap/show', data=b'', method='POST',
                                         headers={'X-StudyMap': 'wrong'})
        try:
            urllib.request.urlopen(refused, timeout=10)  # nosec B310: the app on this computer
            raise AssertionError('another program without the token must not move StudyMap’s window')
        except urllib.error.HTTPError as error:
            assert error.code == 403
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()


def test_studymap_says_its_version():
    result = subprocess.run([sys.executable, str(HERE / 'main.py'), '--version'], cwd=HERE, capture_output=True,
                            text=True, timeout=120, env={**os.environ, 'STUDYMAP_SYNC': 'off'})
    assert result.stdout.strip().endswith(f'StudyMap {version.VERSION}')


def test_the_changelog_starts_with_this_version():
    """Each version says what changed in it: CHANGELOG.md's newest entry is version.VERSION, with a date."""
    text = (HERE / 'CHANGELOG.md').read_text(encoding='utf-8')
    newest = next(line for line in text.splitlines() if line.startswith('## [') and 'Unreleased' not in line)
    assert newest.startswith(f'## [{version.VERSION}] - 20'), newest
    assert json.dumps(version.VERSION).count('.') == 2  # MAJOR.MINOR.PATCH
