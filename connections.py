"""What StudyMap is connected to, checked one by one (Settings › About StudyMap).

StudyMap is a desktop app: a window that shows StudyMap's engine, which runs on this computer only (127.0.0.1: no
other computer can open it). Everything else is optional, and each check says what works and what to do if not:
GitHub (Sync: your topics on every computer), PyTorch (running boards), the AI (GitHub Copilot) and the reMarkable.
"""
import platform

import ai
import desktop
import envs
import storage
import sync
import tablet
import version

OK, ACTION, OFF = True, False, None  # works · needs something from you · not set up (optional)


def _row(name: str, icon: str, state: bool | None, text: str) -> dict:
    return {'name': name, 'icon': icon, 'state': state, 'text': text}


def _engine(urls: list[str]) -> dict:
    where = ', '.join(urls) or 'this computer'
    return _row('StudyMap', 'deployed_code', OK, f'Version {version.VERSION}, on {sync.computer()} with Python '
                f'{platform.python_version()}. A desktop app: this window shows StudyMap’s engine, which runs on this '
                f'computer only ({where}). Closing the window stops both.')


def _notes() -> dict:
    folder = storage.DATA
    if not folder.is_dir():
        return _row('Your topics', 'folder', ACTION, f'The notes folder is missing: {folder}')
    try:
        probe = folder / '.studymap-check'
        probe.write_text('ok', encoding='utf-8')
        probe.unlink()
    except OSError as error:
        return _row('Your topics', 'folder', ACTION, f'{folder} can’t be written to: {error}')
    count = len(storage.topics())
    return _row('Your topics', 'folder', OK, f'{count} topic{"s" if count != 1 else ""} in {folder}')


def _github() -> dict:
    found = sync.where()
    if found is None:
        return _row('GitHub (Sync)', 'sync', OFF, 'Off: your notes are not in StudyMap’s folder, so they stay on this '
                    'computer.' if storage.DATA != storage.TOPICS else 'Off: Git is not installed (git-scm.com).')
    root, _ = found
    url = sync._run('remote', 'get-url', 'origin', cwd=root, timeout=10).stdout.strip()
    reached = sync._run('ls-remote', '--exit-code', 'origin', 'HEAD', cwd=root, timeout=25)
    last = f' Last sync: {sync.state["message"]}' if sync.state['ok'] is not None else ''
    if reached.returncode != 0:
        lines = (reached.stderr or '').strip().splitlines()
        return _row('GitHub (Sync)', 'sync', ACTION, f'Can’t reach {url or "GitHub"}: '
                    f'{lines[-1] if lines else "no answer"}. Offline? Or sign in once: gh auth login.{last}')
    waiting = sync.changes(found)
    return _row('GitHub (Sync)', 'sync', OK, f'Connected to {url}. {waiting} change{"s" if waiting != 1 else ""} '
                'here not sent yet.' + last)


def _pytorch(worker_device: str) -> dict:
    env = envs.chosen()
    info = envs.look(env)
    if info.get('error'):
        return _row('PyTorch (running boards)', 'memory', ACTION, f'“{env["name"]}”: {info["error"]}')
    if info.get('missing'):
        return _row('PyTorch (running boards)', 'memory', ACTION, f'“{env["name"]}” needs {", ".join(info["missing"])}:'
                    ' in StudyMap’s folder, run: python install.py')
    torch = next((lib['version'] for lib in info.get('libs', []) if lib['name'].lower() == 'torch'), '?')
    where = f'runs on: {worker_device}' if worker_device else 'starts at the first Run'
    return _row('PyTorch (running boards)', 'memory', OK, f'PyTorch {torch} in “{env["name"]}”; {where}.')


def _ai() -> dict:
    if ai.cli() is None:
        return _row('AI (GitHub Copilot)', 'auto_awesome', OFF, f'Optional. To use Ask AI, install the GitHub Copilot '
                    f'CLI: {ai.INSTALL_HINT}')
    signed = (ai.COPILOT_HOME / 'config.json').exists()
    return _row('AI (GitHub Copilot)', 'auto_awesome', OK if signed else ACTION,
                'Copilot CLI found; signed in on this computer.' if signed else
                'Copilot CLI found. Sign in once: Ask AI on any board.')


def _remarkable() -> dict:
    if tablet.state['connected']:
        how = 'USB cable' if tablet.state['address'] == tablet.USB else 'Wi-Fi'
        return _row('reMarkable', 'stylus_note', OK, f'Tablet connected ({how}): writing shows live.')
    if tablet.configured():
        return _row('reMarkable', 'stylus_note', ACTION, 'Tablet set up, but not reachable now: plug it in or wake it.')
    if desktop.remarkable_app():
        running = desktop.remarkable_running()
        return _row('reMarkable', 'stylus_note', OK if running else OFF, 'reMarkable app installed' +
                    (' and open: new pages come through it.' if running else ' (open it to bring new pages).'))
    return _row('reMarkable', 'stylus_note', OFF, 'Optional: not set up on this computer.')


def check_all(urls: list[str], worker_device: str = '') -> list[dict]:
    """Every check, in the order Settings shows them. A check that fails says so, it never raises."""
    rows = []
    for name, check in (('StudyMap', lambda: _engine(urls)), ('Your topics', _notes), ('GitHub (Sync)', _github),
                        ('PyTorch (running boards)', lambda: _pytorch(worker_device)), ('AI (GitHub Copilot)', _ai),
                        ('reMarkable', _remarkable)):
        try:
            rows.append(check())
        except Exception as error:  # a check must not stop the others
            rows.append(_row(name, 'error', ACTION, f'Could not check: {error}'))
    return rows
