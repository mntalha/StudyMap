"""Your topics on every computer.

The topics folder is part of the StudyMap repository on GitHub, so every computer with StudyMap has your topics too.
Sync keeps them the same everywhere, with Git:

1. The topics changed here are saved as a commit of the topics folder alone (never anything else of StudyMap).
2. What your other computers sent to GitHub comes here. A file changed on both computers keeps this computer's
   version; the other one is saved in topics/.history, so nothing is lost.
3. This computer's topics go to GitHub, as a commit of the topics folder on top of what GitHub has: StudyMap's own
   code that isn't on GitHub yet stays here.

It runs when the app opens and closes, and from the Sync button. While the app is open, it also sends your changes
every few minutes, but only takes in your other computers' changes when you press Sync (so a page you are working
on never changes under you). When StudyMap's own code changed on GitHub (a new version), Sync waits until you say
“Update StudyMap”: that code runs on this computer, so it never comes in by itself. Git never asks for a password
here: sign in to GitHub once (see the README).
"""
import os
import platform
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import storage

NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)  # no console window pops up (the app has none)
AUTO_EVERY = 300  # seconds between the automatic sends, while the app is open
_lock = threading.Lock()

# what the app shows: the last sync, and whether one runs now; update: a new StudyMap waiting on GitHub
state = {'busy': False, 'when': 0.0, 'ok': None, 'message': 'Not synced yet', 'waiting': 0, 'update': None}


class SyncError(Exception):
    """Sync could not finish; its text says why, in plain words."""


def computer() -> str:
    return {'Darwin': 'Mac', 'Windows': 'Windows', 'Linux': 'Linux'}.get(platform.system(), 'a computer')


def _run(*args: str, cwd: Path, timeout: float = 60, interactive: bool = False, text: bool = True,
         ) -> subprocess.CompletedProcess:
    exe = shutil.which('git')
    if exe is None:
        raise SyncError('Git is not installed on this computer, so your topics can’t sync. Install it from '
                        'git-scm.com (on a Mac: xcode-select --install), then open StudyMap again.')
    environment = {**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'GIT_EDITOR': 'true'}
    if not interactive:
        environment['GCM_INTERACTIVE'] = 'never'  # Git Credential Manager: no sign-in window in the background
    try:  # core.quotePath=false: file names come as they are (Ölçüm.png), not quoted ("\303\226l…")
        return subprocess.run([exe, '-c', 'core.quotePath=false', *args], cwd=cwd, capture_output=True,
                              timeout=timeout, env=environment, creationflags=NO_WINDOW,
                              **({'text': True, 'encoding': 'utf-8', 'errors': 'replace'} if text else {}))
    except subprocess.TimeoutExpired as error:
        raise SyncError(f'Git took too long ({args[0]}). Is this computer online?') from error


def _git(*args: str, cwd: Path, **options) -> str:
    result = _run(*args, cwd=cwd, **options)
    if result.returncode != 0:
        lines = (result.stderr or result.stdout or '').strip().splitlines()
        raise SyncError(lines[-1] if lines else f'git {args[0]} failed')
    return result.stdout.strip()


def where() -> tuple[Path, str] | None:
    """(the repository's folder, the topics folder in it, like 'topics'), or None when there is nothing to sync: only
    StudyMap's own topics folder syncs (notes you keep in another folder stay on this computer, even when that folder
    is in some other Git repository), and only when StudyMap's folder is a Git repository (a clone)."""
    folder = storage.DATA
    if not folder.is_dir() or shutil.which('git') is None:
        return None
    try:
        if folder.resolve() != storage.TOPICS.resolve():
            return None
        result = _run('rev-parse', '--show-toplevel', cwd=folder, timeout=15)
    except (SyncError, OSError):
        return None
    if result.returncode != 0:
        return None
    root = Path(result.stdout.strip()).resolve()
    try:
        rel = folder.resolve().relative_to(root).as_posix()
    except ValueError:
        return None
    return (root, rel) if rel != '.' else None


def _inside(path: str, rel: str) -> bool:
    return not rel or path == rel or path.startswith(rel + '/')


def _identity(root: Path) -> list[str]:
    """A name for the commits, when this computer has none set for Git (install.py sets one)."""
    if _run('config', 'user.email', cwd=root, timeout=10).stdout.strip():
        return []
    return ['-c', f'user.name=StudyMap on {computer()}', '-c', 'user.email=studymap@localhost']


def _upstream(root: Path) -> tuple[str, str]:
    """('origin', 'main'): where this branch syncs with on GitHub."""
    if not _run('symbolic-ref', '--quiet', 'HEAD', cwd=root, timeout=10).stdout.strip():
        raise SyncError('StudyMap’s folder is not on a branch right now (Git: detached HEAD), so it can’t sync.')
    tracked = _run('rev-parse', '--abbrev-ref', '--symbolic-full-name', '@{u}', cwd=root, timeout=10)
    if tracked.returncode == 0 and '/' in tracked.stdout.strip():
        remote, branch = tracked.stdout.strip().split('/', 1)
        return remote, branch
    if _run('remote', 'get-url', 'origin', cwd=root, timeout=10).returncode != 0:
        raise SyncError('StudyMap’s folder is not connected to GitHub (no “origin”), so your topics stay here.')
    return 'origin', _git('symbolic-ref', '--short', 'HEAD', cwd=root, timeout=10)


def changes(rel_root: tuple[Path, str] | None = None) -> int:
    """How many files in your topics changed here since the last sync."""
    found = rel_root or where()
    if found is None:
        return 0
    root, rel = found
    return len(_git('status', '--porcelain', '--', rel or '.', cwd=root, timeout=20).splitlines())


def _save_here(root: Path, rel: str) -> int:
    """Commit the topics changed here (the topics folder only). Returns how many files changed."""
    count = changes((root, rel))
    if count:
        spec = rel or '.'
        _git('add', '-A', '--', spec, cwd=root)
        _git(*_identity(root), 'commit', '--quiet', '-m', f'Topics: changes from {computer()}', '--only', '--', spec,
             cwd=root)
    return count


def _keep_this_computers(root: Path, rel: str, path: str) -> str:
    """A file changed on both computers: keep this computer's version, save GitHub's in topics/.history."""
    stages = {}
    for line in _git('ls-files', '-u', '--', path, cwd=root).splitlines():
        info, _ = line.split('\t', 1)
        _, sha, stage = info.split()
        stages[stage] = sha
    if '3' in stages:
        inner = Path(path).relative_to(rel) if rel else Path(path)
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
        copy = storage.DATA / '.history' / inner.parent / f'{inner.stem}-from-GitHub-{stamp}{inner.suffix}'
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(_run('cat-file', 'blob', stages['3'], cwd=root, text=False).stdout)
    if '2' in stages:  # this computer has it: keep it
        _git('checkout', '--ours', '--', path, cwd=root)
        _git('add', '--', path, cwd=root)
    elif '3' in stages:  # removed here, but changed on the other computer: keep that, so nothing is lost
        _git('checkout', '--theirs', '--', path, cwd=root)
        _git('add', '--', path, cwd=root)
    else:  # gone on both (like a block renamed differently on each computer): both new names stay
        _git('rm', '--quiet', '--force', '--ignore-unmatch', '--', path, cwd=root)
    return path


def _after_autostash(root: Path, rel: str) -> None:
    """Changes not yet committed here were set aside during the merge and put back after it. If putting one back
    clashed: a topic keeps this computer's newest version; one of StudyMap's own files goes back to GitHub's, and
    the change made here stays in Git's stash (git stash list)."""
    unmerged = sorted({line.split('\t', 1)[1] for line in _git('ls-files', '-u', cwd=root).splitlines()})
    if not unmerged:
        return
    code = [path for path in unmerged if not _inside(path, rel)]
    for path in unmerged:
        _git('checkout', '--ours' if path in code else '--theirs', '--', path, cwd=root)  # theirs: the set-aside one
        _git('reset', '--quiet', '--', path, cwd=root)
    if code:
        raise SyncError(f'Your changes to {", ".join(code)} (not committed) clash with GitHub’s: that file is now as '
                        'on GitHub, and your change is kept in Git’s stash (git stash list).')
    _run('stash', 'drop', '--quiet', cwd=root)  # all put back


def _take_in(root: Path, rel: str, upstream: str) -> dict:
    """Merge what GitHub has. Returns {'files': changed paths, 'kept': files changed on both computers}."""
    _save_here(root, rel)  # what changed here a moment ago is committed too, not set aside
    before = _git('rev-parse', 'HEAD', cwd=root)
    merged = _run(*_identity(root), 'merge', '--no-edit', '--autostash', upstream, cwd=root)
    kept = []
    if merged.returncode != 0:
        conflicted = _git('diff', '--name-only', '--diff-filter=U', cwd=root).splitlines()
        if not conflicted or any(not _inside(path, rel) for path in conflicted):
            if (root / '.git' / 'MERGE_HEAD').exists():
                _run('merge', '--abort', cwd=root)
            lines = (merged.stderr or merged.stdout).strip().splitlines()
            raise SyncError('StudyMap’s own files changed here and on GitHub, so your topics couldn’t be brought in '
                            f'({lines[-1] if lines else "git merge failed"}). Your topics are saved here.')
        try:
            kept = [_keep_this_computers(root, rel, path) for path in conflicted]
            _git(*_identity(root), 'commit', '--quiet', '--no-edit', cwd=root)
        except SyncError:
            if (root / '.git' / 'MERGE_HEAD').exists():
                _run('merge', '--abort', cwd=root)  # never leave a half-done merge behind: the next sync tries again
            raise
    _after_autostash(root, rel)
    return {'files': _git('diff', '--name-only', before, 'HEAD', cwd=root).splitlines(), 'kept': kept}


def _send(root: Path, rel: str, remote: str, branch: str, upstream: str) -> bool:
    """Send this computer's topics to GitHub. Returns whether anything was sent."""
    def tree(ref: str) -> str:
        found = _run('rev-parse', f'{ref}:{rel}' if rel else f'{ref}^{{tree}}', cwd=root, timeout=15)
        return found.stdout.strip() if found.returncode == 0 else ''

    if tree('HEAD') == tree(upstream):
        return False
    ahead = _git('diff', '--name-only', upstream, 'HEAD', cwd=root).splitlines()
    if all(_inside(path, rel) for path in ahead):  # only topics are new here: send them as they are
        _push(root, remote, f'HEAD:refs/heads/{branch}')
        return True
    # StudyMap's own code changed here too, but isn't on GitHub yet: send only the topics, on top of GitHub's
    index = root / '.git' / 'studymap-sync-index'
    env = {**os.environ, 'GIT_INDEX_FILE': str(index)}
    try:
        for args in (('read-tree', upstream), ('rm', '-r', '--cached', '-f', '--quiet', '--ignore-unmatch', '--', rel),
                     ('read-tree', f'--prefix={rel}/', f'HEAD:{rel}')):
            result = subprocess.run([shutil.which('git'), *args], cwd=root, capture_output=True, text=True, env=env,
                                    creationflags=NO_WINDOW, timeout=60)
            if result.returncode != 0:
                raise SyncError(result.stderr.strip() or f'git {args[0]} failed')
        built = subprocess.run([shutil.which('git'), 'write-tree'], cwd=root, capture_output=True, text=True,
                               env=env, creationflags=NO_WINDOW, timeout=60).stdout.strip()
    finally:
        index.unlink(missing_ok=True)
    commit = _git(*_identity(root), 'commit-tree', built, '-p', upstream, '-m', f'Topics: changes from {computer()}',
                  cwd=root)
    _push(root, remote, f'{commit}:refs/heads/{branch}')
    _git(*_identity(root), 'merge', '--quiet', '--no-edit', '--autostash', commit, cwd=root)
    _after_autostash(root, rel)
    return True


class _Rejected(SyncError):
    """GitHub has something newer than what this computer just fetched (another computer sent at the same time)."""


def _push(root: Path, remote: str, refspec: str) -> None:
    result = _run('push', '--quiet', remote, refspec, cwd=root, timeout=90)
    if result.returncode != 0:
        text = (result.stderr or result.stdout or '').strip()
        if 'rejected' in text or 'fetch first' in text or 'non-fast-forward' in text:
            raise _Rejected('GitHub changed while syncing.')
        lines = text.splitlines()
        raise SyncError(f'Sending to GitHub failed: {lines[-1] if lines else "git push failed"}')


def sync(take_in: bool = True, interactive: bool = False, update_app: bool = False) -> dict:
    """Sync your topics with GitHub. take_in: also bring in what your other computers sent (else, when they sent
    something, nothing goes out either: press Sync). update_app: also bring in a new StudyMap (its own code changed on
    GitHub): only when you say so, since StudyMap's code runs on this computer. Returns {'ok', 'message',
    'topics_changed', 'app_updated', 'needs_install', 'update'} and keeps it in `state`."""
    if not _lock.acquire(blocking=False):
        return {'ok': None, 'message': 'Syncing already…', 'topics_changed': False, 'app_updated': False,
                'needs_install': False, 'update': None}
    state['busy'] = True
    report = {'ok': True, 'message': '', 'topics_changed': False, 'app_updated': False, 'needs_install': False,
              'update': None}
    try:
        try:
            report.update(_sync(take_in, interactive, update_app))
        except _Rejected:  # another computer sent at the same moment: once more, with its changes
            report.update(_sync(take_in, interactive, update_app))
    except SyncError as error:
        report.update(ok=False, message=str(error))
    finally:
        state.update(busy=False, when=time.time(), ok=report['ok'], message=report['message'])
        _lock.release()
    return report


def _new_version(root: Path, upstream: str) -> dict:
    """What a new StudyMap on GitHub brings: {'version', 'changes' (commit titles), 'notes' (its CHANGELOG part)}."""
    shown = _run('show', f'{upstream}:version.py', cwd=root, timeout=15).stdout
    found = re.search(r"VERSION\s*=\s*'([^']+)'", shown)
    new = found.group(1) if found else ''
    changes = [line for line in _git('log', '--format=%s', f'HEAD..{upstream}', cwd=root).splitlines()
               if not line.startswith('Topics: ')][:20]
    log = _run('show', f'{upstream}:CHANGELOG.md', cwd=root, timeout=15).stdout
    part = re.search(rf'^## \[{re.escape(new)}\][^\n]*\n(.*?)(?=^## \[|^\[[^\]]+\]: |\Z)', log, re.S | re.M) \
        if new else None
    return {'version': new, 'changes': changes, 'notes': part.group(1).strip() if part else ''}


def _sync(take_in: bool, interactive: bool, update_app: bool) -> dict:
    found = where()
    if found is None:
        raise SyncError('Your notes are not in StudyMap’s folder, so they don’t sync (Settings › Notes folder).'
                        if shutil.which('git') else 'Git is not installed on this computer, so your topics can’t '
                        'sync. Install it from git-scm.com (on a Mac: xcode-select --install).')
    root, rel = found
    remote, branch = _upstream(root)
    upstream = f'{remote}/{branch}'
    saved = _save_here(root, rel)
    fetched = _run('fetch', '--quiet', remote, branch, cwd=root, timeout=45, interactive=interactive)
    if fetched.returncode != 0:
        detail = (fetched.stderr or '').strip().splitlines()
        offline = any(word in ' '.join(detail).lower() for word in ('could not resolve', 'unable to access',
                                                                     'timed out', 'network'))
        state['waiting'] = 0
        raise SyncError((f'Saved here ({saved} changes). ' if saved else '') + (
            'GitHub can’t be reached (offline?). Sync sends them later.' if offline else
            f'GitHub said: {detail[-1] if detail else "no"}. Sign in to GitHub once (see the README).'))
    incoming = int(_git('rev-list', '--count', f'HEAD..{upstream}', cwd=root))
    report = {'topics_changed': False, 'app_updated': False, 'needs_install': False, 'update': None}
    if incoming and not update_app:
        coming = _git('diff', '--name-only', f'HEAD...{upstream}', cwd=root).splitlines()
        if any(not _inside(path, rel) for path in coming):  # StudyMap's own code changed: only when you say so
            state['waiting'] = incoming
            state['update'] = _new_version(root, upstream)
            new = state['update']['version']
            return {**report, 'update': state['update'], 'message': (f'StudyMap {new}' if new else 'A new StudyMap')
                    + ' is on GitHub: press Sync to see what changed, and update (your topics come with it).'}
    if incoming and not take_in:
        state['waiting'] = incoming
        return {**report, 'message': 'Changes from your other computer are waiting: press Sync to bring them in.'}
    state['update'] = None
    kept: list[str] = []
    if incoming and update_app:
        edited = [line[3:] for line in _run('status', '--porcelain', '--untracked-files=no', '--', '.',
                                            f':(exclude){rel}', cwd=root).stdout.splitlines() if line.strip()]
        if edited:
            raise SyncError(f'StudyMap’s own files have changes here that aren’t committed ({", ".join(edited[:4])}'
                            f'{"…" if len(edited) > 4 else ""}): commit or undo them, then update.')
    if incoming:
        merged = _take_in(root, rel, upstream)
        kept = merged['kept']
        report['topics_changed'] = any(_inside(path, rel) for path in merged['files'])
        report['app_updated'] = any(not _inside(path, rel) for path in merged['files'])
        report['needs_install'] = 'requirements.txt' in merged['files']
    state['waiting'] = 0
    sent = _send(root, rel, remote, branch, upstream)
    parts = []
    if incoming:
        parts.append('brought in your other computer’s changes')
    if sent:
        parts.append(f'sent {saved} change{"s" if saved != 1 else ""} to GitHub' if saved else 'sent your topics')
    message = ('Synced: ' + ' and '.join(parts) + '.') if parts else 'Up to date.'
    if kept:
        message += (f' {len(kept)} file{"s" if len(kept) != 1 else ""} changed on both computers: this computer’s '
                    'version is kept, the other one is in topics/.history.')
    if report['app_updated']:
        message += (' StudyMap itself was updated: run “python3 install.py” in its folder, then open it again.'
                    if report['needs_install'] else ' StudyMap itself was updated: quit and open it again.')
    return {**report, 'message': message}


def summary() -> tuple[str, str]:
    """(a few words for the Sync button, its tone: 'ok', 'busy', 'warn' or 'off')."""
    if state['busy']:
        return 'Syncing…', 'busy'
    if state['update']:
        return 'Update available', 'warn'
    if state['ok'] is None:
        return 'Sync', 'off' if where() is None else 'ok'
    if state['waiting']:
        return 'Changes waiting', 'warn'
    if not state['ok']:
        return 'Not synced', 'warn'
    seconds = time.time() - state['when']
    return ('Synced just now' if seconds < 60 else f'Synced {int(seconds // 60)} min ago' if seconds < 3600 else
            'Synced'), 'ok'
