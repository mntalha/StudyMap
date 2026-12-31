"""StudyMap as a desktop app: its own window and icon, and the things it does on this computer
(open Chrome, copy to the clipboard, show a folder, pick a folder, add shortcuts)."""
import importlib.util
import os
import shutil
import socket
import subprocess
import sys
import webbrowser
from multiprocessing import current_process
from pathlib import Path

import storage

HERE = Path(__file__).parent
ICON = HERE / 'static' / 'icon.ico'
LOG = storage.APP_FOLDER / 'studymap.log'
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)  # no console window pops up
FILES_APP = 'Finder' if sys.platform == 'darwin' else 'File Explorer'  # where “Show in …” opens a folder


def can_open_window() -> bool:
    """Whether StudyMap can open its own window (it needs pywebview)."""
    return importlib.util.find_spec('webview') is not None


def log_to_file() -> None:
    """Opened from its icon, the app has no console: what it prints goes to a log file instead."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    if current_process().name == 'MainProcess':
        LOG.parent.mkdir(parents=True, exist_ok=True)
        stream = open(LOG, 'w', encoding='utf-8', buffering=1)  # only the last run
    else:  # the window's own process
        stream = open(os.devnull, 'w', encoding='utf-8')
    sys.stdout = sys.stdout or stream
    sys.stderr = sys.stderr or stream


def port_free(host: str, port: int) -> bool:
    with socket.socket() as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def wake_running_app(instance: Path) -> bool:
    """Whether a StudyMap is open already (instance: its address, written when it started). If so, its window is
    asked to come to the front, so StudyMap isn't opened twice (two would save over each other's changes)."""
    import json
    import urllib.request
    try:
        info = json.loads(instance.read_text(encoding='utf-8'))
        url = str(info['url'])
        if not url.startswith('http://127.0.0.1:'):  # only ever this computer
            return False
        request = urllib.request.Request(url.rstrip('/') + '/_studymap/show', data=b'', method='POST',
                                         headers={'X-StudyMap': str(info['token'])})
        # only ever http://127.0.0.1 (checked above)
        with urllib.request.urlopen(request, timeout=3) as answer:  # nosec B310
            return json.loads(answer.read()).get('app') == 'StudyMap'
    except (OSError, ValueError, KeyError, TypeError):
        return False


def chrome() -> str | None:
    """Google Chrome, if it is installed."""
    if os.name == 'nt':
        import winreg
        for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                path = winreg.QueryValue(root, r'SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\chrome.exe')
            except OSError:
                continue
            if path and Path(path).exists():
                return path
    mac = Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
    return str(mac) if mac.exists() else shutil.which('google-chrome') or shutil.which('chrome')


def open_in_chrome(url: str) -> None:
    """Open a web page in Chrome (or, without Chrome, in the default browser)."""
    path = chrome()
    if path:
        subprocess.Popen([path, url])
    else:
        webbrowser.open(url)


def copy_text(text: str) -> None:
    """Put text on this computer's clipboard."""
    command = ['clip'] if os.name == 'nt' else ['pbcopy'] if sys.platform == 'darwin' else None
    if command:
        subprocess.run(command, input=text, text=True, creationflags=NO_WINDOW, check=False)


def show_folder(folder: Path) -> None:
    """Open a folder in File Explorer (Finder on a Mac)."""
    folder.mkdir(parents=True, exist_ok=True)
    if os.name == 'nt':
        os.startfile(folder)
    else:
        subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(folder)])


def has_window() -> bool:
    """Whether StudyMap runs in its own window (not in a browser)."""
    from nicegui import app
    return app.native.main_window is not None


def remarkable_app() -> Path | None:
    """The reMarkable app on this computer, if it is installed."""
    places = [Path(os.environ[name]) / 'reMarkable' / 'reMarkable.exe'
              for name in ('ProgramFiles', 'ProgramFiles(x86)') if os.environ.get(name)]
    if os.environ.get('LOCALAPPDATA'):
        places.append(Path(os.environ['LOCALAPPDATA']) / 'Programs' / 'reMarkable' / 'reMarkable.exe')
    places.append(Path('/Applications/reMarkable.app'))
    return next((place for place in places if place.exists()), None)


def remarkable_running() -> bool:
    """Whether the reMarkable app is open (it brings new pages from the reMarkable cloud only then)."""
    if remarkable_app() is None:
        return False
    if os.name == 'nt':
        result = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq reMarkable.exe', '/NH', '/FO', 'CSV'],
                                capture_output=True, text=True, creationflags=NO_WINDOW, check=False)
        return '"remarkable.exe"' in result.stdout.lower()
    return subprocess.run(['pgrep', '-x', 'reMarkable'], capture_output=True, check=False).returncode == 0


def open_remarkable() -> bool:
    """Open the reMarkable app. False if it isn't installed."""
    program = remarkable_app()
    if program is None:
        return False
    if os.name == 'nt':
        os.startfile(program)
    else:
        subprocess.Popen(['open', str(program)])
    return True


async def pick_folder(start: Path) -> str | None:
    """Windows' own folder picker. None if you cancel it."""
    import webview
    from nicegui import app
    chosen = await app.native.main_window.create_file_dialog(
        dialog_type=webview.FileDialog.FOLDER, directory=str(start if start.is_dir() else Path.home()))
    return chosen[0] if chosen else None


def add_shortcuts() -> list[str]:
    """Put StudyMap on the desktop and in the Start menu (Windows), or in Applications (Mac). A click opens it,
    without a console."""
    if sys.platform == 'darwin':
        return [str(mac_app(Path.home() / 'Applications'))]
    if os.name != 'nt':
        raise RuntimeError('Shortcuts can be added on Windows and Macs. Open StudyMap with: python main.py')
    quoted = lambda value: "'" + str(value).replace("'", "''") + "'"  # noqa: E731
    pythonw = Path(sys.executable).with_name('pythonw.exe')
    lines = []
    for place in ('Desktop', 'Programs'):  # Programs: the Start menu
        lines += [f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut("
                  f"[IO.Path]::Combine([Environment]::GetFolderPath('{place}'), 'StudyMap.lnk'))",
                  f"$s.TargetPath = {quoted(pythonw)}",
                  f"$s.Arguments = {quoted(chr(34) + str(HERE / 'main.py') + chr(34))}",
                  f"$s.WorkingDirectory = {quoted(HERE)}",
                  f"$s.IconLocation = {quoted(ICON)}",
                  "$s.Description = 'StudyMap: study boards and notes'",
                  '$s.Save()', '$s.FullName']
    result = subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command', '\n'.join(lines)],
                            capture_output=True, text=True, creationflags=NO_WINDOW)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or 'Could not add the shortcuts.')
    return [line for line in result.stdout.splitlines() if line.strip()]


def mac_app(folder: Path, python: Path | None = None) -> Path:
    """StudyMap.app (in folder): a small Mac app that opens StudyMap with its own Python, like any other app.
    What StudyMap prints goes to its log (LOG)."""
    from PIL import Image

    import version
    app = folder / 'StudyMap.app'
    executable = app / 'Contents' / 'MacOS' / 'StudyMap'
    executable.parent.mkdir(parents=True, exist_ok=True)
    (app / 'Contents' / 'Resources').mkdir(parents=True, exist_ok=True)
    python = python or Path(sys.executable)
    quote = lambda value: "'" + str(value).replace("'", "'\\''") + "'"  # noqa: E731  (for sh)
    executable.write_text('\n'.join([
        '#!/bin/sh',
        '# Opens StudyMap (made by: python3 main.py --shortcut)',
        'export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"  # Git, and the Copilot CLI from Homebrew',
        f'mkdir -p {quote(LOG.parent)}',
        f'cd {quote(HERE)} || exit 1',
        f'exec {quote(python)} {quote(HERE / "main.py")} > {quote(LOG)} 2>&1',
        '']), encoding='utf-8')
    executable.chmod(0o755)
    (app / 'Contents' / 'Info.plist').write_text(f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>StudyMap</string>
  <key>CFBundleDisplayName</key><string>StudyMap</string>
  <key>CFBundleIdentifier</key><string>io.github.mntalha.studymap</string>
  <key>CFBundleExecutable</key><string>StudyMap</string>
  <key>CFBundleIconFile</key><string>StudyMap</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>{version.VERSION}</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
''', encoding='utf-8')
    with Image.open(ICON) as icon:
        icon.save(app / 'Contents' / 'Resources' / 'StudyMap.icns')
    return app
