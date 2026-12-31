"""Set up StudyMap on this computer (Windows or Mac), or bring it up to date after an update. In StudyMap's folder:

    python install.py       on Windows
    python3 install.py      on a Mac

It makes StudyMap's own Python environment (.venv) with everything it needs, adds PyTorch built for this computer
(an NVIDIA GPU: CUDA; a Mac: the Apple GPU; else the CPU), checks Git and your GitHub sign-in (Sync needs them to
bring your topics to every computer), and puts the StudyMap icon on the desktop (Windows) or in Applications (Mac).
Run it again any time: it only adds what is missing. It uses nothing but Python itself.
"""
from __future__ import annotations  # so even an old Python (like a Mac's 3.9) reads this far, and says what it needs

import shutil
import subprocess
import sys
import venv
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE / '.venv'
MIN_PYTHON = (3, 10)
CUDA_INDEX = 'https://download.pytorch.org/whl/cu128'  # PyTorch for NVIDIA GPUs
CPU_INDEX = 'https://download.pytorch.org/whl/cpu'  # smaller, for computers without one
ASK = sys.stdin is not None and sys.stdin.isatty()  # someone at the keyboard (not CI)


def has_nvidia() -> bool:
    """Whether this computer has an NVIDIA GPU with its driver."""
    smi = shutil.which('nvidia-smi')
    if smi is None:
        return False
    try:
        return 'GPU' in subprocess.run([smi, '-L'], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False


def torch_index() -> str | None:
    """Where PyTorch for this computer comes from (None: the usual place, PyPI: a Mac's build uses its GPU)."""
    if sys.platform == 'darwin':
        return None
    return CUDA_INDEX if has_nvidia() else CPU_INDEX


def torch_command(python: Path | str, names: list[str] | None = None) -> list[str]:
    index = torch_index()
    return [str(python), '-m', 'pip', 'install', *(names or ['torch']), *(['--index-url', index] if index else [])]


def venv_python(folder: Path = VENV) -> Path:
    return folder / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')


def say(text: str) -> None:
    print(f'\n==> {text}', flush=True)


def run(command: list, check: bool = True) -> subprocess.CompletedProcess:
    print('    ' + ' '.join(str(part) for part in command), flush=True)
    return subprocess.run([str(part) for part in command], check=check)


def quiet(command: list) -> subprocess.CompletedProcess:
    return subprocess.run([str(part) for part in command], capture_output=True, text=True)


def python_env() -> Path:
    python = venv_python()
    if python.exists() and quiet([python, '-c', 'print(1)']).returncode == 0:
        say('StudyMap’s Python environment (.venv) is there')
    else:
        say('Making StudyMap’s Python environment (.venv)')
        if VENV.exists():
            shutil.rmtree(VENV)  # broken (like after moving the folder): start it again
        venv.create(VENV, with_pip=True)
    return python


def libraries(python: Path) -> None:
    say('Adding what StudyMap needs (requirements.txt)')
    # pip itself, and setuptools with its security fix (below 82: PyTorch needs that)
    run([python, '-m', 'pip', 'install', '--disable-pip-version-check', '--upgrade', 'pip', 'setuptools>=78.1.1,<82'])
    run([python, '-m', 'pip', 'install', '--disable-pip-version-check', '-r', HERE / 'requirements.txt'])
    have = quiet([python, '-c', 'import torch; print(torch.__version__)'])
    if have.returncode == 0:
        say(f'PyTorch {have.stdout.strip()} is there')
        return
    where = 'the Apple GPU' if sys.platform == 'darwin' else 'your NVIDIA GPU' if has_nvidia() else 'the CPU'
    say(f'Adding PyTorch, to run boards on {where} (a large download, once)')
    run(torch_command(python))


def git_and_github() -> list[str]:
    """Check what Sync needs. Returns what is still to do, in words."""
    todo = []
    say('Checking Git and GitHub (Sync brings your topics to every computer)')
    git = shutil.which('git')
    if git is None:
        todo.append('Install Git: ' + ('winget install Git.Git' if sys.platform == 'win32' else
                                       'xcode-select --install' if sys.platform == 'darwin' else 'your package manager'))
        return todo
    for key, question in (('user.name', 'Your name, for your topic changes: '),
                          ('user.email', 'Your email (the one on GitHub): ')):
        if quiet([git, 'config', key]).stdout.strip():
            continue
        answer = input(question).strip() if ASK else ''
        if answer:
            run([git, 'config', '--global', key, answer])
        else:
            todo.append(f'Tell Git who you are: git config --global {key} "…"')
    gh = shutil.which('gh')
    if gh is None:
        todo.append('Sign in to GitHub once: install GitHub CLI (' + ('winget install GitHub.cli' if
                    sys.platform == 'win32' else 'brew install gh') + '), then run: gh auth login')
    elif quiet([gh, 'auth', 'status']).returncode != 0:
        todo.append('Sign in to GitHub once: gh auth login   (then run this again)')
    else:
        quiet([gh, 'auth', 'setup-git'])  # Git uses that sign-in to send your topics
        print('    GitHub: signed in')
    return todo


def icon(python: Path) -> None:
    say('Adding the StudyMap icon')
    result = run([python, HERE / 'main.py', '--shortcut'], check=False)
    if result.returncode != 0:
        print('    (no icon added: open StudyMap with the command below)')


def main(arguments: list[str]) -> int:
    if sys.version_info < MIN_PYTHON:
        print(f'StudyMap needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer (3.12 is best); this is '
              f'{sys.version.split()[0]}. Get it from https://www.python.org/downloads/ and run this again.')
        return 1
    python = python_env()
    libraries(python)
    todo = git_and_github()
    if '--no-icon' not in arguments:
        icon(python)
    say('Done. Open StudyMap from its icon' + (' (Applications › StudyMap)' if sys.platform == 'darwin' else
                                               ' (desktop or Start menu)') + ', or with:')
    print(f'    {venv_python().relative_to(HERE)} main.py')
    if todo:
        say('Still to do, for Sync:')
        for item in todo:
            print(f'    - {item}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
