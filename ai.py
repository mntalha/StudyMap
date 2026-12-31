"""The connection to GitHub Copilot, through the Copilot SDK (https://pypi.org/project/microsoft-copilot-sdk/).

The AI uses your GitHub Copilot account. Sign in once: the app runs `copilot login --device-code` (GitHub Copilot CLI)
and shows a code to enter on GitHub. One Copilot runtime serves all pages; each page has its own chat session.
"""
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from copilot import CopilotClient, RuntimeConnection
from copilot.rpc import PermissionDecisionReject

COPILOT_HOME = Path(os.environ.get('COPILOT_HOME', Path.home() / '.copilot'))  # where the Copilot CLI keeps its sign-in
INSTALL_HINT = ('winget install GitHub.Copilot' if sys.platform == 'win32' else 'brew install --cask copilot-cli'
                if sys.platform == 'darwin' else 'npm install -g @github/copilot')
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)  # no console window pops up (the app has none)

_client: CopilotClient | None = None
_models: list[dict] | None = None
_lock: asyncio.Lock | None = None
_logins: set['SignIn'] = set()


def _get_lock() -> asyncio.Lock:
    global _lock
    if _lock is None:
        _lock = asyncio.Lock()
    return _lock


async def client() -> CopilotClient:
    """The shared Copilot runtime, started on first use. It runs as its own process, so a crash can't stop the app."""
    global _client
    async with _get_lock():
        if _client is None:
            token = stored_token()
            started = CopilotClient(mode='empty', runtime=RuntimeConnection.for_spawned_stdio(
                base_directory=str(COPILOT_HOME)), github={'token': token} if token else None)
            await started.start()
            _client = started
    return _client


def stored_token() -> str | None:
    """Your sign-in, as `copilot login` saved it (Windows Credential Manager, or the Mac's Keychain). The runtime
    doesn't read it there by itself, so it is handed over (kept in memory only)."""
    if os.name != 'nt' and sys.platform != 'darwin':
        return None
    try:
        text = (COPILOT_HOME / 'config.json').read_text(encoding='utf-8-sig')
        text = '\n'.join(line for line in text.splitlines() if not line.lstrip().startswith('//'))  # it has comments
        user = json.loads(text)['lastLoggedInUser']
        account = f'{user["host"]}:{user["login"]}'
    except (OSError, ValueError, KeyError, TypeError):
        return None
    for target in (f'{account}:github.copilot-cli', f'{account}.copilot-cli'):
        secret = _credential(target) if os.name == 'nt' else _keychain(target, account)
        if secret and secret.startswith(('gho_', 'ghu_', 'github_pat_')):
            return secret
    return None


def _keychain(target: str, account: str) -> str | None:
    """A password from the Mac's Keychain, saved under that name (or as the Copilot CLI's, for that account)."""
    for search in (['-s', target], ['-s', 'copilot-cli', '-a', account], ['-s', 'github.copilot-cli', '-a', account]):
        try:
            found = subprocess.run(['security', 'find-generic-password', *search, '-w'], capture_output=True,
                                   text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if found.returncode == 0 and found.stdout.strip():
            return found.stdout.strip()
    return None


def _credential(target: str) -> str | None:
    """A generic credential's secret from Windows Credential Manager."""
    import ctypes
    from ctypes import wintypes

    class Credential(ctypes.Structure):
        _fields_ = [('Flags', wintypes.DWORD), ('Type', wintypes.DWORD), ('TargetName', wintypes.LPWSTR),
                    ('Comment', wintypes.LPWSTR), ('LastWritten', wintypes.FILETIME),
                    ('CredentialBlobSize', wintypes.DWORD), ('CredentialBlob', ctypes.POINTER(ctypes.c_ubyte)),
                    ('Persist', wintypes.DWORD), ('AttributeCount', wintypes.DWORD), ('Attributes', ctypes.c_void_p),
                    ('TargetAlias', wintypes.LPWSTR), ('UserName', wintypes.LPWSTR)]

    advapi = ctypes.WinDLL('advapi32')
    found = ctypes.POINTER(Credential)()
    if not advapi.CredReadW(target, 1, 0, ctypes.byref(found)):  # 1: a generic credential
        return None
    try:
        blob = ctypes.string_at(found.contents.CredentialBlob, found.contents.CredentialBlobSize)
    finally:
        advapi.CredFree(found)
    try:
        return blob.decode('utf-16-le').strip('\x00')
    except UnicodeDecodeError:
        return None


async def restart() -> None:
    """Stop the runtime. The next request starts it again (after signing in: with the new sign-in)."""
    global _client, _models
    async with _get_lock():
        if _client is not None:
            try:
                await _client.stop()
            except Exception:  # the runtime may already be gone
                pass
        _client, _models = None, None


async def shutdown() -> None:
    """The app closes: stop signing in, and stop the runtime."""
    for login in list(_logins):
        login.cancel()
    await restart()


async def status() -> dict:
    """{'signed_in': bool, 'login': 'mntalha', 'message': '…'}"""
    auth = await (await client()).get_auth_status()
    return {'signed_in': bool(auth.is_authenticated), 'login': auth.login or '', 'message': auth.status_message or ''}


def cli() -> str | None:
    """The GitHub Copilot CLI, used to sign in."""
    found = shutil.which('copilot')
    if found is None and os.name == 'nt':  # installed with winget, but not on this program's PATH
        packages = Path(os.environ.get('LOCALAPPDATA', '')) / 'Microsoft' / 'WinGet' / 'Packages'
        found = next((str(path) for path in packages.glob('GitHub.Copilot*/copilot.exe')), None)
    if found is None and os.name != 'nt':  # opened from its icon, a Mac app doesn't see Homebrew's folders
        found = next((str(path) for path in (Path('/opt/homebrew/bin/copilot'), Path('/usr/local/bin/copilot'),
                                             Path.home() / '.local' / 'bin' / 'copilot') if path.exists()), None)
    return found


def device_code(line: str) -> tuple[str, str] | None:
    """'To authenticate, visit https://github.com/login/device and enter code 5396-18ED' -> (that page, the code)"""
    url = re.search(r'https://\S+', line)
    code = re.search(r'\b[A-Z0-9]{4}-[A-Z0-9]{4}\b', line)
    return (url.group().rstrip('.,;'), code.group()) if url and code else None


class SignIn:
    """A running `copilot login --device-code`: the code to enter on GitHub, then the wait for your approval."""

    def __init__(self, process: subprocess.Popen, url: str, code: str) -> None:
        self.process, self.url, self.code = process, url, code
        self.cancelled = False
        _logins.add(self)

    async def wait(self) -> str:
        """'' once you approved it on GitHub, else what went wrong."""
        try:
            output, _ = await asyncio.to_thread(self.process.communicate, timeout=900)
        except subprocess.TimeoutExpired:
            self.cancel()
            return 'The code expired. Please sign in again.'
        finally:
            _logins.discard(self)
        if self.cancelled:
            return 'Signing in was cancelled.'
        if self.process.returncode != 0:
            return (output or 'Signing in did not finish.').strip()[-600:]
        await restart()  # the runtime starts again, now signed in
        return ''

    def cancel(self) -> None:
        self.cancelled = True
        if self.process.poll() is None:
            self.process.kill()


async def sign_in() -> SignIn:
    """Start signing in: you get a code to enter on GitHub. Raises RuntimeError if it can't start."""
    program = cli()
    if program is None:
        raise RuntimeError(f'GitHub Copilot CLI is not installed. Install it with: {INSTALL_HINT}')
    process = subprocess.Popen([program, 'login', '--device-code'], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                               creationflags=NO_WINDOW)
    seen = []
    try:
        while len(seen) < 40:
            line = await asyncio.wait_for(asyncio.to_thread(process.stdout.readline), timeout=60)
            if not line:
                break
            seen.append(line.strip())
            found = device_code(line)
            if found:
                return SignIn(process, *found)
    except asyncio.TimeoutError:
        pass
    if process.poll() is None:
        process.kill()
    raise RuntimeError(' '.join(seen)[-400:] or 'GitHub Copilot CLI did not start signing in.')


async def models() -> list[dict]:
    """The models your Copilot plan offers: [{'id', 'name', 'cost' ('low' … 'very_high'), 'vision'}]."""
    global _models
    if _models is None:
        found = []
        for model in await (await client()).list_models():
            policy = getattr(model, 'policy', None)
            if policy is not None and str(getattr(policy, 'state', '')).lower().endswith('disabled'):
                continue
            supports = getattr(getattr(model, 'capabilities', None), 'supports', None)
            cost = getattr(model, 'model_picker_price_category', None)
            found.append({'id': model.id, 'name': model.name or model.id, 'cost': getattr(cost, 'value', cost),
                          'vision': bool(getattr(supports, 'vision', False))})
        _models = found
    return _models


def pick_model(available: list[dict], saved: str | None) -> str:
    """The model you chose last time; else Copilot's automatic choice; else the first one."""
    ids = [model['id'] for model in available]
    for choice in (saved, 'auto'):
        if choice and choice in ids:
            return choice
    return ids[0] if ids else 'auto'


def _only_our_tools(request, invocation):
    # StudyMap's own tools never ask for permission, so anything that does is not allowed here
    return PermissionDecisionReject(feedback='Only StudyMap tools can be used here.')


async def new_session(model: str, tools: list, instructions: str, on_event):
    """A chat session that can use only `tools`, with streamed replies sent to `on_event`."""
    session = await (await client()).create_session(
        model=model,
        tools={'definitions': tools, 'available_tools': [tool.name for tool in tools]},
        system_message={'mode': 'customize', 'content': instructions,
                        'sections': {'identity': {'action': 'replace', 'content': instructions.split('\n', 1)[0]},
                                     'code_change_rules': {'action': 'remove'},
                                     'environment_context': {'action': 'remove'}}},
        events={'streaming': True},
        permissions={'on_request': _only_our_tools},
    )
    session.on(on_event)
    return session
