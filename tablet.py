"""Your reMarkable tablet over the USB cable or Wi-Fi, so writing shows up at once. Needs Developer Mode.

Once, set_up(address, password) adds StudyMap's own key to the tablet (the password is not kept). After that StudyMap
connects by itself whenever the tablet is plugged in (or on the same Wi-Fi) and awake. It only reads:
- the pen, as you write (the tablet's input device), shown as quick strokes at once;
- the notebook files, copied to MIRROR every second. The tablet saves a page a few seconds after you stop writing,
  and then the real page, with its pens and colors, replaces the quick strokes.
Nothing is installed on the tablet.
"""
import asyncio
import json
import os
import re
import struct
from collections.abc import Callable
from pathlib import Path

import asyncssh

import storage

USB = '10.11.99.1'  # the tablet's address over the USB cable
XOCHITL = '/home/root/.local/share/remarkable/xochitl'  # where the tablet keeps its notebooks
MIRROR = storage.APP_FOLDER / 'tablet'  # StudyMap's copy of the notebook files
KEY = storage.APP_FOLDER / 'tablet_key'
HOSTS = storage.APP_FOLDER / 'tablet_known_hosts'
EVENT = struct.Struct('<qqHHi')  # a Linux input event on the tablet: time (2 × 8 bytes), type, code, value
EV_KEY, EV_ABS, SYN_REPORT = 1, 3, (0, 0)
ABS_X, ABS_Y, ABS_PRESSURE = 0, 1, 24
BTN_TOOL_RUBBER, BTN_TOUCH = 321, 330
# The pen's own coordinates -> screen pixels, by the name of the tablet's pen device
PENS = {
    'Elan marker input': lambda x, y: (x / 11180 * 1620, y / 15340 * 2160),  # Paper Pro
    'Wacom I2C Digitizer': lambda x, y: (y / 15725 * 1404, (1 - x / 20967) * 1872),  # reMarkable 2
}
INK_EVERY = 0.04  # seconds between sending quick strokes to the page

state = {'connected': False, 'ready': False, 'address': '', 'problem': '', 'doc': '', 'page': '', 'name': '', 'n': 0,
         'pages': 0, 'stamp': 0.0}  # ready: the notebook list was copied once since connecting
listeners: dict[str, set[Callable]] = {'status': set(), 'page': set(), 'ink': set()}
_open: asyncssh.SSHClientConnection | None = None  # the connection now, closed when you forget the tablet


def _tell(kind: str, *args) -> None:
    for listener in list(listeners[kind]):
        try:
            listener(*args)
        except Exception as error:  # a page that was just closed
            print(f'tablet listener failed: {error}')


def _set(**changes) -> None:
    if any(state.get(key) != value for key, value in changes.items()):
        state.update(changes)
        _tell('status')


# ---------- setting up ----------

def addresses() -> list[str]:
    return storage.read_config().get('tablet', {}).get('addresses', [])


def configured() -> bool:
    return KEY.exists() and bool(addresses())


def root() -> Path | None:
    """The copy of the tablet's notebooks, while it is connected."""
    return MIRROR if state['connected'] else None


def _explain(error: Exception) -> str:
    if isinstance(error, asyncssh.PermissionDenied):
        return 'The tablet said no: check the password (Settings › General › Help › About › Copyrights and licenses).'
    if isinstance(error, (OSError, asyncio.TimeoutError)):
        detail = f' ({error})' if str(error) else ''
        return ('Could not reach the tablet. This needs Developer Mode on the tablet, the tablet awake and the USB '
                f'cable plugged in.{detail} Without Developer Mode, use Screen Share to see your writing live.')
    return str(error)


def _host_port(address: str) -> tuple[str, int]:
    host, _, port = address.strip().partition(':')
    return host, int(port) if port.isdigit() else 22


def _known_name(address: str) -> str:
    """How an address is written in the known hosts file: host, or [host]:port."""
    host, port = _host_port(address)
    return host if port == 22 else f'[{host}]:{port}'


async def _connect(address: str, password: str | None = None) -> asyncssh.SSHClientConnection:
    host, port = _host_port(address)
    options = {'port': port, 'username': 'root', 'connect_timeout': 5, 'keepalive_interval': 5,
               'keepalive_count_max': 3}
    if password is not None:  # the first time: the tablet's own key is learned and kept
        return await asyncssh.connect(host, password=password, known_hosts=None, client_keys=None, **options)
    return await asyncssh.connect(host, client_keys=[str(KEY)], known_hosts=str(HOSTS), **options)


def _remember_host(address: str, key: asyncssh.SSHKey) -> None:
    name = _known_name(address)
    lines = [line for line in (HOSTS.read_text().splitlines() if HOSTS.exists() else [])
             if line.split(' ', 1)[0] != name]
    HOSTS.write_text('\n'.join([*lines, f'{name} {key.export_public_key().decode().strip()}']) + '\n')


async def set_up(address: str, password: str, wifi: bool = False) -> str:
    """Add StudyMap's key to the tablet (and turn on SSH over Wi-Fi). Returns '' when it worked, else the problem."""
    address = address.strip() or USB
    try:
        connection = await _connect(address, password)
    except (OSError, asyncio.TimeoutError, asyncssh.Error) as error:
        return _explain(error)
    async with connection:
        KEY.parent.mkdir(parents=True, exist_ok=True)
        if not KEY.exists():
            key = asyncssh.generate_private_key('ssh-ed25519', comment='StudyMap')
            key.write_private_key(str(KEY))
            key.write_public_key(f'{KEY}.pub')
        public = Path(f'{KEY}.pub').read_text().strip()
        result = await connection.run(
            'mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys'
            f" && (grep -qxF '{public}' ~/.ssh/authorized_keys || echo '{public}' >> ~/.ssh/authorized_keys)")
        if result.exit_status != 0:
            return f'Could not add the key on the tablet: {result.stderr or result.stdout}'
        host_key = connection.get_server_host_key()
        _remember_host(address, host_key)
        found = [address]
        if wifi:
            await connection.run('rm-ssh-over-wlan on')
            wifi_address = await _wifi_address(connection)
            if wifi_address:
                _remember_host(wifi_address, host_key)
                found.append(wifi_address)
    config = storage.read_config()
    old = config.get('tablet', {}).get('addresses', [])
    storage.write_config({**config, 'tablet': {'addresses': list(dict.fromkeys([*found, *old]))}})
    return ''


async def _wifi_address(connection: asyncssh.SSHClientConnection) -> str:
    result = await connection.run('ip -4 -o addr show wlan0')
    found = re.search(r'inet (\d+\.\d+\.\d+\.\d+)', str(result.stdout))
    return found[1] if found else ''


def forget() -> None:
    config = storage.read_config()
    config.pop('tablet', None)
    storage.write_config(config)
    for file in (KEY, Path(f'{KEY}.pub'), HOSTS):
        file.unlink(missing_ok=True)
    if _open:
        _open.close()
    _set(connected=False, address='', problem='')


# ---------- staying connected ----------

async def run_forever() -> None:
    """Connect whenever the tablet can be reached; keep the copy and the pen going until it goes away."""
    global _open
    while True:
        if not configured():
            await asyncio.sleep(5)
            continue
        for address in addresses():
            try:
                connection = await _connect(address)
            except (OSError, asyncio.TimeoutError, asyncssh.Error):
                continue
            _open = connection
            _set(connected=True, ready=False, address=address, problem='')
            try:
                await _stay(connection)
            except Exception as error:  # it went away (sleep, cable) or something broke: connect again
                _set(problem=str(error))
            finally:
                _open = None
                connection.close()
                _set(connected=False)
            break
        await asyncio.sleep(3)


async def _stay(connection: asyncssh.SSHClientConnection) -> None:
    tasks = [asyncio.create_task(_copy_forever(connection)), asyncio.create_task(_pen_forever(connection))]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for task in done:
            task.result()  # raises what stopped it
    finally:
        for task in tasks:
            task.cancel()


# ---------- the notebook files ----------

def _json(file: Path) -> dict:
    try:
        return json.loads(file.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def wanted_docs() -> set[str]:
    """Notebooks kept in a part, and the one open on the tablet. A part's notebook id comes with your topics (from
    other computers too) and names files on the tablet, so only a plain id counts."""
    docs = set()
    for path in storage.parts_with('handwriting'):
        doc = str((storage.info(path).get('handwriting') or {}).get('doc', ''))
        if re.fullmatch(r'[\w-]{1,64}', doc):
            docs.add(doc)
    return docs | ({state['doc']} if state['doc'] else set())


async def _fetch(sftp, remote: str, local: Path, attrs) -> bool:
    """Copy a file if it changed. True if it was copied."""
    if local.exists():
        known = local.stat()
        if known.st_size == attrs.size and int(known.st_mtime) == int(attrs.mtime or 0):
            return False
    local.parent.mkdir(parents=True, exist_ok=True)
    part = local.with_name(local.name + '.part')
    await sftp.get(remote, str(part), preserve=True)
    os.replace(part, local)
    return True


async def _copy_forever(connection: asyncssh.SSHClientConnection) -> None:
    async with connection.start_sftp_client() as sftp:
        while True:
            names = {entry.filename: entry.attrs for entry in await sftp.readdir(XOCHITL)}
            meta_changed = False
            for name, attrs in names.items():
                if name.endswith(('.metadata', '.content')):
                    meta_changed |= await _fetch(sftp, f'{XOCHITL}/{name}', MIRROR / name, attrs)
            if meta_changed or not state['doc']:
                _find_open_page()
            page_saved = False
            for doc in wanted_docs():
                if doc not in names:
                    continue
                for entry in await sftp.readdir(f'{XOCHITL}/{doc}'):
                    if entry.filename.endswith('.rm'):
                        copied = await _fetch(sftp, f'{XOCHITL}/{doc}/{entry.filename}', MIRROR / doc / entry.filename,
                                              entry.attrs)
                        page_saved |= copied and doc == state['doc'] and entry.filename == f'{state["page"]}.rm'
            if page_saved:
                _page_changed()
            _set(ready=True)
            await asyncio.sleep(1)


def _find_open_page() -> None:
    """The notebook open on the tablet (the one opened last) and its page."""
    newest, doc = 0, ''
    for meta in MIRROR.glob('*.metadata'):
        data = _json(meta)
        opened = int(data.get('lastOpened') or 0)
        if data.get('type') == 'DocumentType' and opened > newest:
            newest, doc = opened, meta.stem
    if not doc:
        return
    content = _json(MIRROR / f'{doc}.content')
    pages = content.get('cPages', {}) if isinstance(content.get('cPages'), dict) else {}
    page = pages.get('lastOpened', {}).get('value', '') if isinstance(pages.get('lastOpened'), dict) else ''
    order = [item['id'] for item in sorted((item for item in pages.get('pages', []) if isinstance(item, dict)),
                                           key=lambda item: str(item.get('idx', {}).get('value', '')))]
    if (doc, page) != (state['doc'], state['page']):
        state.update(doc=doc, page=page, name=_json(MIRROR / f'{doc}.metadata').get('visibleName', 'Notebook'),
                     n=order.index(page) + 1 if page in order else 0, pages=len(order))
        _page_changed()


def _page_changed() -> None:
    file = MIRROR / state['doc'] / f'{state["page"]}.rm'
    state['stamp'] = file.stat().st_mtime if file.exists() else 0.0
    _tell('page')


# ---------- the pen ----------

async def _pen_device(connection: asyncssh.SSHClientConnection) -> tuple[str, Callable] | None:
    """The pen's input device, found by name (its number can change)."""
    listing = str((await connection.run('cat /proc/bus/input/devices')).stdout)
    for block in listing.split('\n\n'):
        name = re.search(r'N: Name="([^"]+)"', block)
        handler = re.search(r'H: Handlers=.*?\b(event\d+)\b', block)
        if name and handler and name[1] in PENS:
            return f'/dev/input/{handler[1]}', PENS[name[1]]
    return None


async def _pen_forever(connection: asyncssh.SSHClientConnection) -> None:
    found = await _pen_device(connection)
    if found is None:  # an unknown tablet: pages still come, a few seconds after writing
        await asyncio.Event().wait()
    device, to_screen = found
    process = await connection.create_process(f'cat {device}', encoding=None)  # read only: the tablet isn't disturbed
    ink: list[list] = []

    async def send_ink() -> None:  # a few times a second, not for every one of the ~500 pen positions per second
        while True:
            await asyncio.sleep(INK_EVERY)
            if ink:
                batch = ink.copy()
                ink.clear()
                _tell('ink', batch)

    sender = asyncio.create_task(send_ink())
    try:
        pen = {ABS_X: 0, ABS_Y: 0, ABS_PRESSURE: 0}
        touching = rubber = False
        stroke, strokes, rest = None, 0, b''
        while chunk := await process.stdout.read(4096):
            rest += chunk
            for n in range(len(rest) // EVENT.size):
                _, _, kind, code, value = EVENT.unpack_from(rest, n * EVENT.size)
                if kind == EV_ABS and code in pen:
                    pen[code] = value
                elif kind == EV_KEY and code == BTN_TOUCH:
                    touching = bool(value)
                elif kind == EV_KEY and code == BTN_TOOL_RUBBER:
                    rubber = bool(value)
                elif (kind, code) == SYN_REPORT:
                    if (touching or pen[ABS_PRESSURE] > 0) and not rubber:
                        if stroke is None:
                            strokes += 1
                            stroke = strokes
                        x, y = to_screen(pen[ABS_X], pen[ABS_Y])
                        ink.append([stroke, round(x, 1), round(y, 1), pen[ABS_PRESSURE]])
                    else:
                        stroke = None
            rest = rest[len(rest) // EVENT.size * EVENT.size:]
        raise ConnectionError('the pen stopped (the tablet went to sleep?)')
    finally:
        sender.cancel()
