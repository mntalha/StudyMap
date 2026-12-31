"""Plain-file storage. Every part is a normal folder you can open without the app.
Your notes live in the `topics` folder inside StudyMap (or a folder you choose). It is part of the StudyMap
repository, so Sync (sync.py) brings the same topics to every computer:

    topics/
      library.json              parts you saved to the board's library ("My parts")
      settings.json             app settings, like the AI model you picked
      transformer/              a topic (the top part)
        part.json               {"title": "Transformer"}
        notes.md                your notes (Markdown + math)
        board.json              the board: blocks, connections, notes, images and figures on it
        files/                  photos, PDFs, HTML figures, code
        parts/
          multi-head-attention/ one block of the board, same layout inside (so boards can nest)

Nothing is deleted for real: old versions go to .history and removed things go to .trash, inside that folder (they
stay on this computer: Sync leaves them out). Which folder it is, is kept outside it, in APP_FOLDER/config.json.
"""
import json
import os
import re
import shutil
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import layers


def _app_folder() -> Path:
    """Where the app keeps its own settings and logs: %APPDATA%\\StudyMap on Windows, ~/Library/Application Support/
    StudyMap on a Mac, ~/.config/StudyMap elsewhere."""
    if os.environ.get('APPDATA'):
        return Path(os.environ['APPDATA']) / 'StudyMap'
    if sys.platform == 'darwin':
        return Path.home() / 'Library' / 'Application Support' / 'StudyMap'
    return Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config') / 'StudyMap'


APP_FOLDER = _app_folder()  # the app's own settings (not synced: they belong to this computer)
CONFIG = APP_FOLDER / 'config.json'  # {"data": "the folder of your notes"}
TOPICS = Path(__file__).parent / 'topics'  # your notes, inside StudyMap: synced with GitHub
SLUG_RE = re.compile(r'[a-z0-9][a-z0-9_-]{0,63}')
WINDOWS_RESERVED = {'con', 'prn', 'aux', 'nul', *(f'com{n}' for n in range(10)), *(f'lpt{n}' for n in range(10))}
KINDS = {'image': {'.png', '.jpg', '.jpeg', '.gif', '.webp', '.svg', '.bmp', '.avif'},
         'pdf': {'.pdf'},
         'html': {'.html', '.htm'},
         'code': {'.py', '.ipynb', '.cu', '.cpp', '.c', '.h', '.js', '.ts', '.sh', '.yaml', '.yml', '.toml'}}
BOARD_HISTORY_SECONDS = 300  # a board changes with every drag, so keep at most one old version per 5 minutes
_last_backup: dict[Path, float] = {}


# ---------- where your notes are ----------

def documents() -> Path:
    """Your Documents folder (also when Windows keeps it in OneDrive)."""
    if os.name == 'nt':
        import ctypes
        found = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, found) == 0:  # 5: CSIDL_PERSONAL (Documents)
            return Path(found.value)
    return Path.home() / 'Documents'


def read_config() -> dict:
    try:
        return json.loads(CONFIG.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def write_config(config: dict) -> None:
    """The app's own settings (outside your notes): which notes folder, and the tablet's addresses."""
    APP_FOLDER.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(config, indent=1), encoding='utf-8')


def folder_chosen() -> bool:
    """Whether it is settled where your notes live: you chose a folder (or STUDYMAP_DATA says it), or the topics
    folder that comes with StudyMap holds notes."""
    return bool(os.environ.get('STUDYMAP_DATA') or read_config().get('data') or holds_notes(TOPICS))


def holds_notes(folder: Path) -> bool:
    """Whether a folder has StudyMap notes in it."""
    if not folder.is_dir():
        return False
    return (folder / 'library.json').exists() or (folder / 'settings.json').exists() or any(
        (child / 'part.json').exists() for child in folder.iterdir() if child.is_dir())


def use_folder(folder: Path) -> str:
    """Keep your notes in `folder` from now on, and remember it. Returns what happened:
    'kept': it is the folder in use; 'opened': it has StudyMap notes already, so those are used;
    'copied': your notes were copied there (the old folder stays as it was, as a backup); 'new': a fresh start."""
    global DATA
    folder, current = Path(folder).expanduser().resolve(), DATA.resolve()
    if folder != current and not holds_notes(folder) and folder.is_dir() and any(folder.iterdir()):
        folder = folder / 'StudyMap'  # a folder with other things in it: the notes get a folder of their own
    if folder == current:
        result = 'kept'
    elif holds_notes(folder):
        result = 'opened'
    elif folder.is_relative_to(current):
        raise ValueError('That folder is inside your notes folder. Choose one outside it.')
    elif holds_notes(current):
        shutil.copytree(current, folder, dirs_exist_ok=True)
        result = 'copied'
    else:
        folder.mkdir(parents=True, exist_ok=True)
        result = 'new'
    write_config({**read_config(), 'data': str(folder)})
    DATA = folder
    return result


def _default_folder() -> Path:
    """StudyMap's topics folder; but notes kept where StudyMap used to keep them (Documents/StudyMap, before 1.0.0)
    stay in use until you move them (the Topics page offers it), so they never seem gone."""
    if holds_notes(TOPICS):
        return TOPICS
    old = documents() / 'StudyMap'
    return old if holds_notes(old) else TOPICS


# STUDYMAP_DATA if it is set, else the folder you chose, else the topics folder inside StudyMap
DATA = Path(os.environ.get('STUDYMAP_DATA') or read_config().get('data') or _default_folder())


# ---------- parts ----------

def slugify(text: str) -> str:
    """'Positional Encoding' -> 'positional-encoding' (safe for folder names and web addresses)."""
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode()
    slug = re.sub(r'[^a-z0-9_]+', '-', text.lower()).strip('-_')[:56].strip('-_') or 'part'
    return slug + '-' if slug in WINDOWS_RESERVED else slug


def part_dir(path: str) -> Path:
    """'transformer/tokens' -> (your notes folder)/transformer/parts/tokens"""
    slugs = [slug for slug in path.split('/') if slug]
    if not slugs or not all(SLUG_RE.fullmatch(slug) for slug in slugs):
        raise ValueError(f'Not a part: {path!r}')
    folder = DATA / slugs[0]
    for slug in slugs[1:]:
        folder = folder / 'parts' / slug
    return folder


def parent_path(path: str) -> str | None:
    return path.rsplit('/', 1)[0] if '/' in path else None


def ancestors(path: str) -> list[str]:
    """'a/b/c' -> ['a', 'a/b']: the parts above this one, from the topic down."""
    slugs = path.split('/')
    return ['/'.join(slugs[:n]) for n in range(1, len(slugs))]


def exists(path: str) -> bool:
    return (part_dir(path) / 'part.json').exists()


def _read(file: Path) -> str:
    return file.read_text(encoding='utf-8') if file.exists() else ''


def _unused(path: Path) -> Path:
    """`path`, or the same name with -2, -3, … added if it is already taken."""
    candidate, n = path, 2
    while candidate.exists():
        candidate, n = path.with_name(f'{path.stem}-{n}{path.suffix}'), n + 1
    return candidate


def _write(file: Path, text: str, history_every: float = 0) -> None:
    """Save a file. The old version is kept in .history (at most once per `history_every` seconds)."""
    if file.exists():
        if _read(file) == text:
            return
        now = time.monotonic()
        if file not in _last_backup or now - _last_backup[file] >= history_every:
            stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
            backup = _unused(DATA / '.history' / file.parent.relative_to(DATA) / f'{file.stem}-{stamp}{file.suffix}')
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, backup)
            _last_backup[file] = now
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding='utf-8', newline='\n')


def trash(target: Path) -> None:
    """Move a file or folder to .trash (in your notes folder) instead of deleting it."""
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    destination = _unused(DATA / '.trash' / stamp / target.relative_to(DATA))
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(target, destination)


def _info(path: str) -> dict:
    text = _read(part_dir(path) / 'part.json')
    return json.loads(text) if text else {}


def part_labels(path: str) -> list[str]:
    """The names of the blocks and frames on this part's board, left to right. Each opens the part with that name."""
    named = [node for node in read_board(path).get('nodes', [])
             if node.get('type') in {'layer', 'frame'} and str(node.get('data', {}).get('name', '')).strip()]
    named.sort(key=lambda node: (node.get('position', {}).get('x', 0), node.get('position', {}).get('y', 0)))
    return [node['data']['name'].strip() for node in named]


def title(path: str) -> str:
    """A part's name: as written on the parent's board, else the name it was created with."""
    parent = parent_path(path)
    if parent:
        slug = path.rsplit('/', 1)[1]
        name = next((label for label in part_labels(parent) if slugify(label) == slug), None)
        if name:
            return name
    return _info(path).get('title') or path.rsplit('/', 1)[-1]


def _save_info(path: str, info: dict) -> None:
    _write(part_dir(path) / 'part.json', json.dumps(info, indent=2, ensure_ascii=False))


def info(path: str) -> dict:
    """What part.json holds: the name, and things like the reMarkable notebook kept in the part."""
    return _info(path)


def set_info(path: str, **changes) -> None:
    """Change part.json. A value of None removes that key."""
    updated = {**_info(path), **changes}
    _save_info(path, {key: value for key, value in updated.items() if value is not None})


def all_parts() -> list[str]:
    """Every part, topics first."""
    found = []

    def visit(folder: Path, path: str) -> None:
        if (folder / 'part.json').exists():
            found.append(path)
        inside = folder / 'parts'
        if inside.is_dir():
            for child in sorted(inside.iterdir()):
                if child.is_dir() and SLUG_RE.fullmatch(child.name):
                    visit(child, f'{path}/{child.name}')

    for topic in sorted(DATA.iterdir()) if DATA.is_dir() else []:
        if topic.is_dir() and SLUG_RE.fullmatch(topic.name):
            visit(topic, topic.name)
    return found


def parts_with(key: str) -> list[str]:
    """Parts whose part.json has `key`, like 'handwriting'."""
    return [path for path in all_parts() if key in _info(path)]


def set_title(path: str, new_title: str) -> None:
    _save_info(path, {**_info(path), 'title': new_title.strip()})


def ensure_part(path: str, part_title: str) -> None:
    """Create the part's folder the first time it is opened."""
    if not exists(path):
        _save_info(path, {'title': part_title.strip()})


def move_part(path: str, new_path: str) -> None:
    """Rename a part's folder (for a renamed block); its notes, files and board go along."""
    target = part_dir(new_path)
    if target.exists():
        raise ValueError(f'There is already a part at {new_path!r}')
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(part_dir(path), target)


def read_notes(path: str) -> str:
    return _read(part_dir(path) / 'notes.md')


def write_notes(path: str, text: str, autosave: bool = False) -> None:
    """Save notes. While typing (autosave) an old version is kept at most every 5 minutes, else every time."""
    _write(part_dir(path) / 'notes.md', text, BOARD_HISTORY_SECONDS if autosave else 0)


def read_board(path: str) -> dict:
    """{'nodes': [...], 'edges': [...], 'viewport': {...}} as saved by the board (see board.py)."""
    text = _read(part_dir(path) / 'board.json')
    return json.loads(text) if text else {'nodes': [], 'edges': []}


def write_board(path: str, board: dict, keep_history: bool = False) -> None:
    """Save a board. Dragging saves often, so old versions are kept at most every 5 minutes, unless keep_history."""
    _write(part_dir(path) / 'board.json', json.dumps(board, indent=1, ensure_ascii=False),
           0 if keep_history else BOARD_HISTORY_SECONDS)


def read_settings() -> dict:
    """App settings, like the AI model you picked (settings.json in your notes folder)."""
    text = _read(DATA / 'settings.json')
    return json.loads(text) if text else {}


def write_settings(settings: dict) -> None:
    _write(DATA / 'settings.json', json.dumps(settings, indent=1, ensure_ascii=False))


def read_presets() -> list[dict]:
    """Parts saved to the library ("My parts"): a layer {'caption', 'kind', 'params'} or a group {'caption', 'template'}."""
    text = _read(DATA / 'library.json')
    return json.loads(text).get('presets', []) if text else []


def _save_presets(presets: list[dict]) -> None:
    _write(DATA / 'library.json', json.dumps({'presets': presets}, indent=1, ensure_ascii=False))


def save_preset(preset: dict) -> None:
    """Add a part to the library; one with the same caption is replaced."""
    _save_presets([old for old in read_presets() if old.get('caption') != preset['caption']] + [preset])


def remove_preset(caption: str) -> None:
    _save_presets([old for old in read_presets() if old.get('caption') != caption])


def contents(path: str) -> set[str]:
    """What a part holds, for the small marks on board blocks: 'notes', 'images', 'code', 'board'."""
    if not exists(path):
        return set()
    kinds = {kind(file) for file in files(path)}
    found = {'images'} if 'image' in kinds else set()
    if 'code' in kinds:
        found.add('code')
    if read_notes(path).strip():
        found.add('notes')
    if read_board(path).get('nodes'):
        found.add('board')
    return found


def topics() -> list[dict]:
    """All topics: numbered ones in order (“3 · Vision Transformer”), then the others, most recently changed first."""
    result = []
    for folder in DATA.iterdir() if DATA.exists() else []:
        if folder.is_dir() and SLUG_RE.fullmatch(folder.name) and (folder / 'part.json').exists():
            everything = [file for file in folder.rglob('*') if file.is_file()]
            result.append({
                'path': folder.name,
                'title': title(folder.name),
                'parts': sum(1 for file in everything if file.name == 'part.json') - 1,
                'files': sum(1 for file in everything if file.parent.name == 'files'),
                'changed': max(file.stat().st_mtime for file in everything),
            })

    def place(topic: dict) -> tuple:
        number = re.match(r'\s*(\d+)\b', topic['title'])
        return (0, int(number.group(1)), 0) if number else (1, 0, -topic['changed'])
    return sorted(result, key=place)


NUMBER_RE = re.compile(r'^\s*\d+\s*(?:·|[.:)\-–](?=\s))\s*')  # “3 · ”, “3. ”, “3) ” at the start of a title


def order_topics(paths: list[str]) -> None:
    """Number the topics in this order (“1 · Transformer”, “2 · …”), as Topics lists them by their number.
    Topics left out keep their order, after these. Their “changed” date stays: only their name changed."""
    known = [topic['path'] for topic in topics()]
    order = [path for path in dict.fromkeys(paths) if path in known] + [path for path in known if path not in paths]
    for number, path in enumerate(order, 1):
        old = title(path)
        new = f'{number} · {NUMBER_RE.sub("", old).strip() or path}'
        if new != old:
            file = part_dir(path) / 'part.json'
            when = file.stat().st_mtime
            set_title(path, new)
            os.utime(file, (when, when))


def create_topic(name: str, part_names: list[str]) -> str:
    base = slugify(name)
    slug, n = base, 2
    while (DATA / slug).exists():
        slug, n = f'{base}-{n}', n + 1
    ensure_part(slug, name)
    if any(part.strip() for part in part_names):
        write_board(slug, layers.board_from_names(part_names))
    return slug


def children(path: str) -> list[dict]:
    """The parts inside this part: the names on its board, then folders whose block is no longer on it."""
    found: dict[str, dict] = {}
    for label in part_labels(path):
        found.setdefault(slugify(label), {'title': label, 'on_map': True})
    folder = part_dir(path) / 'parts'
    for sub in sorted(folder.iterdir()) if folder.exists() else []:
        if sub.name not in found and SLUG_RE.fullmatch(sub.name) and (sub / 'part.json').exists():
            found[sub.name] = {'title': _info(f'{path}/{sub.name}').get('title') or sub.name, 'on_map': False}
    for slug, child in found.items():
        child['path'] = f'{path}/{slug}'
    return list(found.values())


def kind(file: Path) -> str:
    """'image', 'pdf', 'html', 'code' or 'other'."""
    return next((name for name, suffixes in KINDS.items() if file.suffix.lower() in suffixes), 'other')


def files(path: str) -> list[Path]:
    """The part's files, oldest first (so photos of note pages stay in order)."""
    folder = part_dir(path) / 'files'
    found = [file for file in folder.iterdir() if file.is_file()] if folder.exists() else []
    return sorted(found, key=lambda file: (file.stat().st_mtime, file.name))


def safe_filename(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', name.replace('\\', '/').split('/')[-1]).strip(' .')
    stem, suffix = os.path.splitext(name)
    if not stem or stem.lower() in WINDOWS_RESERVED:
        stem = 'file'
    return stem[:100] + suffix[:20]


def new_file_path(path: str, filename: str) -> Path:
    """A free, safe place for an uploaded file in the part's files/ folder."""
    folder = part_dir(path) / 'files'
    folder.mkdir(parents=True, exist_ok=True)
    return _unused(folder / safe_filename(filename))


def write_text_file(path: str, filename: str, text: str, replace: bool = False) -> Path:
    """Save a text file (like an HTML figure) in the part's files/. Replacing keeps the old version in .history."""
    folder = part_dir(path) / 'files'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / safe_filename(filename)
    if not replace:
        target = _unused(target)
    _write(target, text)
    return target


def file_path(path: str, name: str) -> Path | None:
    """The file `name` of a part, or None if it doesn't exist (never anything outside files/)."""
    folder = (part_dir(path) / 'files').resolve()
    target = (folder / name).resolve()
    return target if target.parent == folder and target.is_file() else None
