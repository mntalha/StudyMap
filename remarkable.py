"""Handwriting from a reMarkable tablet: its notebooks, its pages drawn as pictures, and pages kept in a part.

Pages are read from a folder laid out like the tablet's own: <id>.metadata (the name), <id>.content (the page order)
and <id>/<page>.rm (the strokes). The reMarkable app keeps such a copy on this computer and syncs it with the tablet
through the reMarkable cloud. With Developer Mode on, tablet.py keeps one straight from the tablet. StudyMap only reads
these folders, never changes them.

A part linked to a notebook keeps its pages in handwriting/: <page>.svg to show, <page>.png for the AI, pages.json.
"""
import json
import logging
import os
import re
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import rmscene
from PIL import Image, ImageDraw
from rmscene import scene_items as si

import storage

def _desktop_copy() -> Path:
    """Where the reMarkable app on this computer keeps its copy of your notebooks."""
    if os.environ.get('APPDATA'):
        return Path(os.environ['APPDATA']) / 'remarkable' / 'desktop'
    if sys.platform == 'darwin':  # from the App Store (sandboxed), or downloaded from reMarkable
        support = Path.home() / 'Library'
        boxed = support / 'Containers' / 'com.remarkable.desktop' / 'Data' / 'Library' / 'Application Support'
        for place in (boxed, support / 'Application Support'):
            if (place / 'remarkable' / 'desktop').is_dir():
                return place / 'remarkable' / 'desktop'
        return boxed / 'remarkable' / 'desktop'
    return Path.home() / '.local' / 'share' / 'remarkable' / 'desktop'


DESKTOP = _desktop_copy()  # the reMarkable app's copy
PAPER = (1404, 1872)  # reMarkable 2. Newer tablets say their size in each page (Paper Pro: 1620 x 2160)
WIDTH = 1.4  # pen widths, matched by eye with the tablet's own page pictures
COLORS = {'BLACK': '#000000', 'GRAY': '#8e8e93', 'WHITE': '#ffffff', 'YELLOW': '#ffd60a', 'GREEN': '#34a853',
          'PINK': '#ff5ca8', 'BLUE': '#1f6fe5', 'RED': '#e5352b', 'GRAY_OVERLAP': '#636366', 'HIGHLIGHT': '#ffd60a',
          'GREEN_2': '#7cd992', 'CYAN': '#34c3e0', 'MAGENTA': '#c64fd0', 'YELLOW_2': '#ffe066'}
SEE_THROUGH = {'HIGHLIGHTER_1': 0.35, 'HIGHLIGHTER_2': 0.35, 'SHADER': 0.25, 'PENCIL_1': 0.8, 'PENCIL_2': 0.8,
               'MECHANICAL_PENCIL_1': 0.85, 'MECHANICAL_PENCIL_2': 0.85}
ERASERS = {'ERASER', 'ERASER_AREA'}

logging.getLogger('rmscene').setLevel(logging.ERROR)  # it notes data from newer tablet software that it skips

listeners: dict[str, set[Callable[[], None]]] = {}  # open parts, told when their pages change


# ---------- notebooks ----------

def _json(file: Path) -> dict:
    try:
        return json.loads(file.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def _deleted(page: dict) -> bool:
    mark = page.get('deleted')
    return bool(mark.get('value') if isinstance(mark, dict) else mark)


def page_ids(root: Path, doc: str) -> list[str]:
    """A notebook's pages, in order."""
    content = _json(root / f'{doc}.content')
    pages = content.get('cPages', {}).get('pages') if isinstance(content.get('cPages'), dict) else None
    if pages is not None:
        kept = [page for page in pages if isinstance(page, dict) and page.get('id') and not _deleted(page)]
        return [page['id'] for page in sorted(kept, key=lambda page: str(page.get('idx', {}).get('value', '')))]
    return [page for page in content.get('pages') or [] if isinstance(page, str)]  # older tablet software


def _number(value) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def latest(root: Path = DESKTOP) -> dict:
    """The page written on last: {'doc', 'page', 'name', 'n', 'pages', 'changed', 'stamp'}, or {} if there is none.
    `changed` is when the tablet changed it; `stamp` changes when a newer copy of it arrives here."""
    if not root.is_dir():
        return {}
    docs = []
    for meta in root.glob('*.metadata'):
        data = _json(meta)
        if data.get('type') == 'DocumentType' and not data.get('deleted') and data.get('parent') != 'trash':
            docs.append((_number(data.get('lastModified')), meta.stem, data))
    for modified, doc, data in sorted(docs, key=lambda item: item[0], reverse=True):
        content = _json(root / f'{doc}.content')
        order = page_ids(root, doc)
        if content.get('fileType') != 'notebook' or not order:
            continue  # a PDF or a book: only handwritten notebooks
        pages = content.get('cPages') if isinstance(content.get('cPages'), dict) else {}
        times = {item.get('id'): _number(item.get('modifed') or item.get('modified'))  # sic: the tablet's spelling
                 for item in pages.get('pages', []) if isinstance(item, dict)}
        opened = pages.get('lastOpened', {}).get('value') if isinstance(pages.get('lastOpened'), dict) else None
        page = max(order, key=lambda item: times.get(item, 0)) if any(times.get(item) for item in order) else \
            opened if opened in order else order[-1]
        file = root / doc / f'{page}.rm'
        return {'doc': doc, 'page': page, 'name': data.get('visibleName') or 'Notebook', 'n': order.index(page) + 1,
                'pages': len(order), 'changed': (times.get(page) or modified) / 1000,
                'stamp': file.stat().st_mtime if file.exists() else 0.0, 'empty': not has_ink(file)}
    return {}


_inked: dict[Path, tuple[float, bool]] = {}


def has_ink(file: Path) -> bool:
    """Whether anything is written on a page (remembered until the page changes)."""
    if not file.exists():
        return False
    stamp = file.stat().st_mtime
    if file in _inked and _inked[file][0] == stamp:
        return _inked[file][1]
    try:
        inked = bool(read_page(file)[0])
    except Exception:  # being saved right now: there is something on it
        inked = True
    _inked[file] = (stamp, inked)
    return inked


def notebooks(root: Path = DESKTOP) -> list[dict]:
    """Handwritten notebooks, newest first: [{'id', 'name', 'folder', 'pages', 'changed'}]."""
    items = {meta.stem: _json(meta) for meta in root.glob('*.metadata')} if root.is_dir() else {}

    def folder(parent: str | None) -> str:
        names, seen = [], set()
        while parent and parent in items and parent not in seen:
            seen.add(parent)
            names.append(items[parent].get('visibleName', ''))
            parent = items[parent].get('parent')
        return ' › '.join(reversed([name for name in names if name]))

    found = []
    for doc, data in items.items():
        if data.get('type') != 'DocumentType' or data.get('deleted') or data.get('parent') == 'trash':
            continue
        if _json(root / f'{doc}.content').get('fileType') != 'notebook':
            continue
        found.append({'id': doc, 'name': data.get('visibleName') or 'Notebook', 'folder': folder(data.get('parent')),
                      'pages': len(page_ids(root, doc)), 'changed': int(data.get('lastModified') or 0) / 1000})
    return sorted(found, key=lambda notebook: notebook['changed'], reverse=True)


# ---------- drawing a page ----------

def _lines(group) -> list:
    """The strokes of a page, layer by layer; hidden layers are left out."""
    found = []
    for child in group.children.values():
        if isinstance(child, si.Line):
            found.append(child)
        elif isinstance(child, si.Group) and getattr(child.visible, 'value', True) is not False:
            found += _lines(child)
    return found


def read_page(file: Path | None) -> tuple[list, tuple[int, int]]:
    """(strokes, page size). A page without a file is empty."""
    if file is None or not file.exists():
        return [], PAPER
    with file.open('rb') as stream:
        tree = rmscene.read_tree(stream)
    size = getattr(tree.scene_info, 'paper_size', None) if tree.scene_info else None
    lines = [line for line in _lines(tree.root) if line.points and line.tool.name not in ERASERS]
    return lines, tuple(size) if size else PAPER


def _color(line) -> tuple[str, float]:
    if line.color_rgba:
        red, green, blue, alpha = line.color_rgba
        return f'#{red:02x}{green:02x}{blue:02x}', alpha / 255
    return COLORS.get(line.color.name, '#000000'), 1.0


def _width(line) -> float:
    return max(1.0, statistics.fmean(point.width for point in line.points) / 4 * WIDTH)


def page_size(lines: list, paper: tuple[int, int]) -> tuple[int, int]:
    """Pages scroll down as far as you write."""
    bottom = max((point.y for line in lines for point in line.points), default=0)
    return paper[0], round(max(paper[1], bottom + 60))


def page_svg(lines: list, paper: tuple[int, int]) -> str:
    width, height = page_size(lines, paper)
    half = width / 2
    paths = []
    for line in lines:
        color, alpha = _color(line)
        alpha *= SEE_THROUGH.get(line.tool.name, 1.0)
        points = line.points if len(line.points) > 1 else line.points * 2  # a dot
        path = 'M' + 'L'.join(f'{point.x + half:.1f} {point.y:.1f}' for point in points)
        see_through = f' stroke-opacity="{alpha:.2f}"' if alpha < 1 else ''
        paths.append(f'<path d="{path}" stroke="{color}" stroke-width="{_width(line):.1f}"{see_through}/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}"><rect width="100%" height="100%" fill="#fff"/><g fill="none" stroke-linecap="round" '
            f'stroke-linejoin="round">{"".join(paths)}</g></svg>')


def page_png(lines: list, paper: tuple[int, int], file: Path) -> None:
    """A picture of the page for the AI to read, at the tablet's own resolution."""
    width, height = page_size(lines, paper)
    picture = Image.new('RGB', (width, height), 'white')
    ink = ImageDraw.Draw(picture, 'RGBA')
    half = width / 2
    for line in lines:
        color, alpha = _color(line)
        alpha *= SEE_THROUGH.get(line.tool.name, 1.0)
        rgba = (*(int(color[n:n + 2], 16) for n in (1, 3, 5)), round(alpha * 255))
        points = [(point.x + half, point.y) for point in line.points]
        stroke = max(1, round(_width(line)))
        if len(points) == 1:
            x, y = points[0]
            ink.ellipse((x - stroke / 2, y - stroke / 2, x + stroke / 2, y + stroke / 2), fill=rgba)
        else:
            ink.line(points, fill=rgba, width=stroke, joint='curve')
    picture.save(file, optimize=True)


# ---------- pages kept in a part ----------

def link(path: str, notebook: dict) -> None:
    """Keep this notebook's pages in the part (replacing a notebook linked before)."""
    folder = storage.part_dir(path) / 'handwriting'
    if folder.exists():
        storage.trash(folder)
    storage.set_info(path, handwriting={'doc': notebook['id'], 'name': notebook['name']})


def unlink(path: str) -> None:
    folder = storage.part_dir(path) / 'handwriting'
    if folder.exists():
        storage.trash(folder)
    storage.set_info(path, handwriting=None)


ID_RE = re.compile(r'[\w-]{1,64}')  # a notebook's or page's id: also a file name, so nothing else is allowed


def linked(path: str) -> dict | None:
    """{'doc', 'name'} of the notebook kept in this part (None if part.json doesn't name one properly)."""
    found = storage.info(path).get('handwriting')
    if not isinstance(found, dict) or not ID_RE.fullmatch(str(found.get('doc', ''))):
        return None
    return {'doc': found['doc'], 'name': str(found.get('name', 'Notebook'))}


def pages(path: str) -> list[dict]:
    """The pages kept in the part: [{'id', 'n', 'stamp', 'updated'}], in order. pages.json comes with your topics
    (from other computers too), so only pages with a proper id and numbers are taken."""
    found = _json(storage.part_dir(path) / 'handwriting' / 'pages.json').get('pages', [])
    return [page for page in found if isinstance(page, dict) and ID_RE.fullmatch(str(page.get('id', '')))
            and all(isinstance(page.get(key), (int, float)) and not isinstance(page.get(key), bool)
                    for key in ('n', 'stamp', 'updated'))] if isinstance(found, list) else []


def page_file(path: str, page: str, suffix: str = '.svg') -> Path:
    return storage.part_dir(path) / 'handwriting' / f'{page}{suffix}'


def sync(path: str, root: Path = DESKTOP) -> bool:
    """Bring the part's pages up to date with the notebook in `root`. True if anything changed."""
    notebook = linked(path)
    if not notebook or not (root / f'{notebook["doc"]}.metadata').exists():
        return False  # the notebook isn't here (yet)
    doc = notebook['doc']
    folder = storage.part_dir(path) / 'handwriting'
    known = {page['id']: page for page in pages(path)}
    kept, changed = [], False
    for n, page in enumerate(page_ids(root, doc), 1):
        if not ID_RE.fullmatch(page):
            continue
        file = root / doc / f'{page}.rm'
        stamp = file.stat().st_mtime if file.exists() else 0
        old = known.get(page)
        if old is None or old['stamp'] != stamp or not (folder / f'{page}.svg').exists():
            try:
                lines, paper = read_page(file)
            except Exception:  # a page being saved right now: keep its last picture, try again next time
                if old is not None:
                    kept.append({**old, 'n': n})
                continue
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f'{page}.svg').write_text(page_svg(lines, paper), encoding='utf-8')
            page_png(lines, paper, folder / f'{page}.png')
            old, changed = {'stamp': stamp, 'updated': time.time()}, True
        kept.append({'id': page, 'n': n, 'stamp': old['stamp'], 'updated': old['updated']})
    if [page['id'] for page in kept] != list(known):
        changed = True
        for gone in set(known) - {page['id'] for page in kept}:
            for suffix in ('.svg', '.png'):
                (folder / f'{gone}{suffix}').unlink(missing_ok=True)
    if changed:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'pages.json').write_text(json.dumps({'doc': doc, 'pages': kept}, indent=1), encoding='utf-8')
    return changed


def sync_all(root: Path = DESKTOP) -> list[str]:
    """Bring every part that keeps a notebook up to date (every few seconds). Returns the parts that changed."""
    changed = []
    for path in storage.parts_with('handwriting'):
        try:
            if sync(path, root):
                changed.append(path)
        except OSError:
            continue
    return changed


def tell(paths: list[str]) -> None:
    """Open parts show their new pages."""
    for path in paths:
        for listener in list(listeners.get(path, ())):
            listener()
