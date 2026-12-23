"""The AI assistant on the board: a chat that can change the part on screen and the parts inside it.

PartAccess does the work (look, add and remove blocks, notes, figures, undo) and is plain Python.
make_tools() offers it to the AI as tools; AssistantPanel is the chat on the board (see PartPage in main.py).
"""
import asyncio
import json
import re
import time
from collections.abc import Callable
from html import escape
from pathlib import Path
from typing import Literal
from urllib.parse import quote
from xml.etree import ElementTree

from copilot import define_tool
from copilot.session_events import (AssistantMessageData, AssistantMessageDeltaData, SessionErrorData,
                                    SessionIdleData, SessionMode, ToolExecutionStartData)
from nicegui import background_tasks, ui
from pydantic import BaseModel, Field

import ai
import board as canvas
import desktop
import layers
import notes
import remarkable
import storage

EMPTY = {'nodes': [], 'edges': []}
VISION = {'.png', '.jpg', '.jpeg', '.webp', '.gif'}  # image types the AI can look at
COSTS = {'low': 'Low cost', 'medium': 'Medium cost', 'high': 'High cost', 'very_high': 'Very high cost'}
DIGITAL = '''Make the attached page digital: page {n} of my handwritten reMarkable notebook “{name}”.
1. Read it carefully, word by word. Write only what is on the page, in my words and order: no explanations or facts
   I didn't write. Fix only obvious spelling. Mark words you can't read as [?].
2. Draw each drawing or diagram again with make_drawing, as a clean, labeled figure with my labels.
3. Then add everything to the notes of this part with one write_notes (mode append), as clean Markdown: a heading
   for the page's topic, short paragraphs and lists, tables for grids, math as $...$ or $$...$$, and the line from
   make_drawing where each drawing belongs.
4. Tell me in one or two sentences what you added, and anything you couldn't read.'''
TO_BLOCKS = '''Turn the figure {name} (board node {node}) into blocks on this board.
1. Find out what it shows: look in the file with find_in_file and read_file for the layers or steps, their order and
   their sizes.
2. Add them with add_blocks as one connected flow: the closest layer types, with the figure's settings. Without
   after/before they go under everything. Don't change or remove the figure.
3. Tell me in two sentences what you built, and what the figure shows that blocks can't.'''
PART_HELP = ('Leave empty for the board the user is looking at. Or the name (or id) of a block or frame on it, '
             'to work inside that block’s own part; use "Block/Inner block" to go deeper.')
LayerKind = Literal[tuple(layers.LAYERS)]  # type: ignore[valid-type]


class ToolError(Exception):
    """Something the AI asked for can't be done. The message goes back to the AI."""


SVG = 'http://www.w3.org/2000/svg'
SVG_BANNED = {'script', 'foreignObject', 'iframe', 'object', 'embed', 'image', 'audio', 'video', 'a', 'animate',
              'animateMotion', 'animateTransform', 'set', 'handler', 'listener'}


def clean_svg(text: str) -> str:
    """A drawing the AI made, without anything that could run or load from the web."""
    try:
        drawing = ElementTree.fromstring(text.strip())
    except ElementTree.ParseError as error:
        raise ToolError(f'That is not valid SVG: {error}')
    if drawing.tag.rsplit('}', 1)[-1] != 'svg':
        raise ToolError('A drawing must be one <svg> element.')
    for parent in list(drawing.iter()):
        for child in list(parent):
            local = child.tag.rsplit('}', 1)[-1]
            if local in SVG_BANNED or (local == 'style' and re.search(r'@import|url\(\s*[\'"]?(?!#)', child.text or '')):
                parent.remove(child)
    for element in drawing.iter():
        for name, value in list(element.attrib.items()):
            local = name.rsplit('}', 1)[-1].lower()
            if local.startswith('on') or (local == 'href' and not value.startswith('#')) \
                    or re.search(r'url\(\s*[\'"]?(?!#)|javascript:', value, re.IGNORECASE):
                del element.attrib[name]
    ElementTree.register_namespace('', SVG)
    if not drawing.tag.startswith('{'):  # written without its namespace: a browser would not show it as a picture
        drawing.set('xmlns', SVG)
    box = (drawing.get('viewBox') or '').replace(',', ' ').split()
    if len(box) == 4:  # shown at the size it was drawn for, so its labels are readable
        drawing.set('width', box[2])
        drawing.set('height', box[3])
    return ElementTree.tostring(drawing, encoding='unicode')


# ---------- what the tools accept ----------

def part_field():
    return Field('', description=PART_HELP)


class PartParams(BaseModel):
    part: str = part_field()


class BlockSpec(BaseModel):
    kind: LayerKind = Field(description='The layer type.')
    name: str = Field('', description='Name on the block, also the name of its own part. Defaults to the type name.')
    params: dict[str, str | int | float] = Field(
        default_factory=dict,
        description='Only the settings that differ from the defaults, like {"heads": 8}. "auto" takes the input size.')


class AddBlocksParams(BaseModel):
    blocks: list[BlockSpec] = Field(description='The new blocks in flow order; each is connected to the next.')
    after: str = Field('', description='Id of the block they come after. They are inserted into the flow there: '
                                       'whatever came after it now comes after the last new block.')
    before: str = Field('', description='Id of the block they come before. With both after and before, '
                                        'they go between those two.')
    part: str = part_field()


class RemoveParams(BaseModel):
    ids: list[str] = Field(description='Ids of blocks, notes, images, figures or frames to remove. A block taken '
                                       'out of a chain is bridged: its input is connected to what came after it.')
    part: str = part_field()


class ChangeBlockParams(BaseModel):
    id: str = Field(description='Id of the block (or of a frame, to rename it).')
    name: str = Field('', description='New name. The block’s own part (notes, files, board) is renamed along.')
    kind: LayerKind | Literal[''] = Field('', description='New layer type; its settings start from the defaults.')
    params: dict[str, str | int | float] = Field(default_factory=dict,
                                                 description='Settings to change, like {"out_features": 512}.')
    part: str = part_field()


class LinkParams(BaseModel):
    source: str = Field(description='Id of the block the connection starts at.')
    target: str = Field(description='Id of the block it goes to.')
    part: str = part_field()


class NoteParams(BaseModel):
    text: str = Field(description='The note in Markdown, with math in $...$ or $$...$$.')
    near: str = Field('', description='Id of a block to put the note under.')
    color: Literal['yellow', 'green', 'blue', 'pink', 'purple', 'gray'] = 'yellow'
    part: str = part_field()


class VisualParams(BaseModel):
    title: str = Field(description='A short title; it also names the file.')
    html: str = Field(description='One complete, self-contained HTML document: inline CSS, JS and SVG, '
                                  'no outside URLs or libraries.')
    near: str = Field('', description='Id of a block to put the figure under.')
    replace_file: str = Field('', description='File name of an HTML figure of this part to replace, '
                                              'instead of making a new one.')
    part: str = part_field()


class WriteNotesParams(BaseModel):
    markdown: str = Field(description='Markdown, with math in $...$ or $$...$$.')
    mode: Literal['append', 'replace'] = Field('append', description='"append" adds to the end; "replace" rewrites '
                                                                     'all notes (the old version stays in history).')
    part: str = part_field()


class ReadFileParams(BaseModel):
    name: str = Field(description='File name in the part’s files, like "transformer_steps.html".')
    part: str = part_field()


class DrawingParams(BaseModel):
    title: str = Field(description='A short name, like "Parts of a violin". It names the file and describes the '
                                   'picture.')
    svg: str = Field(description='One complete <svg> with viewBox="0 0 800 H": shapes, paths and text only (no scripts, '
                                 'links, images or web fonts). Clean and labeled, like a textbook figure: labels 16 to '
                                 '20 px in #1d1d1f, lines 2 px, soft fills, room around everything.')
    part: str = part_field()


class FindParams(BaseModel):
    name: str = Field(description='File name in the part’s files, like "transformer_steps.html".')
    text: str = Field(description='Text to look for (not case-sensitive).')
    part: str = part_field()


class EditFileParams(BaseModel):
    name: str = Field(description='File name in the part’s files, like "transformer_steps.html".')
    old: str = Field(description='Text now in the file, exactly, long enough to be found only once.')
    new: str = Field(description='The text to put in its place.')
    part: str = part_field()


# ---------- what the AI may do ----------

class PartAccess:
    """Reads and changes the part on screen and the parts inside it, and can undo the last request's changes.

    on_change(path, what, new_ids) tells the page what changed ('board', 'notes' or 'files');
    log(icon, text) shows a line in the chat."""

    def __init__(self, path: str, on_change: Callable[[str, str, list[str]], None],
                 log: Callable[[str, str], None]) -> None:
        self.path = path
        self.on_change = on_change
        self.log = log
        self.begin()

    def begin(self) -> None:
        """Start a new request: what changes from now on can be undone together."""
        self.before: dict[str, dict] = {}  # each part as it was before its first change
        self.touched: set[str] = set()
        self.created: list[tuple[str, Path]] = []
        self.replaced: list[tuple[str, Path, str]] = []
        self.moved: list[tuple[str, str, str]] = []  # parts of renamed blocks: (old path, new path, old title)
        self.new_ids: list[str] = []

    @property
    def changed(self) -> bool:
        return bool(self.touched or self.created or self.replaced)

    # ---------- finding parts ----------

    def resolve(self, part: str) -> tuple[str, str]:
        """'' -> this part; 'Block name' or 'n3' -> that block's own part; 'A/B' -> deeper. Returns (path, title)."""
        path, title = self.path, storage.title(self.path)
        for name in [piece.strip() for piece in str(part or '').split('/') if piece.strip()]:
            board = storage.read_board(path) if storage.exists(path) else EMPTY
            node = canvas.find(board, name) or next(
                (node for node in board['nodes']
                 if node['type'] in {'layer', 'frame'} and canvas.name_of(node).lower() == name.lower()), None)
            if node is None or node['type'] not in {'layer', 'frame'}:
                raise ToolError(f'There is no block or frame “{name}” on the board of “{title}”.')
            path, title = canvas.child_path(path, canvas.name_of(node)), canvas.name_of(node)
        return path, title

    def _open(self, part: str) -> tuple[str, str, dict]:
        """A part to change (created if it is new), remembered first so it can be undone."""
        path, title = self.resolve(part)
        if path not in self.before:
            exists = storage.exists(path)
            self.before[path] = {'exists': exists, 'board': storage.read_board(path) if exists else None,
                                 'notes': storage.read_notes(path) if exists else ''}
        storage.ensure_part(path, title)
        return path, title, canvas.clean_board(storage.read_board(path)) or {'nodes': [], 'edges': []}

    def _save(self, path: str, board: dict, new_ids: list[str] = ()) -> None:
        storage.write_board(path, board, keep_history=path not in self.touched)  # the version before the AI
        self.touched.add(path)
        if path == self.path:
            self.new_ids += list(new_ids)
        self.on_change(path, 'board', list(new_ids))

    def _where(self, path: str, title: str) -> str:
        return '' if path == self.path else f' in “{title}”'

    @staticmethod
    def _report(board: dict, ids: list[str] = ()) -> str:
        """The shapes of the given blocks, and the problems left on the board."""
        status = layers.check(board)
        lines = []
        for node_id in ids:
            node = canvas.find(board, node_id)
            if node is not None and node['type'] == 'layer':
                info = status['nodes'].get(node_id, {})
                line = (f'{node_id} "{canvas.name_of(node)}": {", ".join(info.get("inputs", [])) or "no input"} -> '
                        f'{info.get("shape") or "?"}')
                if info.get('error'):
                    line += f'  PROBLEM: {info["error"]}'
                lines.append(line)
        problems = [f'{node_id} "{canvas.name_of(canvas.find(board, node_id))}": {info["error"]}'
                    for node_id, info in status['nodes'].items() if info.get('error')]
        lines.append('Problems on this board: ' + ('; '.join(problems) if problems
                                                   else 'none, every connected shape fits.'))
        return '\n'.join(lines)

    # ---------- the tools ----------

    def look(self, part: str = '') -> str:
        path, title = self.resolve(part)
        exists = storage.exists(path)
        board = (canvas.clean_board(storage.read_board(path)) or EMPTY) if exists else EMPTY
        lines = [f'Part “{title}”', canvas.summary(board)]
        if exists:
            inside = [(kid['title'], storage.contents(kid['path'])) for kid in storage.children(path)]
            inside = [f'{name} ({", ".join(sorted(found))})' for name, found in inside if found]
            if inside:
                lines.append('Blocks whose own part has content: ' + '; '.join(inside))
        text = storage.read_notes(path) if exists else ''
        lines.append(f'Notes ({len(text)} characters): ' + (text[:3000] if text.strip() else 'none yet'))
        if len(text) > 3000:
            lines.append('… (call read_notes for the rest)')
        files = ', '.join(file.name for file in storage.files(path)) if exists else ''
        lines.append('Files: ' + (files or 'none'))
        return '\n'.join(lines)

    def add_blocks(self, blocks: list[dict], after: str = '', before: str = '', part: str = '') -> str:
        if not blocks:
            raise ToolError('Give at least one block.')
        path, title, board = self._open(part)
        ids = canvas.add_chain(board, blocks, after or None, before or None)
        self._save(path, board, ids)
        where = ''
        if after and before:
            where = f' between {canvas.name_of(canvas.find(board, after))} and {canvas.name_of(canvas.find(board, before))}'
        elif after or before:
            where = f' {"after" if after else "before"} {canvas.name_of(canvas.find(board, after or before))}'
        self.log('add_circle', f'Added {", ".join(canvas.name_of(canvas.find(board, i)) for i in ids)}{where}'
                               f'{self._where(path, title)}')
        return f'Added {", ".join(ids)}.\n{self._report(board, ids)}'

    def remove(self, ids: list[str], part: str = '') -> str:
        path, title, board = self._open(part)
        names = [canvas.name_of(canvas.find(board, node_id)) for node_id in ids if canvas.find(board, node_id)]
        missing = [node_id for node_id in ids if canvas.find(board, node_id) is None]
        if not names:
            raise ToolError(f'Nothing with the ids {", ".join(ids)} is on this board.')
        canvas.remove(board, ids)
        self._save(path, board)
        self.log('remove_circle', f'Removed {", ".join(names)}{self._where(path, title)}')
        return (f'Removed {len(names)} item(s).' + (f' Not found: {", ".join(missing)}.' if missing else '')
                + '\n' + self._report(board))

    def change(self, node_id: str, name: str = '', kind: str = '', params: dict | None = None,
               part: str = '') -> str:
        path, title, board = self._open(part)
        node = canvas.find(board, node_id)
        if node is None:
            raise ToolError(f'There is no block with id “{node_id}”.')
        old_name = canvas.name_of(node)
        if kind or params:
            canvas.update_block(board, node_id, kind or None, params or None)
        if name:
            old_part = canvas.child_path(path, old_name)
            old_title = storage.title(old_part) if storage.exists(old_part) else None
            canvas.rename(board, path, node_id, name)
            new_part = canvas.child_path(path, canvas.name_of(node))
            if old_title is not None and not storage.exists(old_part) and storage.exists(new_part):
                self.moved.append((old_part, new_part, old_title))
        self._save(path, board)
        new_name = canvas.name_of(canvas.find(board, node_id))
        self.log('edit', f'Changed {old_name}' + (f' (now {new_name})' if new_name != old_name else '')
                 + self._where(path, title))
        return f'Changed {node_id}.\n{self._report(board, [node_id])}'

    def link(self, source: str, target: str, part: str = '', connected: bool = True) -> str:
        path, title, board = self._open(part)
        if connected:
            canvas.connect(board, source, target)
        elif not canvas.disconnect(board, source, target):
            raise ToolError(f'{source} and {target} are not connected.')
        self._save(path, board)
        names = f'{canvas.name_of(canvas.find(board, source))} → {canvas.name_of(canvas.find(board, target))}'
        self.log('link' if connected else 'link_off', f'{"Connected" if connected else "Disconnected"} {names}'
                                                       f'{self._where(path, title)}')
        return ('Connected.' if connected else 'Disconnected.') + '\n' + self._report(board, [target])

    def note(self, text: str, near: str = '', color: str = 'yellow', part: str = '') -> str:
        path, title, board = self._open(part)
        if near and canvas.find(board, near) is None:
            raise ToolError(f'There is no block with id “{near}”.')
        node_id = canvas.add_note(board, text, near or None, color)
        self._save(path, board, [node_id])
        self.log('sticky_note_2', f'Added a note{self._where(path, title)}')
        return f'Added the note {node_id}.'

    def visual(self, title: str, html: str, near: str = '', replace_file: str = '', part: str = '') -> str:
        text = html.strip()
        if '<' not in text:
            raise ToolError('A figure must be an HTML document.')
        if not text[:20].lower().startswith(('<!doctype', '<html')):
            text = (f'<!doctype html><html><head><meta charset="utf-8"><title>{escape(title)}</title></head>'
                    f'<body>{text}</body></html>')
        if len(text) > 600_000:
            raise ToolError('The figure is too big (over 600 KB). Make it simpler.')
        path, part_title, board = self._open(part)
        existing = storage.file_path(path, replace_file) if replace_file else None
        if replace_file and existing is None:
            raise ToolError(f'There is no file “{replace_file}” in this part.')
        if existing is not None:
            self.replaced.append((path, existing, existing.read_text(encoding='utf-8', errors='replace')))
        file = storage.write_text_file(path, existing.name if existing else f'{storage.slugify(title)}.html', text,
                                       replace=existing is not None)
        if existing is None:
            self.created.append((path, file))
        node_id = self._show_figure(path, board, file, near)
        self._save(path, board, [node_id])
        self.on_change(path, 'files', [])
        self.log('code', f'{"Updated" if existing else "Made"} the figure {file.name}{self._where(path, part_title)}')
        return f'Saved {file.name}; it is on the board as {node_id}.'

    @staticmethod
    def _show_figure(path: str, board: dict, file: Path, near: str = '') -> str:
        """The board node of an HTML figure, told to show its new version (or a new node). Returns its id."""
        url = f'/files/{path}/{quote(file.name)}'
        node = next((node for node in board['nodes'] if node['type'] == 'html'
                     and node['data'].get('url', '').split('?')[0] == url), None)
        if node is None:
            return canvas.add_media(board, {'media': 'html', 'url': url, 'name': file.name, 'kind': 'html'},
                                    near or None)
        node['data'] = {**node['data'], 'url': f'{url}?v={time.time_ns()}'}
        return node['id']

    def drawing(self, title: str, svg: str, part: str = '') -> str:
        clean = clean_svg(svg)
        path, part_title, _ = self._open(part)
        file = storage.write_text_file(path, f'{storage.slugify(title)}.svg', clean)
        self.created.append((path, file))
        self.on_change(path, 'files', [])
        self.log('draw', f'Drew {file.name}{self._where(path, part_title)}')
        alt = ' '.join(title.replace('[', '(').replace(']', ')').split())
        return (f'Saved {file.name}. Put this line in the notes where the drawing goes:\n'
                f'![{alt}](files/{quote(file.name)})')

    def _text_file(self, name: str, part: str) -> tuple[str, Path]:
        path, _ = self.resolve(part)
        file = storage.file_path(path, name) if storage.exists(path) else None
        if file is None:
            names = ', '.join(item.name for item in storage.files(path)) if storage.exists(path) else ''
            raise ToolError(f'There is no file “{name}”. Files: {names or "none"}.')
        if storage.kind(file) == 'pdf' or (storage.kind(file) == 'image' and file.suffix.lower() != '.svg'):
            raise ToolError('That file is not text. The user can attach photos to a message for you to see.')
        return path, file

    def find_in_file(self, name: str, text: str, part: str = '') -> str:
        _, file = self._text_file(name, part)
        content = file.read_text(encoding='utf-8', errors='replace')
        found = [match.start() for match in re.finditer(re.escape(text), content, re.IGNORECASE)]
        if not found:
            return f'“{text}” is not in {file.name}.'
        shown = []  # each place with what is around it (figures are often one long line)
        for at in found[:12]:
            line = content.count('\n', 0, at) + 1
            shown.append(f'line {line}: …{content[max(0, at - 250):at + len(text) + 250]}…')
        more = f'\n… and {len(found) - 12} more places' if len(found) > 12 else ''
        return f'{len(found)} place(s) in {file.name}:\n' + '\n---\n'.join(shown) + more

    def edit_file(self, name: str, old: str, new: str, part: str = '') -> str:
        path, file = self._text_file(name, part)
        text = file.read_text(encoding='utf-8', errors='replace')
        found = text.count(old) if old else 0
        if found != 1:
            raise ToolError('That text is not in the file: copy it exactly, with find_in_file.' if not found else
                            f'That text is in the file {found} times: include more around it, so it is found once.')
        _, part_title, board = self._open(part)
        self.replaced.append((path, file, text))
        storage.write_text_file(path, file.name, text.replace(old, new, 1), replace=True)
        if file.suffix.lower() in {'.html', '.htm'}:
            self._save(path, board, [self._show_figure(path, board, file)])
        self.on_change(path, 'files', [])
        self.log('edit', f'Changed {file.name}{self._where(path, part_title)}')
        return f'Changed {file.name}.'

    def read_notes(self, part: str = '') -> str:
        path, title = self.resolve(part)
        text = storage.read_notes(path) if storage.exists(path) else ''
        return text[:40000] if text.strip() else f'“{title}” has no notes yet.'

    def write_notes(self, markdown: str, mode: str = 'append', part: str = '') -> str:
        path, title, _ = self._open(part)
        old = storage.read_notes(path)
        text = markdown.strip() if mode == 'replace' else f'{old.rstrip()}\n\n{markdown.strip()}'.strip()
        storage.write_notes(path, text + '\n')
        self.touched.add(path)
        self.on_change(path, 'notes', [])
        self.log('notes', f'{"Rewrote" if mode == "replace" else "Added to"} the notes{self._where(path, title)}')
        return f'Saved the notes of “{title}” ({len(text)} characters).'

    def read_file(self, name: str, part: str = '') -> str:
        _, file = self._text_file(name, part)
        text = file.read_text(encoding='utf-8', errors='replace')
        if file.suffix.lower() == '.ipynb':
            try:
                cells = json.loads(text).get('cells', [])
                text = '\n\n'.join(''.join(cell.get('source', [])) for cell in cells)
            except ValueError:
                pass
        return text[:30000] + ('\n… (the file is longer)' if len(text) > 30000 else '')

    def undo(self) -> None:
        """Put back everything the last request changed."""
        for old_part, new_part, old_title in reversed(self.moved):  # renamed parts get their old names back
            if storage.exists(new_part) and not storage.exists(old_part):
                storage.move_part(new_part, old_part)
                storage.set_title(old_part, old_title)
        for path in self.touched:
            before = self.before[path]
            if not before['exists']:
                if storage.exists(path):
                    storage.trash(storage.part_dir(path))
            else:
                storage.write_board(path, before['board'], keep_history=True)
                storage.write_notes(path, before['notes'])
        for path, file, text in reversed(self.replaced):  # newest first, so the oldest version is what stays
            storage.write_text_file(path, file.name, text, replace=True)
        for path, file in self.created:
            if file.exists():
                storage.trash(file)
        for path in self.touched | {path for path, *_ in self.created + self.replaced}:
            for what in ('board', 'notes', 'files'):
                self.on_change(path, what, [])
        self.begin()


def make_tools(access: PartAccess) -> list:
    """PartAccess, offered to the AI as tools."""

    def run(action, *args, **kwargs) -> str:
        try:
            return action(*args, **kwargs)
        except (ToolError, ValueError) as error:
            access.log('error', str(error))
            return f'That did not work: {error}'
        except Exception as error:  # a bug: tell the AI instead of failing silently
            access.log('error', f'Something went wrong: {error}')
            return f'That did not work (internal error: {error}).'

    @define_tool(name='look_at_part', skip_permission=True,
                 description='Read a part: its board (blocks with ids, settings, input and output shapes, problems, '
                             'connections, frames, notes, images, figures), its notes and its files. '
                             'The part on screen is already in <context>.')
    async def look_at_part(params: PartParams) -> str:
        return run(access.look, params.part)

    @define_tool(name='add_blocks', skip_permission=True,
                 description='Add layer blocks in flow order. Give after and/or before to insert them into the flow; '
                             'they are placed, connected and checked automatically.')
    async def add_blocks(params: AddBlocksParams) -> str:
        return run(access.add_blocks, [block.model_dump() for block in params.blocks], params.after, params.before,
                   params.part)

    @define_tool(name='remove_items', skip_permission=True,
                 description='Remove blocks, notes, images, figures or frames. A removed block’s gap is closed.')
    async def remove_items(params: RemoveParams) -> str:
        return run(access.remove, params.ids, params.part)

    @define_tool(name='change_block', skip_permission=True,
                 description='Rename a block or frame, change a block’s layer type, or change its settings.')
    async def change_block(params: ChangeBlockParams) -> str:
        return run(access.change, params.id, params.name, params.kind, params.params, params.part)

    @define_tool(name='connect_blocks', skip_permission=True, description='Connect one block to another.')
    async def connect_blocks(params: LinkParams) -> str:
        return run(access.link, params.source, params.target, params.part, True)

    @define_tool(name='disconnect_blocks', skip_permission=True,
                 description='Remove the connection from one block to another.')
    async def disconnect_blocks(params: LinkParams) -> str:
        return run(access.link, params.source, params.target, params.part, False)

    @define_tool(name='add_note', skip_permission=True,
                 description='Put a sticky note on the board, under a block or under everything.')
    async def add_note(params: NoteParams) -> str:
        return run(access.note, params.text, params.near, params.color, params.part)

    @define_tool(name='make_visual', skip_permission=True,
                 description='Save an interactive HTML figure in the part’s files and show it on the board, '
                             'or replace an existing one.')
    async def make_visual(params: VisualParams) -> str:
        return run(access.visual, params.title, params.html, params.near, params.replace_file, params.part)

    @define_tool(name='read_notes', skip_permission=True, description='Read all notes of a part.')
    async def read_notes(params: PartParams) -> str:
        return run(access.read_notes, params.part)

    @define_tool(name='write_notes', skip_permission=True,
                 description='Add to the notes of a part, or rewrite them.')
    async def write_notes(params: WriteNotesParams) -> str:
        return run(access.write_notes, params.markdown, params.mode, params.part)

    @define_tool(name='read_file', skip_permission=True,
                 description='Read a text file of a part: an HTML figure, an SVG drawing, code or a notebook. '
                             'For a big file, use find_in_file instead.')
    async def read_file(params: ReadFileParams) -> str:
        return run(access.read_file, params.name, params.part)

    @define_tool(name='find_in_file', skip_permission=True,
                 description='Find text in a text file of a part (like a big HTML figure): the places, with line '
                             'numbers and the lines around them.')
    async def find_in_file(params: FindParams) -> str:
        return run(access.find_in_file, params.name, params.text, params.part)

    @define_tool(name='edit_file', skip_permission=True,
                 description='Change a text file of a part, like an HTML figure: replace one exact piece of it. '
                             'Find the piece first with find_in_file. The board shows the new version.')
    async def edit_file(params: EditFileParams) -> str:
        return run(access.edit_file, params.name, params.old, params.new, params.part)

    @define_tool(name='make_drawing', skip_permission=True,
                 description='Save a clean SVG drawing in the part’s files. It returns a Markdown line that shows the '
                             'drawing in the notes: put it in the notes with write_notes.')
    async def make_drawing(params: DrawingParams) -> str:
        return run(access.drawing, params.title, params.svg, params.part)

    return [look_at_part, add_blocks, remove_items, change_block, connect_blocks, disconnect_blocks, add_note,
            make_visual, read_notes, write_notes, read_file, find_in_file, edit_file, make_drawing]


def instructions() -> str:
    """What the AI is told before the chat starts. The first line says who it is."""
    kinds = '\n'.join(
        f'- {kind}: {layer.caption}: {layer.hint}. Settings: '
        + (', '.join(f'{key}={value}' for key, value in layer.params.items()) or 'none')
        + {'none': '. Starts a flow (has no input).', 'one': '.', 'many': '. Joins two or more inputs.'}[layer.inputs]
        for kind, layer in layers.LAYERS.items())
    return f'''You are the study assistant in StudyMap, a visual study app for deep learning.

The user learns a topic (like the Transformer or the Vision Transformer) on a board: blocks (ML layers) connected
left to right, sticky notes, images, HTML figures and frames. Every block or frame opens its own part with notes,
files and its own board, so the user can zoom from the big picture into details. Lines between blocks turn green when
the tensor shapes fit and red when they don't.

Each message starts with <context>: the part on screen, what is selected, its board (ids, settings, input and output
shapes, problems), its notes and files. Trust it. Call look_at_part for another part.

How to help:
- When the user asks for a change, make it with the tools. Don't only describe it.
- Insert blocks with add_blocks(after=..., before=...) so they are placed and wired into the flow. Don't leave new
  blocks unconnected unless asked.
- Never guess ids: a new block's id comes back from add_blocks, so wait for it before using it (for example in
  add_note near=...).
- After changing blocks, read the shape report in the tool result. Fix problems you caused; tell the user about
  problems you could not fix.
- Use real, standard architectures and sizes, and name the source when useful (like "ViT-B/16: patch 16, dim 768,
  12 heads").
- To build what is inside a block, work in its own part with part="Block name". Keep the board on screen tidy.
- Notes are Markdown. Math must be $...$ inline or $$...$$ on their own lines.
- Figures (make_visual): one complete HTML file with inline CSS, JS and SVG only: no outside URLs or libraries, no
  fetch, no localStorage (it runs in a sandboxed frame). Clean Apple-like look: system-ui font, white or #f5f5f7
  background, rounded cards, soft colors, #0071e3 for highlights. Make it interactive when that helps understanding
  (sliders, step buttons, hover). Keep it under 150 KB and readable at 560 × 400 pixels.
- To change part of an existing figure, use find_in_file and then edit_file on just that piece; rewrite a whole
  figure with make_visual(replace_file=...) only when it is small. When the user points at something in a figure,
  the message says what it is: find it in the file's source, then change it.
- Drawings in notes (make_drawing): a clean SVG like a textbook figure, with labels, arrows and soft colors; then put
  the line it returns into the notes.
- Removing or renaming changes the user's work: do it only when asked. The user can undo your changes.
- Answer in short, plain sentences and small lists: the user is a visual learner. End with one line saying what you
  changed.
- Photos the user attaches may be handwritten notes: read them carefully, and write clean notes when asked.

Layer types (type: name: what it does. default settings):
{kinds}
Shapes: sizes are numbers or letters (B batch, T tokens, N patches). A setting "auto" takes its size from the input.
'''


# ---------- the chat ----------

class AssistantPanel:
    """The AI chat on the right of the board (a sheet at the bottom on phones)."""

    def __init__(self, page) -> None:
        self.page = page
        self.access = PartAccess(page.path, page.ai_changed, self.activity)
        self.session = None
        self.model = storage.read_settings().get('model', '')
        self.busy = self.ready = self.started = False
        self.attached: list[Path] = []
        self.reply: ui.html | None = None  # the answer being written
        self.reply_text = ''
        self.dirty = False
        self.done: asyncio.Event | None = None
        self.undo_button: ui.button | None = None
        self.undone = False  # the user undid the AI's last changes
        self.pointed: dict | None = None  # a part of a figure the user pointed at, for the next message
        self.login: ai.SignIn | None = None  # signing in: waiting for the code to be entered on GitHub
        with ui.element('div').classes('sm-ai sm-glass') as self.root:
            with ui.row().classes('sm-ai-head w-full items-center no-wrap gap-1'):
                ui.icon('sym_r_auto_awesome').classes('sm-ai-spark')
                ui.label('Assistant').classes('sm-ai-title')
                ui.space()
                with ui.button(on_click=self.fill_models).props('flat dense no-caps').classes('sm-ai-model') \
                        .tooltip('AI model'):
                    self.model_label = ui.label(self.model or 'Model')
                    ui.icon('sym_r_expand_more')
                    self.model_menu = ui.menu().props('anchor="bottom right" self="top right"')
                ui.button(icon='sym_r_edit_square', on_click=self.new_chat).props('flat round dense') \
                    .classes('sm-ai-icon').tooltip('New chat')
                ui.button(icon='sym_r_close', on_click=self.close).props('flat round dense').classes('sm-ai-icon') \
                    .tooltip('Close')
            with ui.element('div').classes('sm-ai-scroll'):
                self.log_box = ui.element('div').classes('sm-ai-log')
            with ui.element('div').classes('sm-ai-compose'):
                self.chips = ui.row().classes('sm-ai-chips')
                with ui.row().classes('w-full items-end no-wrap gap-1'):
                    with ui.button(icon='sym_r_add_photo_alternate', on_click=self.fill_attach) \
                            .props('flat round dense').classes('sm-ai-icon').tooltip('Show the AI a photo of this part'):
                        self.attach_menu = ui.menu()
                    self.input = ui.textarea(placeholder='Ask, or tell me what to change…') \
                        .props('autogrow borderless dense rows=1').classes('sm-ai-input grow')
                    with ui.button(icon='sym_r_arrow_upward', on_click=self.send_or_stop) \
                            .props('round unelevated dense').classes('sm-ai-send') as self.send_button:
                        self.send_tip = ui.tooltip('Send')
            with ui.element('div').classes('sm-ai-typing') as self.dots:
                for _ in range(3):
                    ui.element('span')
            self.timer = ui.timer(0.15, self.flush, active=False)
        self.input.on('keydown.enter.exact.prevent', self.send_or_stop)
        self.dots.set_visibility(False)
        self.root.set_visibility(False)
        ui.context.client.on_delete(self.end_session)

    # ---------- opening and closing ----------

    def show(self, visible: bool) -> None:
        self.root.set_visibility(visible)
        if not visible:
            return
        if not self.started and not self.busy:
            self.welcome()
        if not self.ready:
            background_tasks.create(self.prepare(), name='studymap-ai-prepare')
        self.input.run_method('focus')

    def close(self) -> None:
        self.root.set_visibility(False)
        self.page.board.run_method('setAiOpen', False)

    async def prepare(self) -> bool:
        """Start Copilot, check the sign-in and pick the model."""
        if self.ready:
            return True
        try:
            state = await ai.status()
        except Exception as error:
            self.problem(f'Could not start GitHub Copilot: {error}')
            return False
        if not state['signed_in']:
            self.sign_in_card()
            return False
        try:
            available = await ai.models()
        except Exception:
            available = []
        self.model = ai.pick_model(available, self.model)
        self.model_label.set_text(next((model['name'] for model in available if model['id'] == self.model),
                                       self.model))
        self.ready = True
        return True

    def sign_in_card(self) -> None:
        self.started = False
        self.log_box.clear()
        installed = ai.cli() is not None
        with self.log_box, ui.column().classes('sm-ai-empty w-full items-center gap-2'):
            ui.icon('sym_r_key').classes('sm-ai-empty-icon')
            ui.label('Sign in once to use the AI').classes('sm-ai-empty-title')
            if installed:
                ui.label('The assistant runs with your GitHub Copilot account. GitHub opens in Chrome, where you '
                         'enter a short code.').classes('sm-ai-empty-text')
                ui.button('Sign in with GitHub', icon='sym_r_login', on_click=self.sign_in) \
                    .props('unelevated rounded no-caps')
            else:
                ui.label('First install GitHub Copilot CLI (in a terminal):').classes('sm-ai-empty-text')
                ui.label(ai.INSTALL_HINT).classes('sm-ai-code')
            ui.button('Check again', icon='sym_r_refresh', on_click=self.check_again).props('flat no-caps')

    async def sign_in(self, e) -> None:
        e.sender.props('loading')
        try:
            self.login = await ai.sign_in()
        except RuntimeError as error:
            self.problem(str(error))
            return
        finally:
            e.sender.props(remove='loading')
        desktop.copy_text(self.login.code)
        desktop.open_in_chrome(self.login.url)
        self.code_card(self.login)
        problem = await self.login.wait()
        self.login = None
        if problem:
            self.sign_in_card()
            self.problem(problem)
        else:
            await self.check_again()

    def code_card(self, login: ai.SignIn) -> None:
        """The code to enter on GitHub, while the app waits for you to approve it there."""
        self.log_box.clear()
        with self.log_box, ui.column().classes('sm-ai-empty w-full items-center gap-2'):
            ui.icon('sym_r_key').classes('sm-ai-empty-icon')
            ui.label('Enter this code on GitHub').classes('sm-ai-empty-title')
            ui.label(login.code).classes('sm-ai-device-code')
            ui.label('GitHub is open in Chrome, and the code is copied: paste it there, then tap Authorize.') \
                .classes('sm-ai-empty-text')
            with ui.row().classes('justify-center gap-1'):
                ui.button('Copy Code', icon='sym_r_content_copy', on_click=lambda: self.copy_code(login.code)) \
                    .props('flat rounded no-caps')
                ui.button('Open GitHub', icon='sym_r_open_in_new', on_click=lambda: desktop.open_in_chrome(login.url)) \
                    .props('flat rounded no-caps')
            with ui.row().classes('sm-ai-empty-text items-center gap-2'):
                ui.spinner(size='1.1em')
                ui.label('Waiting for GitHub…')
            ui.button('Cancel', on_click=login.cancel).props('flat rounded no-caps color=grey-8')

    @staticmethod
    def copy_code(code: str) -> None:
        desktop.copy_text(code)
        ui.clipboard.write(code)  # for a browser on another device
        ui.notify('Copied', timeout=1500)

    async def check_again(self) -> None:
        if await self.prepare():
            self.welcome()

    # ---------- the empty chat ----------

    def suggestions(self) -> list[str]:
        node = canvas.find(self.page.board_data, self.page.selected) if self.page.selected else None
        if node is not None and node['type'] in {'layer', 'frame'}:
            name = canvas.name_of(node)
            return [f'Explain “{name}” in its notes, with the math', f'Build the inside of “{name}” on its own board',
                    f'Make an interactive figure of “{name}”', f'What comes after “{name}” in a real model?']
        return ['Check the shapes and fix anything red', 'Explain this board in my notes, step by step',
                'Make an interactive figure of how data flows through this board', 'What is missing from this model?']

    def welcome(self) -> None:
        self.started = False
        self.log_box.clear()
        with self.log_box, ui.column().classes('sm-ai-empty w-full items-center gap-2'):
            ui.icon('sym_r_auto_awesome').classes('sm-ai-empty-icon')
            ui.label('Ask about this board, or tell me what to change').classes('sm-ai-empty-title')
            ui.label('I can add, remove and fix layers, write notes, and make interactive figures. '
                     'Tap a block first to talk about it.').classes('sm-ai-empty-text')
            with ui.column().classes('w-full gap-1 mt-1'):
                for text in self.suggestions():
                    ui.button(text, on_click=lambda text=text: self.ask(text)).props('flat no-caps align=left') \
                        .classes('sm-ai-suggest')

    # ---------- talking ----------

    async def send_or_stop(self) -> None:
        if self.busy:
            if self.session is not None:
                await self.session.abort()
            return
        text = (self.input.value or '').strip()
        if text:
            await self.ask(text)

    async def ask(self, text: str, files: list[Path] | None = None, shown: str = '',
                  pictures: list[str] | None = None) -> None:
        """Send a message. `files` are pictures for the AI (else the attached photos); `shown` is what the chat
        shows instead of `text`, and `pictures` the web addresses of the pictures it shows."""
        if self.busy:
            return
        self.set_busy(True)
        sent = False
        try:
            if not await self.ensure_session():
                return
            try:
                await self.page.notes_editor.flush()  # the AI reads the notes as they are on screen
            except TimeoutError:
                pass
            if not self.started:
                self.log_box.clear()
                self.started = True
            self.input.value = ''
            if files is None:
                files, self.attached = self.attached, []
                self.show_chips()
                pictures = [f'/files/{self.page.path}/{quote(file.name)}' for file in files]
            shown = shown or text
            self.user_bubble(shown, pictures or [])
            if self.undo_button is not None:
                self.undo_button.disable()
            self.access.begin()
            self.reply, self.reply_text, self.done = None, '', asyncio.Event()
            self.dots.set_visibility(True)
            self.timer.active = True
            attachments = [{'type': 'file', 'path': str(file)} for file in files]
            sent = True
            undone = '\n(The user pressed Undo: your previous changes were taken back.)' if self.undone else ''
            self.undone = False
            if self.pointed:  # the message is about a part of a figure
                part = self.pointed
                text = (f'I point at a part of the figure {part["name"]} (board node {part["node"]}). Its text: '
                        f'“{part["text"][:300]}”. Where it is: {part["path"]}. Its HTML on screen: '
                        f'{part["html"][:1500]}\nFind it in the file and change it as I ask: {text}')
                self.unpoint()
            await self.session.send(f'{self.context()}{undone}\n\n{text}', attachments=attachments or None,
                                    display_prompt=shown)
            await asyncio.wait_for(self.done.wait(), timeout=900)
        except asyncio.TimeoutError:
            self.problem('The AI took too long, so it was stopped.')
            await self.session.abort()
        except Exception as error:
            self.problem(f'Something went wrong: {error}')
        finally:
            self.timer.active = False
            self.flush()
            self.dots.set_visibility(False)
            self.set_busy(False)
            if sent and self.access.changed:
                self.undo_row()
            if sent and self.access.new_ids:
                self.page.board.highlight(self.access.new_ids)

    async def ensure_session(self) -> bool:
        if self.session is not None:
            return True
        if not await self.prepare():
            return False
        try:
            self.session = await ai.new_session(self.model, make_tools(self.access), instructions(), self.on_event)
        except Exception as error:
            self.problem(f'Could not start a chat: {error}')
            return False
        return True

    def context(self) -> str:
        """What is on screen, sent (hidden) with each message."""
        page = self.page
        node = canvas.find(page.board_data, page.selected) if page.selected else None
        trail = ' › '.join(storage.title(path) for path in storage.ancestors(page.path))
        text = storage.read_notes(page.path)
        return '\n'.join([
            '<context>',
            f'On screen: the part “{storage.title(page.path)}”' + (f', inside {trail}' if trail else '') + '.',
            f'Selected: {node["id"]} “{canvas.name_of(node)}” ({node["type"]}).' if node else 'Nothing is selected.',
            canvas.summary(page.board_data, page.status),
            'Notes of this part: ' + (notes.excerpt(text, 800) if text.strip() else 'none yet'),
            'Files of this part: ' + (', '.join(file.name for file in storage.files(page.path)) or 'none'),
            '</context>'])

    def on_event(self, event) -> None:
        if getattr(event, 'agent_id', None):
            return
        data = event.data
        if isinstance(data, AssistantMessageDeltaData):
            if data.delta_content:
                self.reply_text += data.delta_content
                self.dirty = True
        elif isinstance(data, AssistantMessageData):
            if (data.content or '').strip():
                self.reply_text, self.dirty = data.content, True
            self.end_reply()
        elif isinstance(data, ToolExecutionStartData):
            self.end_reply()
        elif isinstance(data, SessionErrorData):
            self.problem(data.message or 'The AI ran into a problem.')
        elif isinstance(data, SessionIdleData) and data.mode != SessionMode.AUTOPILOT:
            if self.done is not None:
                self.done.set()

    # ---------- the conversation ----------

    def flush(self) -> None:
        """Show the latest streamed text."""
        if not self.dirty:
            return
        self.dirty = False
        if not self.reply_text.strip():
            return
        if self.reply is None:
            with self.log_box:
                self.reply = ui.html('').classes('sm-ai-reply sm-notes nicegui-markdown')
        self.reply.set_content(notes.to_html(self.reply_text))

    def end_reply(self) -> None:
        self.flush()
        self.reply, self.reply_text = None, ''

    def user_bubble(self, text: str, pictures: list[str]) -> None:
        with self.log_box, ui.element('div').classes('sm-ai-user'):
            for url in pictures:
                ui.image(url).classes('sm-ai-user-photo')
            ui.label(text).classes('sm-ai-user-text')

    async def make_digital(self, page: dict, notebook: dict) -> None:
        """A handwritten page becomes clean notes, with its drawings as figures."""
        self.show(True)
        self.page.board.run_method('setAiOpen', True)
        name = notebook.get('name', 'notebook')
        await self.ask(DIGITAL.format(n=page['n'], name=name),
                       files=[remarkable.page_file(self.page.path, page['id'], '.png')],
                       shown=f'Make page {page["n"]} of “{name}” digital',
                       pictures=[f'/handwriting/{self.page.path}/{page["id"]}.svg?v={page["stamp"]}'])

    def point(self, part: dict) -> None:
        """You pointed at a part of a figure: what you write next is about that part."""
        self.pointed = part
        self.show(True)
        self.page.board.run_method('setAiOpen', True)
        self.show_chips()
        self.input.props('placeholder="What should change here?"')
        self.input.run_method('focus')

    def unpoint(self) -> None:
        self.pointed = None
        self.input.props('placeholder="Ask, or tell me what to change…"')
        self.show_chips()

    async def to_blocks(self, figure: dict) -> None:
        """Rebuild an HTML figure as blocks on the board."""
        self.show(True)
        self.page.board.run_method('setAiOpen', True)
        await self.ask(TO_BLOCKS.format(name=figure['name'], node=figure['node']), files=[],
                       shown=f'Turn “{figure["name"]}” into blocks')

    def activity(self, icon: str, text: str) -> None:
        self.end_reply()
        with self.log_box, ui.row().classes('sm-ai-act items-center no-wrap gap-2'
                                            + (' sm-ai-act-bad' if icon == 'error' else '')):
            ui.icon(f'sym_r_{icon}')
            ui.label(text)

    def problem(self, text: str) -> None:
        self.end_reply()
        self.started = True
        with self.log_box, ui.row().classes('sm-ai-act sm-ai-act-bad items-start no-wrap gap-2'):
            ui.icon('sym_r_error')
            ui.label(text).classes('whitespace-pre-wrap')

    def undo_row(self) -> None:
        with self.log_box, ui.row().classes('sm-ai-undo items-center no-wrap gap-2') as row:
            ui.label('These changes are on your board.').classes('grow')
            self.undo_button = ui.button('Undo', icon='sym_r_undo', on_click=lambda: self.undo(row)) \
                .props('flat dense no-caps')

    def undo(self, row: ui.row) -> None:
        self.access.undo()
        self.undone = True  # the AI hears about it with the next message
        row.clear()
        with row:
            ui.icon('sym_r_undo')
            ui.label('Undone: everything is back as it was.')
        self.undo_button = None

    def set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.send_button.props(f'icon={"sym_r_stop" if busy else "sym_r_arrow_upward"}')
        self.send_tip.set_text('Stop' if busy else 'Send')

    # ---------- models, photos and new chats ----------

    async def fill_models(self) -> None:
        self.model_menu.clear()
        try:
            available = await ai.models() if await self.prepare() else []
        except Exception:
            available = []
        with self.model_menu:
            if not available:
                ui.menu_item('Sign in to see the models').props('disable')
            for model in available:
                with ui.menu_item(on_click=lambda model=model: self.choose(model)) \
                        .classes('sm-ai-model-item' + (' sm-ai-model-on' if model['id'] == self.model else '')), \
                        ui.row().classes('w-full items-center no-wrap gap-4'):
                    ui.label(model['name']).classes('grow')
                    ui.label(COSTS.get(model.get('cost'), 'Copilot picks' if model['id'] == 'auto' else '')) \
                        .classes('sm-ai-cost')

    async def choose(self, model: dict) -> None:
        self.model = model['id']
        self.model_label.set_text(model['name'])
        settings = storage.read_settings()
        settings['model'] = self.model
        storage.write_settings(settings)
        if self.session is not None:
            try:
                await self.session.set_model(self.model)
            except Exception as error:
                self.problem(f'Could not switch the model: {error}')

    def fill_attach(self) -> None:
        self.attach_menu.clear()
        photos = [file for file in storage.files(self.page.path) if file.suffix.lower() in VISION]
        with self.attach_menu:
            if not photos:
                ui.menu_item('No photos in this part yet: add them under Photos & Files.').props('disable')
            for file in photos:
                with ui.menu_item(on_click=lambda file=file: self.attach(file)), \
                        ui.row().classes('items-center no-wrap gap-2'):
                    ui.image(f'/files/{self.page.path}/{quote(file.name)}').classes('sm-ai-thumb')
                    ui.label(file.name).classes('truncate')

    def attach(self, file: Path) -> None:
        if file not in self.attached:
            self.attached.append(file)
        self.show_chips()

    def show_chips(self) -> None:
        self.chips.clear()
        with self.chips:
            if self.pointed:
                label = ' '.join(self.pointed.get('text', '').split())[:40] or self.pointed.get('path', '').split(' > ')[-1]
                ui.chip(f'{self.pointed["name"]}: “{label}”', icon='sym_r_ads_click', removable=True,
                        on_value_change=self.unpoint).props('dense outline color=primary') \
                    .tooltip('The part of the figure you pointed at')
            for file in self.attached:
                ui.chip(file.name, icon='sym_r_image', removable=True,
                        on_value_change=lambda file=file: self.detach(file)).props('dense outline color=primary')

    def detach(self, file: Path) -> None:
        if file in self.attached:
            self.attached.remove(file)
        self.show_chips()

    async def new_chat(self) -> None:
        if self.busy:
            return
        await self.end_session()
        self.undo_button = None
        self.undone = False
        self.welcome()

    async def end_session(self) -> None:
        if self.login is not None:
            self.login.cancel()
        session, self.session = self.session, None
        if session is not None:
            try:
                await session.disconnect()
            except Exception:  # the runtime may already be gone
                pass
