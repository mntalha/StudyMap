"""StudyMap: study notes built around a big zoomable board for each topic, with an AI assistant.

Open it from its icon (`python main.py --shortcut` adds one), or run `python main.py`: it opens in its own window.
`python main.py --server` runs it without a window, at http://localhost:8080
"""
import desktop

desktop.log_to_file()  # opened from its icon there is no console; this must come before NiceGUI, which hides output

import json
import os
import sys
from datetime import datetime
from html import escape
from pathlib import Path
from urllib.parse import quote

from fastapi import HTTPException
from fastapi.responses import FileResponse
from nicegui import app, events, ui
from pygments.formatters import HtmlFormatter

import ai
import board as canvas
import layers
import notes
import storage
from assistant import AssistantPanel
from board import Board, clean_board, logic, preview_svg, typed

HOST = '127.0.0.1'  # this computer only; README.md explains how to open it on your phone
PORT = 8080
MAX_UPLOAD_MB = 200
HERE = Path(__file__).parent
DELETE = 'delete'  # a dialog answer
SANDBOXED = {'.html', '.htm', '.svg', '.xml', '.xhtml'}
ACCENT = '#0071e3'  # Apple blue
MARKS = ('notes', 'images', 'code', 'board')  # what a block's part holds, shown as small icons on the block
NOTE_COLORS = {'yellow': '#fff1b8', 'green': '#d4f5dd', 'blue': '#d6e8ff', 'pink': '#ffdce6', 'purple': '#e9ddff',
               'gray': '#ececf0'}
NOTES_HELP = '''
**Tips:** `**bold**` · `*italic*` · `# Heading` · `- list` · `` `code` `` · math: `$d_k$`, or `$$` lines around a big formula.
**Explain more:** after saving, select a sentence in your notes and tap *Explain more*.
Its explanation stays hidden behind a **+** after the sentence.
'''
BOARD_NOTE_HELP = '`**bold**` · `- list` · `` `code` `` · math: `$QK^T$`, or `$$` lines around a big formula.'

app.add_static_files('/static', HERE / 'static')
app.on_shutdown(ai.shutdown)
ui.add_head_html('<link rel="preload" href="/static/fonts/Inter.woff2" as="font" type="font/woff2" crossorigin>'
                 '<script src="/static/app.js"></script>', shared=True)
ui.add_css(HERE / 'flow' / 'style.css', shared=True)
ui.add_css(HERE / 'static' / 'style.css', shared=True)
ui.add_css(HtmlFormatter(nobackground=True).get_style_defs('.codehilite'), shared=True)


@app.get('/files/{path:path}/{name}')
def serve_file(path: str, name: str) -> FileResponse:
    """Send a part's file. HTML figures run in a sandbox, so their scripts can't touch the app or your notes."""
    try:
        file = storage.file_path(path, name)
    except ValueError:
        file = None
    if file is None:
        raise HTTPException(status_code=404)
    headers = {'X-Content-Type-Options': 'nosniff'}
    if file.suffix.lower() in SANDBOXED:
        headers['Content-Security-Policy'] = 'sandbox allow-scripts allow-popups allow-forms allow-modals allow-downloads'
    return FileResponse(file, headers=headers)


def file_url(path: str, file: Path) -> str:
    return f'/files/{path}/{quote(file.name)}'


def html_doc(path: str, file: Path) -> str:
    """An HTML figure's text, to show in a sandboxed frame. Its links point at its own folder."""
    text = file.read_text(encoding='utf-8', errors='replace')
    base = f'<base href="/files/{path}/" target="_blank">'
    head = text.lower().find('<head')
    if head == -1:
        return base + text
    end = text.find('>', head) + 1
    return text[:end] + base + text[end:]


CODE_LANGUAGES = {'.py': 'python', '.ipynb': 'python', '.cu': 'cuda', '.cpp': 'cpp', '.c': 'c', '.h': 'c',
                  '.js': 'javascript', '.ts': 'typescript', '.sh': 'bash', '.yaml': 'yaml', '.yml': 'yaml',
                  '.toml': 'toml'}


def code_markdown(file: Path, max_lines: int = 400) -> str:
    """A code file as a Markdown code block. A notebook shows its code cells."""
    text = file.read_text(encoding='utf-8', errors='replace')
    if file.suffix.lower() == '.ipynb':
        try:
            cells = json.loads(text).get('cells', [])
            text = '\n\n'.join(''.join(cell.get('source', [])) for cell in cells if cell.get('cell_type') == 'code')
        except ValueError:
            pass
    lines = text.split('\n')
    if len(lines) > max_lines:
        text = '\n'.join(lines[:max_lines]) + f'\n# … {len(lines) - max_lines} more lines: open the file to see them'
    fence = '````' if '```' in text else '```'
    return f'{fence}{CODE_LANGUAGES.get(file.suffix.lower(), "")}\n{text}\n{fence}'


def shorten(text: str, size: int = 90) -> str:
    text = ' '.join(text.split())
    return text if len(text) <= size else text[:size - 1] + '…'


def count(n: int, word: str) -> str:
    return f'{n} {word}' if n == 1 else f'{n} {word}s'


def shape_row(caption: str, shape: str) -> str:
    return f'<div class="sm-status sm-status-shape"><span>{caption}</span><code>{escape(shape)}</code></div>'


def status_row(kind: str, icon: str, text: str) -> str:
    return (f'<div class="sm-status sm-status-{kind}"><span class="material-symbols-rounded">{icon}</span>'
            f'<span>{escape(text)}</span></div>')


def header(back_label: str = '', back_url: str | None = None) -> None:
    """Top bar, like on an iPhone: a back button on the left and a way home on the right."""
    ui.colors(primary=ACCENT)
    with ui.header().classes('sm-navbar items-center no-wrap px-1'):
        if back_url:
            ui.button(shorten(back_label, 28), icon='sym_r_chevron_left', on_click=lambda: ui.navigate.to(back_url)) \
                .props('flat no-caps no-wrap').classes('sm-back')
        else:
            ui.label('StudyMap').classes('sm-brand')
        ui.space()
        if back_url:
            ui.button(icon='sym_r_home', on_click=lambda: ui.navigate.to('/')).props('flat round color=primary') \
                .tooltip('All topics')
        else:
            ui.button(icon='sym_r_settings', on_click=settings).props('flat round color=primary').tooltip('Settings')


def section_header(icon: str, title: str) -> ui.row:
    """The title row of a card. Buttons added to the returned row go on the right."""
    with ui.row().classes('w-full items-center no-wrap gap-2') as row:
        ui.icon(icon).classes('sm-section-icon')
        ui.label(title).classes('sm-section-title')
        ui.space()
    return row


async def ask(dialog: ui.dialog):
    """Show a dialog and wait for its answer (None if it was closed)."""
    answer = await dialog
    dialog.delete()
    return answer


async def confirm(question: str, detail: str = 'You can get it back from the .trash folder of your notes.') -> bool:
    with ui.dialog() as dialog, ui.card().classes('sm-alert items-center gap-1'):
        ui.label(question).classes('text-[17px] font-semibold')
        ui.label(detail).classes('sm-secondary text-sm')
        with ui.row().classes('w-full no-wrap gap-2 mt-3'):
            ui.button('Cancel', on_click=lambda: dialog.submit(False)).props('flat no-caps').classes('grow')
            ui.button('Move to Trash', color='negative', on_click=lambda: dialog.submit(True)) \
                .props('flat no-caps').classes('grow font-semibold')
    return bool(await ask(dialog))


def editor_dialog(title: str, on_save) -> tuple[ui.dialog, ui.element]:
    """A full-screen sheet: Cancel, the title and Save on top; two columns below (one on phones)."""
    with ui.dialog().props('maximized') as dialog, ui.card().classes('sm-sheet w-full p-0 gap-0'):
        with ui.row().classes('sm-sheet-bar w-full items-center no-wrap px-2'):
            ui.button('Cancel', on_click=lambda: dialog.submit(None)).props('flat no-caps')
            ui.label(title).classes('grow text-center text-[17px] font-semibold truncate')
            ui.button('Save', on_click=on_save).props('flat no-caps').classes('font-semibold')
        body = ui.element('div').classes('w-full grid grid-cols-1 md:grid-cols-2 gap-4 p-4')
    return dialog, body


@ui.page('/')
def home_page() -> None:
    header('', None)
    home()


@ui.refreshable
def home() -> None:
    with ui.column().classes('sm-page'):
        with ui.row().classes('w-full items-center no-wrap'):
            ui.label('Topics').classes('sm-large-title')
            ui.space()
            ui.button('New Topic', icon='sym_r_add', on_click=new_topic).props('unelevated rounded no-caps')
        if not storage.folder_chosen():
            folder_card()
        topics = storage.topics()
        if not topics:
            with ui.card().classes('sm-card w-full items-center text-center py-12 gap-2'):
                ui.icon('sym_r_dashboard').classes('sm-empty-icon')
                ui.label('Start with a topic, like “Transformer”.').classes('text-[19px] font-semibold')
                ui.label('List its main parts and you get a board with a block for each. Tap a block to add notes, '
                         'photos and files to that part.').classes('sm-secondary max-w-md')
        with ui.element('div').classes('w-full grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4'):
            for topic in topics:
                topic_card(topic)


def topic_card(topic: dict) -> None:
    """A topic as a card with a picture of its board, like a board in Freeform."""
    picture = preview_svg(clean_board(storage.read_board(topic['path'])) or {})
    with ui.card().classes('sm-card sm-topic gap-0').on('click', lambda: ui.navigate.to(f'/t/{topic["path"]}')):
        with ui.element('div').classes('sm-thumb w-full'):
            if picture:
                ui.html(picture).classes('sm-thumb-picture')
            else:
                ui.icon('sym_r_dashboard').classes('sm-empty-icon mx-auto')
        with ui.column().classes('px-4 pt-3 pb-4 gap-0'):
            ui.label(topic['title']).classes('text-[17px] font-semibold leading-snug')
            ui.label(f'{count(topic["parts"], "part")} · {count(topic["files"], "file")}') \
                .classes('sm-secondary text-[13px]')
            ui.label(datetime.fromtimestamp(topic['changed']).strftime('%d %b %Y')).classes('sm-tertiary text-[13px]')


# ---------- where your notes live ----------

def folder_card() -> None:
    """At the first start: where your notes are saved, with a way to choose another folder."""
    with ui.card().classes('sm-card sm-folder-card w-full gap-3'):
        with ui.row().classes('w-full items-center no-wrap gap-3'):
            ui.icon('sym_r_folder_special').classes('sm-folder-icon')
            with ui.column().classes('gap-0 min-w-0'):
                ui.label('Where should your notes live?').classes('text-[17px] font-semibold')
                ui.label(f'StudyMap saves everything as plain files in {storage.DATA}') \
                    .classes('sm-secondary text-sm break-all')
        with ui.row().classes('gap-2'):
            ui.button('Use This Folder', on_click=lambda: change_folder(storage.DATA)) \
                .props('unelevated rounded no-caps')
            ui.button('Choose Another…', on_click=lambda: change_folder()).props('flat rounded no-caps')


async def settings() -> None:
    with ui.dialog() as dialog, ui.card().classes('sm-settings w-full max-w-lg p-5 gap-3'):
        ui.label('Settings').classes('text-[22px] font-bold')
        ui.label('Notes folder').classes('sm-panel-caption')
        with ui.row().classes('sm-folder w-full items-center no-wrap gap-3'):
            ui.icon('sym_r_folder').classes('sm-folder-icon')
            ui.label(str(storage.DATA)).classes('grow min-w-0 break-all text-[15px]')
        ui.label('Your notes, boards and files are plain files there. Choose a folder in OneDrive to back them up.') \
            .classes('sm-secondary text-sm')
        with ui.row().classes('gap-2'):
            change = ui.button('Change…', icon='sym_r_drive_file_move', on_click=lambda: dialog.submit('change')) \
                .props('unelevated rounded no-caps')
            ui.button('Show in File Explorer', icon='sym_r_folder_open',
                      on_click=lambda: desktop.show_folder(storage.DATA)).props('flat rounded no-caps')
        if 'STUDYMAP_DATA' in os.environ:
            change.disable()
            ui.label('Set by STUDYMAP_DATA, so it can’t be changed here.').classes('sm-tertiary text-xs')
        with ui.row().classes('w-full justify-end'):
            ui.button('Done', on_click=lambda: dialog.submit(None)).props('flat no-caps')
    if await ask(dialog) == 'change':
        await change_folder()


async def change_folder(folder: Path | None = None) -> None:
    """Use another folder for your notes: Windows' folder picker in the app, a typed path in a browser."""
    old = storage.DATA
    if folder is None:
        folder = await (desktop.pick_folder(old) if desktop.has_window() else type_folder(old))
        if not folder:
            return
    try:
        result = storage.use_folder(Path(folder))
    except (OSError, ValueError) as error:
        ui.notify(f'That folder can’t be used: {error}', type='negative', multi_line=True)
        return
    message = f'Your notes are saved in {storage.DATA}'
    if result == 'copied':
        message += f'. A copy stays in {old}, as a backup.'
    elif result == 'opened':
        message = f'Opened the notes in {storage.DATA}'
    home.refresh()
    ui.notify(message, type='positive', multi_line=True, close_button=True, timeout=8000)


async def type_folder(start: Path) -> str | None:
    with ui.dialog() as dialog, ui.card().classes('w-full max-w-lg p-5 gap-3'):
        ui.label('Notes folder').classes('text-[17px] font-semibold')
        path = ui.input('Folder', value=str(start)).props('outlined autofocus').classes('w-full')
        with ui.row().classes('w-full justify-end gap-2'):
            ui.button('Cancel', on_click=lambda: dialog.submit(None)).props('flat no-caps')
            ui.button('Use', on_click=lambda: dialog.submit(path.value.strip())).props('unelevated rounded no-caps')
    return await ask(dialog)


async def new_topic() -> None:
    with ui.dialog() as dialog, ui.card().classes('w-full max-w-lg p-5 gap-3'):
        ui.label('New Topic').classes('text-[22px] font-bold')
        name = ui.input('Name', placeholder='e.g. Transformer').props('outlined autofocus').classes('w-full')
        parts = ui.textarea('Main parts, one per line (optional)',
                            placeholder='Tokenization\nEmbedding\nSelf-attention\nFeed-forward') \
            .props('outlined autogrow').classes('w-full')
        ui.label('Each part becomes a block on the board, connected left to right (its layer type is guessed '
                 'from the name). You can change everything later.').classes('sm-secondary text-sm')
        with ui.row().classes('w-full justify-end gap-2'):
            ui.button('Cancel', on_click=lambda: dialog.submit(None)).props('flat no-caps')
            ui.button('Create', on_click=lambda: dialog.submit(name.value.strip()) if name.value.strip()
                      else ui.notify('Please give the topic a name')).props('unelevated rounded no-caps')
    topic_name = await ask(dialog)
    if topic_name:
        slug = storage.create_topic(topic_name, parts.value.split('\n'))
        ui.navigate.to(f'/t/{slug}')


@ui.page('/t/{path:path}')
def part_page(path: str) -> None:
    path = path.strip('/')
    try:
        found = storage.exists(path)
    except ValueError:
        found = False
    if found:
        PartPage(path)
        return
    header('Topics', '/')
    with ui.column().classes('sm-page items-center pt-16'):
        ui.icon('sym_r_search_off').classes('sm-empty-icon')
        ui.label('This page does not exist.').classes('text-[19px] font-semibold')
        ui.link('Go to your topics', '/')


class PartPage:
    """One part: its board, notes and files. A topic is simply the top part."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.parent = storage.parent_path(path)
        self.board_data = clean_board(storage.read_board(path)) or {'nodes': [], 'edges': []}
        self.logic = logic(self.board_data)
        self.rev = 0  # counts the AI's changes, so older changes from the browser can't undo them
        self.status: dict = {}
        self.selected: str | None = None  # what the inspector shows: a node or connection id
        self.status_view: ui.html | None = None
        if self.parent:
            header(storage.title(self.parent), f'/t/{self.parent}')
        else:
            header('Topics', '/')
        ui.on('explain_edit', lambda e: self.edit_explanation(e.args))
        with ui.column().classes('sm-page sm-page-wide'):
            if self.parent:
                self.breadcrumbs()
            with ui.row().classes('w-full items-center no-wrap'):
                ui.label(storage.title(path)).classes('sm-large-title')
                ui.space()
                with ui.button(icon='sym_r_more_horiz').props('flat round color=primary'):
                    with ui.menu():
                        if not self.parent:
                            ui.menu_item('Rename Topic', on_click=self.rename)
                        ui.menu_item('Show in File Explorer',
                                     on_click=lambda: desktop.show_folder(storage.part_dir(self.path)))
                        ui.menu_item('Move to Trash', on_click=self.move_to_trash).classes('text-negative')
            self.board_section()
            self.notes_section()
            self.files_section()

    def breadcrumbs(self) -> None:
        """Where this part is: Topics › Transformer › Transformer block. Each step goes back there."""
        with ui.row().classes('sm-crumbs items-center no-wrap gap-0'):
            ui.link('Topics', '/').classes('sm-crumb')
            for above in storage.ancestors(self.path):
                ui.icon('sym_r_chevron_right').classes('sm-crumb-sep')
                ui.link(storage.title(above), f'/t/{above}').classes('sm-crumb')

    # ---------- board: blocks, connections, notes, images and figures on a big canvas ----------

    def child(self, name: str) -> str:
        return canvas.child_path(self.path, name)

    def node(self, node_id) -> dict | None:
        return canvas.find(self.board_data, node_id)

    def edge(self, edge_id) -> dict | None:
        return next((edge for edge in self.board_data['edges'] if edge['id'] == edge_id), None)

    name_of = staticmethod(canvas.name_of)

    def labels(self) -> set[str]:
        return {storage.slugify(self.name_of(node)) for node in self.board_data['nodes']
                if node.get('type') in {'layer', 'frame'}}

    def media_item(self, file: Path) -> dict:
        kind = storage.kind(file)
        return {'media': kind if kind in {'image', 'html'} else 'file', 'kind': kind,
                'url': file_url(self.path, file), 'name': file.name}

    def media(self) -> list[dict]:
        return [self.media_item(file) for file in storage.files(self.path)]

    def check(self) -> dict:
        """The shape checks, plus what each block's own part holds: marks, the start of its notes, its board."""
        status = layers.check(self.board_data)
        for node in self.board_data['nodes']:
            if node.get('type') not in {'layer', 'frame'}:
                continue
            child = self.child(self.name_of(node))
            found = storage.contents(child)
            if not found:
                continue
            info = status['nodes'].setdefault(node['id'], {})
            info['marks'] = [mark for mark in MARKS if mark in found]
            if 'notes' in found:
                info['excerpt'] = notes.excerpt(storage.read_notes(child))
            if 'board' in found:
                info['preview'] = preview_svg(clean_board(storage.read_board(child)) or {})
        return status

    def board_section(self) -> None:
        self.status = self.check()
        back = {'title': storage.title(self.parent), 'url': f'/t/{self.parent}'} if self.parent else None
        with ui.card().classes('sm-card sm-board-card w-full gap-2'):
            with section_header('sym_r_dashboard', 'Board'):
                ui.label('Tap a block to see its notes · double-click to open it').classes('sm-tertiary text-xs gt-xs')
            self.board = Board(self.board_data, self.status, layers.library(storage.read_presets()), self.media(),
                               self.path, back).classes('w-full')
            self.board.on('change', self.board_changed)
            self.board.on('select', lambda e: self.inspect(e.args))
            self.board.on('open', lambda e: self.open_node(e.args))
            self.board.on('edit', lambda e: self.edit_note(e.args))
            self.board.on('forget', lambda e: self.forget_preset(e.args))
            self.board.on('ai', lambda e: self.assistant.show(bool(e.args)))
            self.board.on('back', lambda: ui.navigate.to(f'/t/{self.parent}') if self.parent else None)
            with self.board:
                self.inspector = ui.element('div').classes('sm-inspector sm-glass')
                self.inspector.set_visibility(False)
                self.assistant = AssistantPanel(self)
                # files dropped or pasted onto the board are sent here (it stays out of sight)
                dropped = ui.upload(multiple=True, auto_upload=True, on_multi_upload=self.board_uploads) \
                    .classes('sm-offscreen')
            self.board.props['uploadUrl'] = dropped.props['url']
            self.orphans()

    @ui.refreshable_method
    def orphans(self) -> None:
        others = [kid for kid in storage.children(self.path) if not kid['on_map']]
        if others:
            with ui.row().classes('w-full items-center gap-1'):
                ui.label('Parts no longer on the board:').classes('sm-secondary text-sm')
                for kid in others:
                    ui.chip(kid['title'], icon='sym_r_link_off', color='grey-3',
                            on_click=lambda kid=kid: ui.navigate.to(f'/t/{kid["path"]}'))

    def board_changed(self, e: events.GenericEventArguments) -> None:
        if not isinstance(e.args, dict) or e.args.get('rev', 0) < self.rev:
            return  # sent before the AI's latest change reached the browser
        board = clean_board(e.args)
        if board is None:
            return
        storage.write_board(self.path, board)
        labels_before = self.labels()
        self.board_data = board
        if logic(board) != self.logic:  # not only moved: check the shapes again
            self.logic = logic(board)
            self.status = self.check()
            self.board.set_status(self.status)
            self.show_status()
        if self.labels() != labels_before:
            self.orphans.refresh()

    def ai_changed(self, path: str, what: str, new_ids: list[str]) -> None:
        """The AI changed a board, notes or files: show it."""
        if path == self.path:
            if what == 'board':
                self.board_data = clean_board(storage.read_board(self.path)) or {'nodes': [], 'edges': []}
                self.logic = logic(self.board_data)
                self.status = self.check()
                self.rev += 1
                self.board.set_board(self.board_data, self.rev, self.status)
                self.orphans.refresh()
                self.inspect(self.selected if self.node(self.selected) or self.edge(self.selected) else None)
            elif what == 'notes':
                self.notes_section.refresh()
            elif what == 'files':
                self.files_section.refresh()
                self.board.set_media(self.media())
        elif path.startswith(f'{self.path}/') and what in {'board', 'notes'}:
            # a part inside: its marks, notes and picture show on its block here
            self.status = self.check()
            self.board.set_status(self.status)
            if self.selected:
                self.inspect(self.selected)

    def set_data(self, node_id: str, changes: dict) -> None:
        node = self.node(node_id)
        if node is None:
            return
        node['data'].update(changes)
        self.board.update_node(node_id, changes)

    def set_param(self, node_id: str, key: str, text: str) -> None:
        node = self.node(node_id)
        if node is not None:
            self.set_data(node_id, {'params': {**node['data'].get('params', {}), key: typed(text)}})

    def set_kind(self, node_id: str, kind: str) -> None:
        node = self.node(node_id)
        if node is None or kind not in layers.LAYERS or node['data'].get('kind') == kind:
            return
        self.set_data(node_id, {'kind': kind, 'params': dict(layers.LAYERS[kind].params)})
        self.inspect(node_id)

    def rename_node(self, node_id: str, text: str) -> None:
        """Rename a block or frame. Its part (notes, files, board) is renamed along, unless another block shares it."""
        if canvas.rename(self.board_data, self.path, node_id, text):
            self.board.update_node(node_id, {'name': self.node(node_id)['data']['name']})

    def open_node(self, node_id) -> None:
        node = self.node(node_id)
        if node is None or node.get('type') not in {'layer', 'frame'}:
            return
        name = self.name_of(node)
        storage.ensure_part(self.child(name), name)
        self.board.remember(node_id)  # coming back selects this block again
        ui.navigate.to(f'/t/{self.child(name)}')

    async def edit_note(self, node_id) -> None:
        node = self.node(node_id)
        if node is None or node.get('type') != 'note':
            return
        original = node['data'].get('text', '')
        dialog, body = editor_dialog('Note', lambda: dialog.submit(editor.value))
        with body:
            with ui.column().classes('gap-1'):
                editor = ui.textarea(value=original, placeholder='Write a note…') \
                    .props('outlined autogrow autofocus').classes('w-full sm-code bg-white')
                ui.markdown(BOARD_NOTE_HELP).classes('sm-secondary text-xs')
            with ui.column().classes('gap-2'):
                ui.label('Preview').classes('sm-tertiary text-xs uppercase tracking-wide')
                with ui.card().classes('sm-card w-full'):
                    preview = ui.html(notes.to_html(original)).classes('sm-notes nicegui-markdown w-full')
        editor.on_value_change(lambda e: preview.set_content(notes.to_html(e.value)))
        answer = await ask(dialog)
        if answer is not None:
            self.set_data(node_id, {'text': answer, 'html': notes.to_html(answer)})

    async def board_uploads(self, e: events.MultiUploadEventArguments) -> None:
        """Files dropped or pasted onto the board: keep them with this part's files, then place them."""
        items = []
        for upload in e.files:
            file = storage.new_file_path(self.path, upload.name)
            await upload.save(file)
            items.append(self.media_item(file))
        self.board.place_files(items)
        self.board.set_media(self.media())
        self.files_section.refresh()

    def save_layer(self, node_id: str) -> None:
        node = self.node(node_id)
        if node is None:
            return
        storage.save_preset({'caption': self.name_of(node), 'kind': node['data'].get('kind', 'custom'),
                             'params': node['data'].get('params', {})})
        self.board.set_library(layers.library(storage.read_presets()))
        ui.notify(f'Saved “{self.name_of(node)}” to the Library, under My parts.', type='positive')

    def save_group(self, frame_id: str) -> None:
        """Save a frame with everything inside it to the Library, to reuse it on other boards."""
        frame = self.node(frame_id)
        if frame is None:
            return
        inside, ids = [], {frame_id}
        while True:  # what is inside, and inside that
            found = [node for node in self.board_data['nodes'] if node.get('parentNode') in ids and node['id'] not in ids]
            if not found:
                break
            inside += found
            ids |= {node['id'] for node in found}
        top = {key: value for key, value in frame.items() if key != 'parentNode'}
        template = {'nodes': [{**top, 'position': {'x': 0, 'y': 0}}, *inside],
                    'edges': [edge for edge in self.board_data['edges'] if edge['source'] in ids and edge['target'] in ids]}
        storage.save_preset({'caption': self.name_of(frame), 'template': template})
        self.board.set_library(layers.library(storage.read_presets()))
        ui.notify(f'Saved “{self.name_of(frame)}” with {count(len(inside), "item")} to the Library, under My parts.',
                  type='positive')

    def forget_preset(self, caption) -> None:
        storage.remove_preset(str(caption))
        self.board.set_library(layers.library(storage.read_presets()))

    # ---------- the inspector: a panel on the board for what you tapped ----------

    def inspect(self, item_id) -> None:
        self.selected = item_id
        self.status_view = None
        self.inspector.clear()
        node, edge = self.node(item_id), self.edge(item_id)
        self.inspector.set_visibility(bool(node or edge))
        with self.inspector:
            if edge:
                self.edge_panel(edge)
            elif node and node['type'] == 'layer':
                self.layer_panel(node)
            elif node and node['type'] == 'frame':
                self.frame_panel(node)
            elif node and node['type'] == 'note':
                self.note_panel(node)
            elif node:
                self.file_panel(node)

    def close_inspector(self) -> None:
        self.inspect(None)
        self.board.unselect()

    def panel_title(self, icon: str, caption: str, color: str) -> None:
        with ui.row().classes('w-full items-center no-wrap gap-2'):
            with ui.element('div').classes(f'sm-chip-icon fl-c-{color}'):
                ui.icon(f'sym_r_{icon}')
            ui.label(caption).classes('sm-panel-caption grow truncate')
            ui.button(icon='sym_r_close', on_click=self.close_inspector).props('flat round dense size=sm color=grey-7')

    def name_input(self, node: dict) -> None:
        name = ui.input('Name', value=node['data'].get('name', '')).props('dense outlined').classes('w-full')
        name.on('blur', lambda: self.rename_node(node['id'], name.value))
        name.on('keydown.enter', lambda: self.rename_node(node['id'], name.value))

    def buttons(self, node: dict, save_tip: str = '', on_save=None) -> None:
        with ui.row().classes('w-full items-center no-wrap gap-1'):
            ui.button('Open', icon='sym_r_open_in_full', on_click=lambda: self.open_node(node['id'])) \
                .props('unelevated rounded no-caps').classes('grow')
            if on_save:
                ui.button(icon='sym_r_bookmark_add', on_click=on_save).props('flat round color=primary').tooltip(save_tip)
            ui.button(icon='sym_r_delete', on_click=lambda: self.board.remove_node(node['id'])) \
                .props('flat round color=negative').tooltip('Remove from the board')

    def layer_panel(self, node: dict) -> None:
        data = node['data']
        layer = layers.LAYERS.get(data.get('kind'), layers.LAYERS['custom'])
        self.panel_title(layer.icon, layer.caption, layer.color)
        ui.label(layer.hint).classes('sm-secondary text-[13px] leading-snug')
        self.name_input(node)
        ui.select({kind: spec.caption for kind, spec in layers.LAYERS.items()}, label='Type', value=data.get('kind'),
                  on_change=lambda e: self.set_kind(node['id'], e.value)) \
            .props('dense outlined options-dense').classes('w-full')
        params = {**layer.params, **data.get('params', {})}
        if params:
            with ui.element('div').classes('sm-params w-full'):
                for key, value in params.items():
                    ui.input(key.replace('_', ' '), value=str(value),
                             on_change=lambda e, key=key: self.set_param(node['id'], key, e.value)).props('dense outlined')
        self.status_view = ui.html('').classes('w-full')
        self.show_status()
        self.part_preview(self.name_of(node))
        self.buttons(node, 'Save to the Library, under My parts', lambda: self.save_layer(node['id']))

    def frame_panel(self, node: dict) -> None:
        self.panel_title('crop_free', 'Frame', 'blue')
        ui.label('A group: drag blocks into it and they move with it. It can also mark a part of an image.') \
            .classes('sm-secondary text-[13px] leading-snug')
        self.name_input(node)
        ui.input('Repeats, like 12 for “×12”', value=str(node['data'].get('repeat', '')),
                 on_change=lambda e: self.set_data(node['id'], {'repeat': e.value.strip()[:6]})) \
            .props('dense outlined').classes('w-full')
        self.part_preview(self.name_of(node))
        self.buttons(node, 'Save the group to the Library, under My parts', lambda: self.save_group(node['id']))

    def note_panel(self, node: dict) -> None:
        self.panel_title('sticky_note_2', 'Note', 'yellow')
        current = node['data'].get('color', 'yellow')
        with ui.row().classes('gap-2 items-center'):
            for color, value in NOTE_COLORS.items():
                ui.button(on_click=lambda color=color: self.set_note_color(node['id'], color)) \
                    .props('round unelevated size=sm').style(f'background: {value} !important') \
                    .classes('sm-color-dot' + (' sm-color-on' if color == current else ''))
        with ui.row().classes('w-full items-center no-wrap gap-1'):
            ui.button('Edit', icon='sym_r_edit', on_click=lambda: self.edit_note(node['id'])) \
                .props('unelevated rounded no-caps').classes('grow')
            ui.button(icon='sym_r_delete', on_click=lambda: self.board.remove_node(node['id'])) \
                .props('flat round color=negative').tooltip('Remove from the board')

    def set_note_color(self, node_id: str, color: str) -> None:
        self.set_data(node_id, {'color': color})
        self.inspect(node_id)

    def file_panel(self, node: dict) -> None:
        data = node['data']
        icon, tip = {
            'image': ('image', 'Drag a corner to resize it. Put a Frame on it to name a part of the image.'),
            'html': ('code', 'Tap “Use” to click inside the figure, then “Done” to move it again.'),
        }.get(node['type'], ('draft', 'Double-click it on the board to open it.'))
        self.panel_title(icon, data.get('name', 'File'), 'gray')
        ui.label(tip).classes('sm-secondary text-[13px] leading-snug')
        with ui.row().classes('w-full items-center no-wrap gap-1'):
            ui.button('Open', icon='sym_r_open_in_new', on_click=lambda: ui.navigate.to(data['url'], new_tab=True)) \
                .props('unelevated rounded no-caps').classes('grow')
            ui.button(icon='sym_r_delete', on_click=lambda: self.board.remove_node(node['id'])) \
                .props('flat round color=negative').tooltip('Remove from the board (the file stays below)')

    def edge_panel(self, edge: dict) -> None:
        self.panel_title('arrow_right_alt', 'Connection', 'gray')
        ui.label(f'{self.name_of(self.node(edge["source"]))} → {self.name_of(self.node(edge["target"]))}') \
            .classes('text-[15px] font-semibold leading-snug')
        self.status_view = ui.html('').classes('w-full')
        self.show_status()
        ui.button('Remove Connection', icon='sym_r_link_off', on_click=lambda: self.board.remove_edge(edge['id'])) \
            .props('flat rounded no-caps color=negative')

    def show_status(self) -> None:
        """The check result in the inspector: the output shape, and whether it fits."""
        if self.status_view is None or self.status_view.is_deleted:
            return
        rows = []
        edge = self.edge(self.selected)
        if edge:
            info = self.status.get('edges', {}).get(edge['id'], {})
            state = info.get('state', 'unknown')
            if info.get('label'):
                rows.append(shape_row('Carries', info['label']))
            if state == 'ok':
                rows.append(status_row('good', 'check_circle', 'Fits the next block.'))
            elif state == 'bad':
                rows.append(status_row('bad', 'flag', info.get('message', '')))
            elif state == 'warn':
                warning = self.status.get('nodes', {}).get(edge['target'], {}).get('warning', '')
                rows.append(status_row('warn', 'error', warning))
            else:
                rows.append(status_row('none', 'help', 'The shape isn’t known yet: start the chain with an input '
                                                       '(Image, Text tokens or Tensor), and connect only layers.'))
        else:
            info = self.status.get('nodes', {}).get(self.selected, {})
            for shape in info.get('inputs', []):
                rows.append(shape_row('Input', shape))
            if info.get('shape'):
                rows.append(shape_row('Output', info['shape']))
            if info.get('error'):
                rows.append(status_row('bad', 'flag', info['error']))
            elif info.get('warning'):
                rows.append(status_row('warn', 'error', info['warning']))
            elif info.get('shape'):
                rows.append(status_row('good', 'check_circle', 'The shapes fit.'))
        self.status_view.set_content(''.join(rows))

    def part_preview(self, name: str) -> None:
        """What the block's own part holds, so its notes and photos show right here."""
        child = self.child(name)
        text = storage.read_notes(child) if storage.exists(child) else ''
        images = [file for file in storage.files(child) if storage.kind(file) == 'image'][:6]
        if text.strip():
            ui.html(notes.render(text)).classes('sm-notes nicegui-markdown sm-panel-notes w-full')
        if images:
            with ui.element('div').classes('sm-panel-photos w-full'):
                for file in images:
                    ui.image(file_url(child, file)).props('ratio=1 fit=cover')
        if not text.strip() and not images:
            ui.label('Nothing inside yet. Open it to write notes, add photos, or build its own board.') \
                .classes('sm-tertiary text-[13px] leading-snug')

    # ---------- notes ----------

    @ui.refreshable_method
    def notes_section(self) -> None:
        text = storage.read_notes(self.path)
        with ui.card().classes('sm-card w-full gap-3'):
            with section_header('sym_r_notes', 'Notes'):
                if text.strip():
                    ui.button('Explain More', icon='sym_r_add_comment', on_click=self.add_explanation) \
                        .props('flat no-caps').classes('sm-tinted') \
                        .tooltip('Select a sentence in your notes, then tap here')
                ui.button('Edit', icon='sym_r_edit', on_click=self.edit_notes).props('flat no-caps').classes('sm-tinted')
            if text.strip():
                ui.html(notes.render(text)).classes('sm-notes nicegui-markdown w-full')
            else:
                ui.label('No notes yet. Tap Edit to write some, or add photos of your handwritten notes below.') \
                    .classes('sm-secondary')

    async def edit_notes(self) -> None:
        original = storage.read_notes(self.path)
        dialog, body = editor_dialog(storage.title(self.path), lambda: dialog.submit(editor.value))
        with body:
            with ui.column().classes('gap-1'):
                editor = ui.textarea(value=original, placeholder='Write your notes here…') \
                    .props('outlined autogrow autofocus').classes('w-full sm-code bg-white')
                ui.markdown(NOTES_HELP).classes('sm-secondary text-xs')
            with ui.column().classes('gap-2'):
                ui.label('Preview').classes('sm-tertiary text-xs uppercase tracking-wide')
                with ui.card().classes('sm-card w-full'):
                    preview = ui.html(notes.render(original)).classes('sm-notes nicegui-markdown w-full')
        editor.on_value_change(lambda e: preview.set_content(notes.render(e.value)))
        answer = await ask(dialog)
        if answer is None:
            return
        changed_elsewhere = storage.read_notes(self.path) != original
        storage.write_notes(self.path, answer)
        if changed_elsewhere:
            ui.notify('These notes were also changed on another device. That version is kept in the .history folder of your notes.',
                      type='warning', multi_line=True)
        self.notes_section.refresh()

    async def ask_explanation(self, heading: str, value: str, can_delete: bool = False) -> str | None:
        with ui.dialog() as dialog, ui.card().classes('w-full max-w-xl p-5 gap-3'):
            ui.label(heading).classes('text-[17px] font-semibold')
            box = ui.textarea('Explanation or example', value=value).props('outlined autogrow autofocus') \
                .classes('w-full')
            ui.label('Markdown and math work here too, like $QK^T$.').classes('sm-secondary text-xs')
            with ui.row().classes('w-full items-center gap-2'):
                if can_delete:
                    ui.button('Delete', icon='sym_r_delete', color='negative',
                              on_click=lambda: dialog.submit(DELETE)).props('flat no-caps')
                ui.space()
                ui.button('Cancel', on_click=lambda: dialog.submit(None)).props('flat no-caps')
                ui.button('Save', on_click=lambda: dialog.submit(box.value)).props('unelevated rounded no-caps')
        return await ask(dialog)

    async def add_explanation(self) -> None:
        selected = await ui.run_javascript('return smTakeSelection()')
        if not selected:
            ui.notify('First select (highlight) a sentence in your notes, then tap "Explain more".', multi_line=True)
            return
        explanation = await self.ask_explanation(f'Explain more: “{shorten(selected)}”', '')
        if not explanation or not explanation.strip():
            return
        try:
            storage.write_notes(self.path, notes.add_explanation(storage.read_notes(self.path), selected, explanation))
        except ValueError:
            ui.notify('Could not find that text in your notes. Select plain words (not a formula), '
                      'or add the explanation with Edit.', type='warning', multi_line=True)
            return
        self.notes_section.refresh()
        ui.notify('Added. Tap the + after the sentence to see it.', type='positive')

    async def edit_explanation(self, key: str) -> None:
        current = notes.explanations(storage.read_notes(self.path)).get(key)
        if current is None:
            return
        answer = await self.ask_explanation('Edit explanation', current, can_delete=True)
        text = storage.read_notes(self.path)  # read again: it may have changed meanwhile
        if not answer or not answer.strip() or key not in notes.explanations(text):
            return
        if answer == DELETE:
            storage.write_notes(self.path, notes.remove_explanation(text, key))
        else:
            storage.write_notes(self.path, notes.set_explanation(text, key, answer))
        self.notes_section.refresh()

    # ---------- photos and files ----------

    @ui.refreshable_method
    def files_section(self) -> None:
        files = storage.files(self.path)
        with ui.card().classes('sm-card w-full gap-3'):
            section_header('sym_r_photo_library', 'Photos & Files')
            ui.upload(multiple=True, auto_upload=True, max_file_size=MAX_UPLOAD_MB * 1024 * 1024,
                      label='Add photos, PDFs or HTML figures', on_multi_upload=self.save_uploads,
                      on_rejected=lambda: ui.notify(f'Files over {MAX_UPLOAD_MB} MB were skipped.', type='warning')) \
                .props('flat').classes('w-full')
            images = [file for file in files if storage.kind(file) == 'image']
            if images:
                with ui.element('div').classes('w-full grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-3'):
                    for file in images:
                        ui.image(file_url(self.path, file)).props('ratio=1 fit=cover').classes('sm-photo') \
                            .on('click', lambda file=file: self.show_image(file))
            for file in (file for file in files if storage.kind(file) == 'html'):
                with ui.expansion(file.name, icon='sym_r_code', value=True).classes('sm-figure w-full'):
                    frame = ui.element('iframe').props('sandbox="allow-scripts allow-popups allow-forms allow-modals"') \
                        .classes('w-full h-[75vh] border-0 bg-white')
                    frame.props['srcdoc'] = html_doc(self.path, file)  # shown from its text: works in any browser
                    with ui.row().classes('w-full items-center px-3 py-1'):
                        ui.link('Open Full Screen', file_url(self.path, file), new_tab=True).classes('text-sm')
                        ui.space()
                        ui.button(icon='sym_r_delete', on_click=lambda file=file: self.delete_file(file)) \
                            .props('flat round dense color=grey-7').tooltip('Move to Trash')
            for file in (file for file in files if storage.kind(file) == 'code'):
                with ui.expansion(file.name, icon='sym_r_code').classes('sm-figure w-full'):
                    ui.html(notes.to_html(code_markdown(file))).classes('sm-notes nicegui-markdown w-full px-3')
                    with ui.row().classes('w-full items-center px-3 pb-1'):
                        ui.link('Open File', file_url(self.path, file), new_tab=True).classes('text-sm')
                        ui.space()
                        ui.button(icon='sym_r_delete', on_click=lambda file=file: self.delete_file(file)) \
                            .props('flat round dense color=grey-7').tooltip('Move to Trash')
            for file in (file for file in files if storage.kind(file) in {'pdf', 'other'}):
                with ui.row().classes('sm-file-row w-full items-center no-wrap gap-3'):
                    ui.icon('sym_r_picture_as_pdf' if storage.kind(file) == 'pdf' else 'sym_r_attach_file') \
                        .classes('sm-section-icon')
                    ui.link(file.name, file_url(self.path, file), new_tab=True).classes('grow truncate')
                    ui.button(icon='sym_r_delete', on_click=lambda file=file: self.delete_file(file)) \
                        .props('flat round dense color=grey-7').tooltip('Move to Trash')

    async def save_uploads(self, e: events.MultiUploadEventArguments) -> None:
        for upload in e.files:
            await upload.save(storage.new_file_path(self.path, upload.name))
        ui.notify(f'Added {count(len(e.files), "file")}. You can also place them on the board (Library → Files).',
                  type='positive', multi_line=True)
        self.files_section.refresh()
        self.board.set_media(self.media())

    async def show_image(self, file: Path) -> None:
        url = file_url(self.path, file)
        with ui.dialog().props('maximized') as dialog, ui.card().classes('w-full p-0 gap-0 bg-black text-white'):
            with ui.row().classes('w-full items-center no-wrap px-2 py-1'):
                ui.label(file.name).classes('text-sm truncate')
                ui.space()
                ui.button('Open Original', on_click=lambda: ui.navigate.to(url, new_tab=True)) \
                    .props('flat dense no-caps color=white')
                ui.button(icon='sym_r_delete', on_click=lambda: dialog.submit(DELETE)) \
                    .props('flat round dense color=white').tooltip('Move to Trash')
                ui.button(icon='sym_r_close', on_click=lambda: dialog.submit(None)).props('flat round dense color=white')
            ui.image(url).props('fit=contain').classes('w-full').style('height: calc(100dvh - 3rem)')
        if await ask(dialog) == DELETE:
            await self.delete_file(file)

    async def delete_file(self, file: Path) -> None:
        if await confirm(f'Move “{file.name}” to the trash?'):
            storage.trash(file)
            self.files_section.refresh()
            self.board.set_media(self.media())

    # ---------- the part itself ----------

    async def rename(self) -> None:
        with ui.dialog() as dialog, ui.card().classes('w-full max-w-md p-5 gap-3'):
            ui.label('Rename Topic').classes('text-[17px] font-semibold')
            name = ui.input('Name', value=storage.title(self.path)).props('outlined autofocus').classes('w-full')
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Cancel', on_click=lambda: dialog.submit(None)).props('flat no-caps')
                ui.button('Save', on_click=lambda: dialog.submit(name.value.strip())).props('unelevated rounded no-caps')
        new_name = await ask(dialog)
        if new_name:
            storage.set_title(self.path, new_name)
            ui.navigate.reload()

    async def move_to_trash(self) -> None:
        detail = 'You can get it back from the .trash folder of your notes.'
        if self.parent:
            detail += ' Its block stays on the board until you remove it there.'
        if await confirm(f'Move “{storage.title(self.path)}” and everything in it to the trash?', detail):
            storage.trash(storage.part_dir(self.path))
            ui.navigate.to(f'/t/{self.parent}' if self.parent else '/')


if __name__ in {'__main__', '__mp_main__'}:
    if '--shortcut' in sys.argv:
        for shortcut in desktop.add_shortcuts():
            print(f'Added {shortcut}')
        sys.exit()
    window = '--server' not in sys.argv and desktop.can_open_window()  # its own window, or only the server
    if window:
        app.native.window_args.update(maximized=True, min_size=(800, 560), text_select=True, background_color='#F5F5F7')
    ui.run(host=HOST, port=PORT if not window or desktop.port_free(HOST, PORT) else None, title='StudyMap',
           favicon=desktop.ICON, reload=False, show=False, native=window, window_size=(1360, 860) if window else None)
