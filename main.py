"""StudyMap: study notes built around a big zoomable board for each topic, with an AI assistant.

Open it from its icon (`python main.py --shortcut` adds one), or run `python main.py`: it opens in its own window.
`python main.py --server` runs it without a window, at http://localhost:8080
"""
import desktop

desktop.log_to_file()  # opened from its icon there is no console; this must come before NiceGUI, which hides output

import asyncio
import json
import os
import re
import secrets
import sys
from datetime import datetime
from html import escape
from pathlib import Path
from urllib.parse import quote, urlsplit

from fastapi import HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from nicegui import Client, app, background_tasks, core, events, run, ui
from pygments.formatters import HtmlFormatter
from starlette.middleware.trustedhost import TrustedHostMiddleware

import ai
import board as canvas
import connections
import envs
import layers
import notes
import remarkable
import screen_share
import storage
import sync
import tablet
import version
from assistant import AssistantPanel
from board import Board, clean_board, logic, preview_svg, typed
from lab import WORKER, BlockPage, LabPanel, block_of, notes_box
from live_page import LivePage

HOST = '127.0.0.1'  # this computer only; README.md explains how to open it on your phone
PORT = 8080
MAX_UPLOAD_MB = 200
HERE = Path(__file__).parent
DELETE = 'delete'  # a dialog answer
PLAIN = {'.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp', '.avif', '.ico', '.pdf'}  # pictures and PDFs: nothing runs
ACCENT = '#0071e3'  # Apple blue
MARKS = ('notes', 'images', 'code', 'board')  # what a block's part holds, shown as small icons on the block
NOTE_COLORS = {'yellow': '#fff1b8', 'green': '#d4f5dd', 'blue': '#d6e8ff', 'pink': '#ffdce6', 'purple': '#e9ddff',
               'gray': '#ececf0'}
NOTES_NODE = 'part-notes'  # the part's notes (notes.md, which the AI and Make Digital write) are this note on its board
BOARD_NOTE_HELP = '`**bold**` · `- list` · `` `code` `` · math: `$QK^T$`, or `$$` lines around a big formula.'
UPLOAD_TOKEN = secrets.token_urlsafe(16)  # pictures pasted into notes come with it, so other web pages can't add files
SHARE_STEPS = '''
1. Open the **reMarkable app** on this computer.
2. On the tablet, open a notebook, then **Share** (or **⋯ › Share**) › **Present with Screen Share**.
3. Click **Accept** in the reMarkable app. Your tablet shows up live in the reMarkable panel. Keep the Screen Share
   window open; it can stay behind other windows.
'''
TABLET_STEPS = '''
1. **Back up first.** Developer Mode erases the tablet once. Only files synced to the reMarkable cloud come back
   (without Connect: only files used in the last 50 days). The README says how to save every notebook first.
2. On the tablet: **Settings › General › Software**, tap the version, **Advanced › Developer mode**. It restarts
   empty; sign in again and let it sync.
3. Plug in the USB cable. The password is in **Settings › General › Help › About › Copyrights and licenses**
   (under GPLv3 Compliance). StudyMap uses it once to add its own key, and doesn't keep it.
'''

app.add_static_files('/static', HERE / 'static')
app.on_shutdown(ai.shutdown)

# Only ever answer as this computer (or your own devices through Tailscale, see README): a web page somewhere else
# can't reach StudyMap by pointing its own name at 127.0.0.1 (DNS rebinding).
LOCAL_HOSTS = ['127.0.0.1', 'localhost', '*.ts.net']
app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)


def local_origin(origin: str | None, *_) -> bool:
    """Whether a page may talk to StudyMap live (its socket): only StudyMap's own pages."""
    host = urlsplit(origin or '').hostname or ''
    return host in {'127.0.0.1', 'localhost'} or host.endswith('.ts.net')


core.sio.eio.cors_allowed_origins = local_origin
ui.add_head_html('<link rel="preload" href="/static/fonts/Inter.woff2" as="font" type="font/woff2" crossorigin>'
                 '<script src="/static/app.js"></script>', shared=True)
ui.add_css(HERE / 'flow' / 'style.css', shared=True)
ui.add_css(HERE / 'static' / 'style.css', shared=True)
ui.add_css(HtmlFormatter(nobackground=True).get_style_defs('.codehilite'), shared=True)


@app.get('/files/{path:path}/{name}')
def serve_file(path: str, name: str) -> FileResponse:
    """Send a part's file. Anything but a picture or a PDF (HTML figures, SVG, XML, code…) comes in a sandbox, so its
    scripts can't touch the app or your notes; other kinds of files are downloaded, not opened."""
    try:
        file = storage.file_path(path, name)
    except ValueError:
        file = None
    if file is None:
        raise HTTPException(status_code=404)
    headers = {'X-Content-Type-Options': 'nosniff'}
    if file.suffix.lower() not in PLAIN:
        headers['Content-Security-Policy'] = 'sandbox allow-scripts allow-popups allow-forms allow-modals allow-downloads'
    if storage.kind(file) == 'other':
        return FileResponse(file, headers=headers, filename=file.name, content_disposition_type='attachment')
    return FileResponse(file, headers=headers)


@app.get('/handwriting/{path:path}/{name}')
def serve_page(path: str, name: str) -> FileResponse:
    """A page from the reMarkable notebook kept in a part, drawn as a picture."""
    try:
        folder = (storage.part_dir(path) / 'handwriting').resolve()
    except ValueError:
        raise HTTPException(status_code=404)
    file = (folder / name).resolve()
    if file.parent != folder or file.suffix not in {'.svg', '.png'} or not file.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(file, headers={'X-Content-Type-Options': 'nosniff', 'Cache-Control': 'no-cache',
                                       'Content-Security-Policy': 'sandbox'})


async def watch_handwriting() -> None:
    """Every 2 seconds: new and changed reMarkable pages go into the parts that keep their notebook, and the page
    written on last (as the reMarkable app on this computer has it) shows on the right of every part."""
    rounds = 0
    while True:
        await asyncio.sleep(2)
        try:
            changed = await run.io_bound(remarkable.sync_all, tablet.root() or remarkable.DESKTOP)
            latest = {} if tablet.state['connected'] else await run.io_bound(remarkable.latest, remarkable.DESKTOP)
            app_open = live_state['app'] if rounds % 3 else await run.io_bound(desktop.remarkable_running)
        except Exception as error:  # keep watching; a bad page must not stop it
            print(f'Reading reMarkable pages failed: {error}')
            continue
        finally:
            rounds += 1
        remarkable.tell(changed or [])
        if (latest, app_open) != (live_state['page'], live_state['app']):
            live_state.update(page=latest, app=app_open)
            tell_live()


# The page you write on, shown live on the right of each part: from the tablet itself (Developer Mode), from the
# reMarkable app's Screen Share window (see screen_share.py), or else the page written on last as the reMarkable app
# on this computer has it (a few seconds after you write).
live_state: dict = {'page': {}, 'app': False}  # app: whether the reMarkable app is open
live_listeners: set = set()


def tell_live() -> None:
    for listener in list(live_listeners):
        try:
            listener()
        except Exception as error:  # a page that was just closed
            print(f'live listener failed: {error}')


def live_root() -> Path:
    return tablet.MIRROR if tablet.state['connected'] else remarkable.DESKTOP


def live_page() -> dict:
    """{'doc', 'page', 'name', 'n', 'pages', 'changed', 'stamp'} of the page to show live, or {}."""
    if not tablet.state['connected']:
        return live_state['page']
    state = tablet.state
    if not state['doc']:
        return {}
    return {key: state[key] for key in ('doc', 'page', 'name', 'n', 'pages', 'stamp')} | {'changed': state['stamp']}


def live_url(page: dict) -> str:
    return f'/live/page.svg?doc={page["doc"]}&page={page["page"]}&v={page["stamp"]}'


@app.get('/live/page.svg')
def live_page_picture(doc: str, page: str) -> Response:
    """The page shown live, as it was last saved."""
    if not re.fullmatch(r'[\w-]{1,64}', doc) or not re.fullmatch(r'[\w-]{1,64}', page):
        raise HTTPException(status_code=404)
    try:
        svg = remarkable.page_svg(*remarkable.read_page(live_root() / doc / f'{page}.rm'))
    except Exception:  # not copied yet, or being saved right now
        svg = remarkable.page_svg([], remarkable.PAPER)
    return Response(svg, media_type='image/svg+xml', headers={'X-Content-Type-Options': 'nosniff',
                                                              'Cache-Control': 'no-cache',
                                                              'Content-Security-Policy': 'sandbox'})


app.on_startup(lambda: background_tasks.create(watch_handwriting(), name='studymap-handwriting'))
app.on_startup(lambda: background_tasks.create(tablet.run_forever(), name='studymap-tablet'))


# ---------- Sync: your topics on every computer (sync.py) ----------

SYNC_VIEWS: set = set()  # each open page's Sync button, redrawn when a sync ends
SYNC_ON = os.environ.get('STUDYMAP_SYNC', '').lower() != 'off'  # off: for tests and CI


def tell_sync() -> None:
    for refresh in list(SYNC_VIEWS):
        try:
            refresh()
        except Exception:  # a page that was just closed
            SYNC_VIEWS.discard(refresh)


def to_every_page(message: str, reload: bool = False, kind: str = 'info') -> None:
    """Say something on every open page (and load them again: they show what an older sync had)."""
    for client in list(Client.instances.values()):
        if not client.has_socket_connection:
            continue
        with client:
            ui.notify(message, type=kind, multi_line=True, close_button=True, timeout=12000)
            if reload:
                ui.timer(2.5, ui.navigate.reload, once=True)


async def sync_now(update_app: bool = False) -> None:
    """The Sync button: send this computer's topics, bring in the other computers'. A new StudyMap on GitHub is shown
    first, and comes in only when you say Update."""
    if sync.state['update'] and not update_app:
        await offer_update(sync.state['update'])
        return
    job = asyncio.ensure_future(run.io_bound(sync.sync, True, True, update_app))
    await asyncio.sleep(0.1)
    tell_sync()  # “Syncing…”
    report = await job
    tell_sync()
    if report['ok'] is None:
        return
    if report['update']:
        await offer_update(report['update'])
    elif report['topics_changed']:
        to_every_page(report['message'] + ' Loading the pages again…', reload=True, kind='positive')
    else:
        ui.notify(report['message'], type='positive' if report['ok'] else 'warning', multi_line=True,
                  close_button=True, timeout=10000)


async def offer_update(update: dict) -> None:
    """A new StudyMap is on GitHub: what it brings, and Update (or Not Now)."""
    new = update.get('version') or ''
    with ui.dialog() as dialog, ui.card().classes('sm-settings w-full max-w-xl p-5 gap-3'):
        ui.label('Update StudyMap').classes('text-[22px] font-bold')
        ui.label((f'GitHub has StudyMap {new}; this computer has {version.VERSION}.' if new and new != version.VERSION
                  else 'GitHub has changes to StudyMap that this computer doesn’t have yet.') +
                 ' Your other computers’ topics come with it. StudyMap’s code runs on this computer, so it comes in '
                 'only when you say so. Afterwards, quit and open StudyMap again.').classes('sm-secondary text-sm')
        with ui.column().classes('sm-update-notes w-full gap-1'):
            if update.get('notes'):
                ui.html(notes.to_html(update['notes'])).classes('sm-notes nicegui-markdown w-full')
            else:
                for change in update.get('changes') or ['(no description)']:
                    ui.label(f'• {change}').classes('text-sm')
        with ui.row().classes('w-full justify-end gap-2'):
            ui.button('Not Now', on_click=lambda: dialog.submit(False)).props('flat no-caps')
            ui.button('Update StudyMap', icon='sym_r_download', on_click=lambda: dialog.submit(True)) \
                .props('unelevated rounded no-caps')
    if await ask(dialog):
        await sync_now(update_app=True)


async def keep_in_sync() -> None:
    """At the start: a full sync (your other computers' changes come in). Then, every few minutes: send the topics
    changed here (what came from elsewhere waits for the Sync button, so no open page changes under you)."""
    if not SYNC_ON or await run.io_bound(sync.where) is None:
        return
    report = await run.io_bound(sync.sync, True)
    tell_sync()
    if report['topics_changed'] or report['app_updated'] or report['update']:
        to_every_page(report['message'], reload=report['topics_changed'], kind='positive')
    while not (app.is_stopping or app.is_stopped):
        await asyncio.sleep(sync.AUTO_EVERY)
        await run.io_bound(sync.sync, False)
        tell_sync()


def sync_on_close() -> None:
    """Closing: send what changed here. (StudyMap's own updates come in at the next start, never while closing.)"""
    if SYNC_ON and sync.where() is not None and not sync.state['busy']:
        print(f'Sync on close: {sync.sync(take_in=False)["message"]}')


app.on_startup(lambda: background_tasks.create(keep_in_sync(), name='studymap-sync'))
app.on_shutdown(sync_on_close)


def sync_button() -> None:
    """The Sync button in the top bar: how your topics stand with GitHub. A click syncs now."""
    @ui.refreshable
    def button() -> None:
        label, tone = sync.summary()
        icon = {'busy': 'sync', 'warn': 'sync_problem', 'off': 'sync_disabled'}.get(tone, 'cloud_done')
        tip = sync.state['message'] if sync.state['ok'] is not None else \
            'Your topics on every computer: sends this computer’s changes to GitHub and brings in your other ' \
            'computers’ (it also runs by itself)'
        ui.button(label, icon=f'sym_r_{icon}', on_click=lambda: sync_now()) \
            .props('flat no-caps rounded dense').classes(f'sm-sync sm-sync-{tone}').tooltip(tip)

    button()
    SYNC_VIEWS.add(button.refresh)
    ui.context.client.on_delete(lambda: SYNC_VIEWS.discard(button.refresh))
    ui.timer(30, button.refresh)  # “Synced 5 min ago” moves on


# ---------- one StudyMap at a time: opening it again shows the window that is open ----------

INSTANCE = storage.APP_FOLDER / 'instance.json'  # {"pid", "url", "token"} of the StudyMap that is open
INSTANCE_TOKEN = secrets.token_urlsafe(16)


@app.post('/_studymap/show')
def show_window(request: Request) -> dict:
    """Another StudyMap was opened: it asks this one to come to the front, and closes."""
    if not secrets.compare_digest(request.headers.get('X-StudyMap', ''), INSTANCE_TOKEN):
        raise HTTPException(status_code=403)
    window = app.native.main_window
    if window is not None:
        window.restore()
        window.show()
        window.set_always_on_top(True)
        window.set_always_on_top(False)
    return {'app': 'StudyMap', 'version': version.VERSION}


def claim_instance() -> None:
    if not app.native.main_window or not app.urls:
        return
    storage.APP_FOLDER.mkdir(parents=True, exist_ok=True)
    INSTANCE.write_text(json.dumps({'pid': os.getpid(), 'url': sorted(app.urls)[0], 'token': INSTANCE_TOKEN}),
                        encoding='utf-8')


def release_instance() -> None:
    try:
        if json.loads(INSTANCE.read_text(encoding='utf-8')).get('pid') == os.getpid():
            INSTANCE.unlink()
    except (OSError, ValueError):
        pass


app.on_startup(lambda: asyncio.get_running_loop().call_later(2, claim_instance))  # once the window has its address
app.on_shutdown(release_instance)


# Screen Share: the reMarkable app shows the tablet's screen live; StudyMap copies it into the panel.
frame_listeners: set = set()  # open panels, told about each new frame


async def watch_screen_share() -> None:
    """About 4 times a second while a panel is open: a new frame from the Screen Share window, if it changed.
    Nothing but closing the app stops it: a capture that fails or hangs is simply tried again."""
    if not screen_share.supported():
        return
    while not (app.is_stopping or app.is_stopped):
        try:
            await look_at_screen_share()
        except asyncio.CancelledError:
            if app.is_stopping or app.is_stopped:
                raise
        except Exception as error:
            print(f'Screen Share capture failed: {error!r}')
            await asyncio.sleep(1)


async def look_at_screen_share() -> None:
    if not live_listeners:
        await asyncio.sleep(1.5)
        return
    seen = await asyncio.wait_for(run.io_bound(screen_share.look), timeout=5)
    if seen == 'state':
        tell_live()
    elif seen == 'frame':
        for listener in list(frame_listeners):
            try:
                listener()
            except Exception as error:  # a page that was just closed
                print(f'frame listener failed: {error}')
    sharing = screen_share.state['on'] and not screen_share.state['minimized']
    await asyncio.sleep(0.25 if sharing else 1.5)


def screen_url() -> str:
    return f'/live/screen.jpg?v={screen_share.state["n"]}'


@app.get('/live/screen.jpg')
def live_screen() -> Response:
    """The tablet's screen, as Screen Share shows it now."""
    picture = screen_share.jpeg()
    if not picture:
        raise HTTPException(status_code=404)
    return Response(picture, media_type='image/jpeg', headers={'Cache-Control': 'no-store',
                                                               'X-Content-Type-Options': 'nosniff'})


app.on_startup(lambda: background_tasks.create(watch_screen_share(), name='studymap-screen-share'))


@app.post('/upload/{path:path}')
async def upload_picture(path: str, request: Request, file: UploadFile) -> dict:
    """A picture pasted or dropped into the notes: saved in the part's files. Returns its file name."""
    if not secrets.compare_digest(request.headers.get('X-StudyMap', ''), UPLOAD_TOKEN):
        raise HTTPException(status_code=403)
    try:
        found = storage.exists(path)
    except ValueError:
        found = False
    if not found:
        raise HTTPException(status_code=404)
    target = storage.new_file_path(path, file.filename or 'picture.png')
    size = 0
    with target.open('wb') as out:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                break
            out.write(chunk)
    if size > MAX_UPLOAD_MB * 1024 * 1024:
        target.unlink()
        raise HTTPException(status_code=413)
    return {'name': target.name}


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


def ago(when: float) -> str:
    """'just now', '5 min ago', '3 h ago', or the date."""
    seconds = datetime.now().timestamp() - when
    if seconds < 60:
        return 'just now'
    if seconds < 3600:
        return f'{int(seconds // 60)} min ago'
    if seconds < 86400:
        return f'{int(seconds // 3600)} h ago'
    return datetime.fromtimestamp(when).strftime('%d %b %Y')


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
        sync_button()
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


async def confirm(question: str, detail: str = 'You can get it back from the .trash folder of your notes.',
                  action: str = 'Move to Trash') -> bool:
    with ui.dialog() as dialog, ui.card().classes('sm-alert items-center gap-1'):
        ui.label(question).classes('text-[17px] font-semibold')
        ui.label(detail).classes('sm-secondary text-sm')
        with ui.row().classes('w-full no-wrap gap-2 mt-3'):
            ui.button('Cancel', on_click=lambda: dialog.submit(False)).props('flat no-caps').classes('grow')
            ui.button(action, color='negative', on_click=lambda: dialog.submit(True)) \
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
    ui.on('topics_reordered', reorder_topics)


def reorder_topics(e) -> None:
    """A topic card was dragged to another place: number the topics in the new order."""
    paths = e.args[0] if e.args and isinstance(e.args[0], list) else e.args
    storage.order_topics([str(path) for path in paths or []])
    home.refresh()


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
        with ui.element('div').classes('sm-topics w-full'):
            for topic in topics:
                topic_card(topic)


def topic_card(topic: dict) -> None:
    """A topic as a card with a picture of its board, like a board in Freeform. Drag it to change the order."""
    picture = preview_svg(clean_board(storage.read_board(topic['path'])) or {})
    card = ui.card().classes('sm-card sm-topic gap-0').on('click', lambda: ui.navigate.to(f'/t/{topic["path"]}'))
    card._props.update({'data-path': topic['path'], 'data-name': storage.NUMBER_RE.sub('', topic['title']).strip()})
    with card:
        with ui.element('div').classes('sm-thumb w-full'):
            if picture:
                ui.html(picture).classes('sm-thumb-picture')
            else:
                ui.icon('sym_r_dashboard').classes('sm-empty-icon mx-auto')
        with ui.column().classes('px-4 pt-3 pb-4 gap-0'):
            ui.label(topic['title']).classes('sm-topic-title text-[17px] font-semibold leading-snug')
            ui.label(f'{count(topic["parts"], "part")} · {count(topic["files"], "file")}') \
                .classes('sm-secondary text-[13px]')
            ui.label(datetime.fromtimestamp(topic['changed']).strftime('%d %b %Y')).classes('sm-tertiary text-[13px]')


# ---------- where your notes live ----------

def folder_card() -> None:
    """Where your notes are saved, until that is settled: StudyMap's own topics folder syncs with GitHub."""
    old = storage.DATA != storage.TOPICS and storage.holds_notes(storage.DATA)
    with ui.card().classes('sm-card sm-folder-card w-full gap-3'):
        with ui.row().classes('w-full items-center no-wrap gap-3'):
            ui.icon('sym_r_folder_special').classes('sm-folder-icon')
            with ui.column().classes('gap-0 min-w-0'):
                ui.label('Move your notes into StudyMap, to have them on every computer?' if old else
                         'Where should your notes live?').classes('text-[17px] font-semibold')
                ui.label(f'They are in {storage.DATA}. In StudyMap’s topics folder they sync with GitHub (the copy '
                         'here stays, as a backup).' if old else
                         f'StudyMap saves everything as plain files in {storage.DATA}') \
                    .classes('sm-secondary text-sm break-all')
        with ui.row().classes('gap-2'):
            if old:
                ui.button('Move to StudyMap’s Topics', on_click=lambda: change_folder(storage.TOPICS)) \
                    .props('unelevated rounded no-caps')
                ui.button('Keep Them Here', on_click=lambda: change_folder(storage.DATA)).props('flat rounded no-caps')
            else:
                ui.button('Use This Folder', on_click=lambda: change_folder(storage.DATA)) \
                    .props('unelevated rounded no-caps')
            ui.button('Choose Another…', on_click=lambda: change_folder()).props('flat rounded no-caps')


async def settings() -> None:
    with ui.dialog() as dialog, ui.card().classes('sm-settings w-full max-w-lg p-5 gap-3'):
        with ui.row().classes('w-full items-center no-wrap'):
            ui.label('Settings').classes('text-[22px] font-bold grow')
            ui.button(f'About StudyMap {version.VERSION}', icon='sym_r_info', on_click=lambda: dialog.submit('about')) \
                .props('flat rounded no-caps dense').classes('sm-tinted')
        ui.label('Notes folder').classes('sm-panel-caption')
        with ui.row().classes('sm-folder w-full items-center no-wrap gap-3'):
            ui.icon('sym_r_folder').classes('sm-folder-icon')
            ui.label(str(storage.DATA)).classes('grow min-w-0 break-all text-[15px]')
        ui.label('Your notes, boards and files are plain files there. In StudyMap’s own topics folder they sync with '
                 'GitHub, so every computer with StudyMap has them; another folder keeps them on this computer only.') \
            .classes('sm-secondary text-sm')
        with ui.row().classes('gap-2'):
            change = ui.button('Change…', icon='sym_r_drive_file_move', on_click=lambda: dialog.submit('change')) \
                .props('unelevated rounded no-caps')
            ui.button(f'Show in {desktop.FILES_APP}', icon='sym_r_folder_open',
                      on_click=lambda: desktop.show_folder(storage.DATA)).props('flat rounded no-caps')
        if 'STUDYMAP_DATA' in os.environ:
            change.disable()
            ui.label('Set by STUDYMAP_DATA, so it can’t be changed here.').classes('sm-tertiary text-xs')
        ui.label('Topics on every computer').classes('sm-panel-caption mt-3')
        with ui.row().classes('sm-folder w-full items-center no-wrap gap-3'):
            ui.icon('sym_r_sync').classes('sm-folder-icon')
            ui.label(sync.state['message'] if sync.state['ok'] is not None else sync.summary()[0]) \
                .classes('grow min-w-0 text-[15px]')
        ui.label('Sync sends your topics to GitHub and brings in your other computers’ changes: when StudyMap opens, '
                 'every few minutes (sending only) and when it closes. A file changed on two computers keeps this '
                 'one’s version; the other is kept in the topics folder’s .history.').classes('sm-secondary text-sm')
        ui.button('Sync Now', icon='sym_r_sync', on_click=lambda: dialog.submit('sync')) \
            .props('unelevated rounded no-caps').classes('self-start')
        ui.label('reMarkable tablet').classes('sm-panel-caption mt-3')
        with ui.row().classes('sm-folder w-full items-center no-wrap gap-3'):
            ui.icon('sym_r_tablet').classes('sm-folder-icon')
            ui.label(tablet_status()).classes('grow min-w-0 text-[15px]')
        ui.label('With Developer Mode on your tablet, what you write shows up here at once. Without it, pages come '
                 'through the reMarkable app on this computer, a little after you write.').classes('sm-secondary text-sm')
        with ui.row().classes('gap-2'):
            ui.button('Connect Tablet…' if not tablet.configured() else 'Connect Again…', icon='sym_r_link',
                      on_click=lambda: dialog.submit('tablet')).props('unelevated rounded no-caps')
            if tablet.configured():
                ui.button('Forget Tablet', on_click=lambda: dialog.submit('forget')).props('flat rounded no-caps')
        ui.label('Python environment').classes('sm-panel-caption mt-3')
        with ui.row().classes('sm-folder w-full items-center no-wrap gap-3'):
            ui.icon('sym_r_deployed_code').classes('sm-folder-icon')
            ui.label(f'Blocks run in “{envs.chosen()["name"]}”').classes('grow min-w-0 text-[15px]')
        ui.label('Make your own environments and add libraries to them, to import in a block’s code.') \
            .classes('sm-secondary text-sm')
        ui.button('Environments & Libraries…', icon='sym_r_tune', on_click=lambda: dialog.submit('envs')) \
            .props('unelevated rounded no-caps').classes('self-start')
        with ui.row().classes('w-full justify-end'):
            ui.button('Done', on_click=lambda: dialog.submit(None)).props('flat no-caps')
    answer = await ask(dialog)
    if answer == 'change':
        await change_folder()
    elif answer == 'about':
        await about()
    elif answer == 'sync':
        await sync_now()
    elif answer == 'tablet':
        await connect_tablet()
    elif answer == 'envs':
        await envs.manager()
    elif answer == 'forget' and await confirm('Forget your tablet?', 'StudyMap stops connecting to it. You can '
                                              'connect it again any time.', 'Forget'):
        tablet.forget()


def tablet_status() -> str:
    if tablet.state['connected']:
        return f'Connected ({"USB cable" if tablet.state["address"] == tablet.USB else "Wi-Fi"}): writing shows live'
    if tablet.configured():
        return 'Set up. It connects when it is plugged in (or on the same Wi-Fi) and awake.'
    return 'Not connected'


CHECK_ICONS = {True: ('check_circle', 'good'), False: ('error', 'warn'), None: ('do_not_disturb_on', 'none')}


async def about() -> None:
    """What StudyMap is, its version, and each of its connections, checked."""
    with ui.dialog() as dialog, ui.card().classes('sm-settings w-full max-w-xl p-5 gap-3'):
        with ui.row().classes('w-full items-center no-wrap gap-2'):
            ui.label('About StudyMap').classes('text-[22px] font-bold grow')
            ui.label(f'Version {version.VERSION}').classes('sm-tag')
        ui.label('A desktop app for studying ML models on boards you can run. It is a window that shows StudyMap’s '
                 'engine, which runs on this computer only: no one else can open it. When the window says “Connection '
                 'lost”, that engine stopped (StudyMap was closed or restarted) or the computer slept: it reconnects '
                 'by itself, or open StudyMap again.').classes('sm-secondary text-sm')
        ui.label('Connections').classes('sm-panel-caption mt-2')
        rows = ui.column().classes('w-full gap-2')

        async def check() -> None:
            rows.clear()
            with rows:
                ui.label('Checking…').classes('sm-tertiary text-sm')
            found = await run.io_bound(connections.check_all, sorted(app.urls),
                                       WORKER.device if WORKER.alive() else '')
            rows.clear()
            with rows:
                for row in found:
                    icon, tone = CHECK_ICONS[row['state']]
                    with ui.row().classes(f'sm-check-row sm-check-{tone} w-full items-start no-wrap gap-3'):
                        ui.icon(f'sym_r_{icon}').classes('sm-check-icon')
                        with ui.column().classes('gap-0 min-w-0'):
                            ui.label(row['name']).classes('text-[15px] font-semibold')
                            ui.label(row['text']).classes('sm-secondary text-[13px] leading-snug break-words')

        with ui.row().classes('w-full items-center gap-2'):
            ui.button('Check Again', icon='sym_r_refresh', on_click=check).props('flat rounded no-caps') \
                .classes('sm-tinted')
            ui.button('What Changed in Each Version', icon='sym_r_history', on_click=lambda: dialog.submit('changes')) \
                .props('flat rounded no-caps').classes('sm-tinted')
            ui.space()
            ui.button('Done', on_click=lambda: dialog.submit(None)).props('flat no-caps')
        ui.timer(0.1, check, once=True)
    if await ask(dialog) == 'changes':
        await changelog()


async def changelog() -> None:
    """CHANGELOG.md: what changed in each version."""
    text = (HERE / 'CHANGELOG.md').read_text(encoding='utf-8') if (HERE / 'CHANGELOG.md').exists() else ''
    with ui.dialog().props('maximized') as dialog, ui.card().classes('sm-inside w-full p-0 gap-0'):
        with ui.row().classes('sm-sheet-bar w-full items-center no-wrap px-2 gap-2'):
            ui.button(icon='sym_r_close', on_click=dialog.close).props('flat round')
            ui.label('What changed in each version').classes('text-[17px] font-semibold')
        with ui.column().classes('sm-inside-body w-full items-center'):
            ui.html(notes.to_html(text or 'No CHANGELOG.md here.')).classes('sm-notes nicegui-markdown sm-changelog')
    dialog.open()
    await dialog


async def go_live() -> None:
    """The two ways to see your writing as you write: Screen Share (easy) and Developer Mode (advanced)."""
    with ui.dialog() as dialog, ui.card().classes('sm-settings w-full max-w-lg p-5 gap-3'):
        ui.label('See your writing live').classes('text-[22px] font-bold')
        with ui.column().classes('sm-option w-full gap-2'):
            with ui.row().classes('items-center no-wrap gap-2'):
                ui.icon('sym_r_screen_share').classes('sm-section-icon')
                ui.label('Screen Share').classes('text-[17px] font-semibold')
                ui.label('Easiest').classes('sm-tag')
            ui.markdown(SHARE_STEPS).classes('sm-steps text-sm')
            if desktop.remarkable_app() and not desktop.remarkable_running():
                ui.button('Open the reMarkable App', on_click=lambda: dialog.submit('app')) \
                    .props('unelevated rounded no-caps')
        with ui.column().classes('sm-option w-full gap-2'):
            with ui.row().classes('items-center no-wrap gap-2'):
                ui.icon('sym_r_developer_mode_tv').classes('sm-section-icon')
                ui.label('Developer Mode').classes('text-[17px] font-semibold')
                ui.label('Advanced').classes('sm-tag sm-tag-gray')
            ui.label('Every stroke, straight from the tablet over USB or Wi-Fi, without the reMarkable app. Turning '
                     'it on erases the tablet once, so back it up first.').classes('sm-secondary text-sm')
            ui.button('Set Up…', on_click=lambda: dialog.submit('tablet')).props('flat rounded no-caps') \
                .classes('sm-tinted self-start')
        with ui.row().classes('w-full justify-end'):
            ui.button('Done', on_click=lambda: dialog.submit(None)).props('flat no-caps')
    answer = await ask(dialog)
    if answer == 'app':
        desktop.open_remarkable()
        ui.notify('Opening the reMarkable app. Now start Screen Share on the tablet and click Accept.', multi_line=True)
    elif answer == 'tablet':
        await connect_tablet()


async def connect_tablet() -> None:
    with ui.dialog() as dialog, ui.card().classes('sm-settings w-full max-w-lg p-5 gap-3'):
        ui.label('Connect your reMarkable').classes('text-[22px] font-bold')
        ui.label('This is for Developer Mode only. To just see your writing live, Screen Share is easier: the '
                 'reMarkable panel › Go Live….').classes('sm-live-hint text-sm')
        ui.markdown(TABLET_STEPS).classes('sm-steps text-sm')
        address = ui.input('Address', value=tablet.USB).props('outlined dense').classes('w-full')
        password = ui.input('Password (from step 3)', password=True, password_toggle_button=True) \
            .props('outlined dense autofocus').classes('w-full')
        wifi = ui.checkbox('Also over Wi-Fi, so the cable isn’t needed later', value=True)
        problem = ui.label().classes('text-negative text-sm')
        with ui.row().classes('w-full justify-end gap-2'):
            ui.button('Cancel', on_click=lambda: dialog.submit(None)).props('flat no-caps')
            go = ui.button('Connect', on_click=lambda: connect()).props('unelevated rounded no-caps')

    async def connect() -> None:
        go.props('loading')
        result = await tablet.set_up(address.value, password.value, wifi.value)
        go.props(remove='loading')
        if result:
            problem.set_text(result)
        else:
            dialog.submit(True)

    if await ask(dialog):
        ui.notify('Connected. Open a notebook on your tablet and write: it shows up live in each part’s Handwriting.',
                  type='positive', multi_line=True, close_button=True, timeout=10000)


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
        self.sync_notes()
        self.rev = 0  # counts the AI's changes, so older changes from the browser can't undo them
        self.status: dict = {}
        self.selected: str | None = None  # what the inspector shows: a node or connection id
        self.status_view: ui.html | None = None
        if self.parent:
            header(storage.title(self.parent), f'/t/{self.parent}')
        else:
            header('Topics', '/')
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
                        ui.menu_item(f'Show in {desktop.FILES_APP}',
                                     on_click=lambda: desktop.show_folder(storage.part_dir(self.path)))
                        ui.menu_item('Move to Trash', on_click=self.move_to_trash).classes('text-negative')
            with ui.element('div').classes('sm-part'):  # the board (with the notes on it) and files; the reMarkable right
                with ui.element('div').classes('sm-part-board'):
                    self.board_section()
                    block = block_of(path)
                    if block:  # a block's own page: under its board, the block's run and code, to open when wanted
                        BlockPage(self.parent, block)
                with ui.element('div').classes('sm-part-side'):
                    self.remarkable_panel()
                with ui.element('div').classes('sm-part-files'):
                    self.files_section()
        refresh = self.kept_pages.refresh  # new pages from the tablet show up here
        remarkable.listeners.setdefault(path, set()).add(refresh)
        ui.context.client.on_delete(lambda: remarkable.listeners.get(path, set()).discard(refresh))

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
        if getattr(self, 'lab', None):
            self.lab.decorate(status)  # the last run's real numbers, on each block
        return status

    def board_section(self) -> None:
        self.lab = LabPanel(self)
        self.status = self.check()
        back = {'title': storage.title(self.parent), 'url': f'/t/{self.parent}'} if self.parent else None
        with ui.card().classes('sm-card sm-board-card w-full gap-2'):
            with section_header('sym_r_dashboard', 'Board'):
                ui.label('Tap a block to see its notes · double-click to open it').classes('sm-tertiary text-xs gt-xs')
            self.lab.bar()
            self.board = Board(self.board_data, self.status, layers.library(storage.read_presets()), self.media(),
                               self.path, back).classes('w-full')
            self.board.on('change', self.board_changed)
            self.board.on('select', lambda e: self.inspect(e.args))
            self.board.on('open', lambda e: self.open_node(e.args))
            self.board.on('edit', lambda e: self.edit_note(e.args))
            self.board.on('forget', lambda e: self.forget_preset(e.args))
            self.board.on('ai', lambda e: self.assistant.show(bool(e.args)))
            self.board.on('point', lambda e: self.assistant.point(e.args))
            self.board.on('toblocks', lambda e: self.assistant.to_blocks(e.args))
            self.board.on('runpicked', lambda e: self.lab.run_selected(e.args))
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
        if self.node(NOTES_NODE) and not canvas.find(board, NOTES_NODE):
            storage.write_notes(self.path, '')  # the Notes note was removed (the old notes stay in .history)
        self.board_data = board
        if logic(board) != self.logic:  # not only moved: check the shapes again
            self.logic = logic(board)
            self.status = self.check()
            self.board.set_status(self.status)
            self.show_status()
            self.lab.board_changed()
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
                self.lab.board_changed()
                self.inspect(self.selected if self.node(self.selected) or self.edge(self.selected) else None)
            elif what == 'notes':
                if self.sync_notes():
                    self.status = self.check()
                    self.rev += 1
                    self.board.set_board(self.board_data, self.rev, self.status)
            elif what == 'files':
                self.files_changed()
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
            self.set_data(node_id, {'text': answer, 'html': notes.to_html(answer, f'/files/{self.path}/')})
            if node_id == NOTES_NODE:
                storage.write_notes(self.path, answer)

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
        wide = bool(node and node['type'] == 'layer')  # a block's panel holds its code: it gets more room
        self.inspector.classes(add='sm-inspector-wide' if wide else '', remove='' if wide else 'sm-inspector-wide')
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
        """A block: its run first (what came in and out), then whether the shapes fit, your notes, and its settings."""
        data = node['data']
        layer = layers.LAYERS.get(data.get('kind'), layers.LAYERS['custom'])
        name = self.name_of(node)
        self.panel_title(layer.icon, name or layer.caption, layer.color)
        ui.label(layer.hint if name.lower() == layer.caption.lower() else f'{layer.caption} · {layer.hint}') \
            .classes('sm-secondary text-[13px] leading-snug')
        self.lab.block_section(node)
        self.status_view = ui.html('').classes('w-full')
        self.show_status()
        self.part_preview(name)
        params = {**layer.params, **data.get('params', {})}
        summary = ' · '.join(f'{key.replace("_", " ")} {value}' for key, value in params.items() if value not in ('', 'auto'))
        with ui.expansion('Name, type and settings', icon='sym_r_tune', caption=summary) \
                .props('dense').classes('sm-panel-settings w-full'):
            with ui.column().classes('w-full gap-2 pt-1'):
                self.name_input(node)
                ui.select({kind: spec.caption for kind, spec in layers.LAYERS.items()}, label='Type',
                          value=data.get('kind'), on_change=lambda e: self.set_kind(node['id'], e.value)) \
                    .props('dense outlined options-dense').classes('w-full')
                if params:
                    with ui.element('div').classes('sm-params w-full'):
                        for key, value in params.items():
                            ui.input(key.replace('_', ' '), value=str(value),
                                     on_change=lambda e, key=key: self.set_param(node['id'], key, e.value)) \
                                .props('dense outlined')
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
        """What the block's own part holds: its notes, written right here (they live in the part's notes.md), and its
        photos."""
        child = self.child(name)
        images = [file for file in storage.files(child) if storage.kind(file) == 'image'][:6] \
            if storage.exists(child) else []
        notes_box(lambda: storage.read_notes(child) if storage.exists(child) else '',
                  lambda text: self.save_block_notes(child, name, text), f'/files/{child}/', 'My notes',
                  'Write what you learn about this block…')
        if images:
            with ui.element('div').classes('sm-panel-photos w-full'):
                for file in images:
                    ui.image(file_url(child, file)).props('ratio=1 fit=cover')

    def save_block_notes(self, child: str, name: str, text: str) -> None:
        if text == (storage.read_notes(child) if storage.exists(child) else ''):
            return
        storage.ensure_part(child, name)
        storage.write_notes(child, text)
        self.status = self.check()  # the block shows the start of its notes
        self.board.set_status(self.status)

    # ---------- notes: one note on the board, kept in notes.md (which the AI and Make Digital write too) ----------

    def sync_notes(self) -> bool:
        """Show the part's notes as the Notes note on its board (added the first time there are any).
        Returns whether the board changed."""
        text = storage.read_notes(self.path)
        node = self.node(NOTES_NODE)
        if not text.strip() or (node is not None and node['data'].get('text') == text):
            return False
        html = notes.to_html(text, f'/files/{self.path}/')
        if node is None:
            x, y = canvas.free_spot(self.board_data, 460, 320)
            self.board_data['nodes'].append({'id': NOTES_NODE, 'type': 'note', 'position': {'x': x, 'y': y},
                                             'style': {'width': '460px'},
                                             'data': {'text': text, 'html': html, 'color': 'yellow'}})
        else:
            node['data'] = {**node['data'], 'text': text, 'html': html}
        storage.write_board(self.path, self.board_data)
        self.logic = logic(self.board_data)
        return True

    def files_changed(self) -> None:
        self.files_section.refresh()
        self.board.set_media(self.media())

    # ---------- the reMarkable, on the right: the page you write on (live), and the pages kept here ----------

    def remarkable_panel(self) -> None:
        with ui.card().classes('sm-card sm-side w-full gap-0'):
            with section_header('sym_r_stylus_note', 'reMarkable'):
                self.live_pill = ui.label().classes('sm-pill')
            with ui.column().classes('sm-side-live w-full') as self.live_area:
                self.live = LivePage().on('open', self.open_live_page)
                with ui.row().classes('w-full items-baseline no-wrap gap-2'):
                    self.live_title = ui.label().classes('sm-live-title truncate')
                    ui.space()
                    self.live_when = ui.label().classes('sm-tertiary text-xs whitespace-nowrap')
                with ui.row().classes('w-full no-wrap gap-2') as self.live_actions:
                    self.make_digital = ui.button('Make Digital', icon='sym_r_auto_awesome', on_click=self.digital_live) \
                        .props('unelevated rounded no-caps').classes('sm-digital grow') \
                        .tooltip('The AI writes this page into your notes as clean text, with its drawings as figures')
                    self.keep_live = ui.button('Keep Here', icon='sym_r_add', on_click=self.keep_open_notebook) \
                        .props('flat no-caps').classes('sm-tinted').tooltip('Keep this notebook’s pages in this part')
                with ui.row().classes('sm-live-hint w-full items-center no-wrap gap-3') as self.live_hint:
                    self.live_hint_text = ui.label().classes('grow')
                    self.open_app = ui.button('Open App', on_click=self.open_remarkable_app) \
                        .props('flat dense no-caps').classes('sm-tinted')
                    self.restore = ui.button('Restore', on_click=screen_share.restore) \
                        .props('flat dense no-caps').classes('sm-tinted')
                    self.go_live = ui.button('Go Live…', on_click=go_live).props('flat dense no-caps') \
                        .classes('sm-tinted').tooltip('See your writing as you write')
            with ui.column().classes('sm-side-empty w-full items-center text-center gap-2') as self.live_empty:
                ui.icon('sym_r_stylus_note').classes('sm-empty-icon')
                ui.label('Your reMarkable, live').classes('text-[17px] font-semibold')
                ui.label('Install the reMarkable app on this computer to see the page you write on here, or connect '
                         'the tablet itself.').classes('sm-secondary text-sm')
                ui.button('Go Live…', on_click=go_live).props('unelevated rounded no-caps')
            with ui.column().classes('sm-kept w-full gap-2'):
                self.kept_pages()
        self.mode = ''  # what the live sheet shows: 'screen' (Screen Share), 'page' (a saved page) or ''
        handlers = {'status': self.show_live, 'page': self.show_live, 'ink': self.live.ink}
        for kind, handler in handlers.items():
            tablet.listeners[kind].add(handler)
        live_listeners.add(self.show_live)
        frame_listeners.add(self.show_frame)

        def forget() -> None:
            for kind, handler in handlers.items():
                tablet.listeners[kind].discard(handler)
            live_listeners.discard(self.show_live)
            frame_listeners.discard(self.show_frame)

        ui.context.client.on_delete(forget)
        ui.timer(30, self.show_live)  # so "2 min ago" stays right
        self.show_live()

    def show_frame(self) -> None:
        if self.mode == 'screen':
            self.live.show(screen_url())

    def show_live(self) -> None:
        """The panel shows the tablet live (connected, or through Screen Share), or the page written on last, or how
        to start."""
        page = live_page()
        connected = tablet.state['connected']
        sharing = screen_share.state['on'] and not connected
        minimized = sharing and screen_share.state['minimized']
        app_installed = remarkable.DESKTOP.is_dir()
        anything = connected or sharing or bool(page) or app_installed or tablet.configured()
        self.live_empty.set_visibility(not anything)
        self.live_area.set_visibility(anything)
        if connected or (sharing and not minimized):
            pill, state = 'Live', 'live'
        elif live_state['app'] and not minimized:
            pill, state = 'Synced', 'sync'
        else:
            pill, state = 'Paused', 'off'
        self.live_pill.set_text(pill if anything else '')
        self.live_pill.classes(replace=f'sm-pill sm-pill-{state}' if anything else 'sm-pill')
        frame = bool(screen_share.jpeg())
        if sharing:
            self.mode = 'screen'
            self.live_title.set_text('Screen Share')
            self.live_when.set_text('Minimized' if minimized else 'Live from your tablet')
            self.live.show(screen_url() if frame else '', '' if frame else 'Waiting for your tablet’s screen…')
        elif page:
            self.mode = 'page'
            pages = f' of {page["pages"]}' if page.get('pages') else ''
            self.live_title.set_text(f'{page["name"]} · Page {page["n"]}{pages}')
            self.live_when.set_text('' if connected else f'Edited {ago(page["changed"])}')
            self.live.show(live_url(page), 'Nothing written on this page yet' if page.get('empty') else '')
        else:
            self.mode = ''
            blank = ('Open a notebook on your tablet' if tablet.state['ready'] else 'Getting your notebooks…') \
                if connected else 'No handwritten notebook yet'
            self.live_title.set_text(blank)
            self.live_when.set_text('')
            self.live.show('', blank)
        self.live_actions.set_visibility(sharing or bool(page))
        self.make_digital.set_visibility(frame if sharing else bool(page) and not page.get('empty'))
        kept = remarkable.linked(self.path)
        self.keep_live.set_visibility(not sharing and bool(page) and (not kept or kept['doc'] != page['doc']))
        if connected or (sharing and not minimized):
            hint = ''
        elif minimized:
            hint = 'The Screen Share window is minimized, so StudyMap can’t see it. Restore it: it can stay behind ' \
                   'other windows.'
        elif live_state['app']:
            hint = 'New writing comes in a few seconds after you write. To see it as you write, use Screen Share.'
        elif app_installed:
            hint = 'The reMarkable app is closed, so new writing can’t come in.'
        else:
            hint = 'Waiting for your tablet: plug it in or wake it up.'
        self.live_hint.set_visibility(bool(hint))
        self.live_hint_text.set_text(hint)
        self.open_app.set_visibility(not connected and not sharing and not live_state['app']
                                     and desktop.remarkable_app() is not None)
        self.restore.set_visibility(minimized)
        self.go_live.set_visibility(not connected and not sharing and live_state['app'])

    async def open_remarkable_app(self) -> None:
        if not desktop.open_remarkable():
            ui.notify('The reMarkable app isn’t installed. Get it at my.remarkable.com.', type='warning')
            return
        live_state['app'] = True
        tell_live()
        ui.notify('Opening the reMarkable app. Keep it open: your writing comes in a few seconds after you write.',
                  multi_line=True)

    async def digital_live(self) -> None:
        """Make Digital on what the live sheet shows."""
        if self.mode == 'screen':
            screen = screen_share.picture()
            if screen is None:
                return
            picture = storage.APP_FOLDER / 'live' / 'screen.png'
            picture.parent.mkdir(parents=True, exist_ok=True)
            await run.io_bound(screen.save, picture)
            await self.assistant.make_digital(
                'what is on my reMarkable’s screen right now (a picture of the tablet’s screen: leave out its own '
                'buttons and menus)', 'the reMarkable screen', picture, screen_url())
            return
        page, root = live_page(), live_root()
        if not page:
            return
        try:
            lines, paper = await run.io_bound(remarkable.read_page, root / page['doc'] / f'{page["page"]}.rm')
        except Exception:  # being saved right now
            ui.notify('This page is being saved right now. Try again in a moment.')
            return
        if not lines:
            ui.notify('This page is still empty.')
            return
        picture = storage.APP_FOLDER / 'live' / f'{page["page"]}.png'
        picture.parent.mkdir(parents=True, exist_ok=True)
        await run.io_bound(remarkable.page_png, lines, paper, picture)
        await self.assistant.make_digital(f'page {page["n"]} of my handwritten reMarkable notebook “{page["name"]}”',
                                          f'page {page["n"]} of “{page["name"]}”', picture, live_url(page))

    async def open_live_page(self) -> None:
        if self.mode == 'screen':
            shown = [{'url': screen_url(), 'title': 'Screen Share'}]
        elif self.mode == 'page':
            page = live_page()
            shown = [{'url': live_url(page), 'title': f'{page["name"]} · Page {page["n"]}'}] if page else []
        else:
            shown = []
        if shown and await self.view_pages(shown, 0):
            await self.digital_live()

    @ui.refreshable_method
    def kept_pages(self) -> None:
        notebook = remarkable.linked(self.path)
        with ui.row().classes('w-full items-center no-wrap gap-2'):
            ui.label('Kept in this part').classes('sm-panel-caption')
            ui.space()
            with ui.button(icon='sym_r_more_horiz').props('flat round dense color=primary'):
                with ui.menu():
                    ui.menu_item('Keep Another Notebook…' if notebook else 'Keep a Notebook Here…',
                                 on_click=self.choose_notebook)
                    if notebook:
                        ui.menu_item('Stop Keeping It Here', on_click=self.stop_keeping).classes('text-negative')
        if not notebook:
            ui.label('No notebook yet. Keep one here, and its pages stay with this part.') \
                .classes('sm-tertiary text-[13px] leading-snug')
            return
        kept = remarkable.pages(self.path)
        ui.label(f'{notebook["name"]} · {count(len(kept), "page")}').classes('text-[15px] font-medium truncate w-full')
        if not kept:
            ui.label('Its pages come in a moment…').classes('sm-secondary text-sm')
            return
        with ui.element('div').classes('sm-strip w-full'):
            for page in kept:
                with ui.element('div').classes('sm-page-thumb').on('click', lambda page=page: self.show_page(page)):
                    thumb = ui.element('img')  # attributes set one by one: never parsed from a string
                    thumb._props.update({'src': f'/handwriting/{self.path}/{quote(page["id"])}.svg?v={page["stamp"]}',
                                         'loading': 'lazy', 'alt': f'Page {page["n"]}', 'draggable': 'false'})
                    ui.label(str(page['n'])).classes('sm-page-number')

    async def choose_notebook(self) -> None:
        root = live_root()
        books = await run.io_bound(remarkable.notebooks, root)
        if not books:
            ui.notify('No reMarkable notebooks found. Open the reMarkable app on this computer, or connect the tablet '
                      'in Settings.', multi_line=True)
            return
        with ui.dialog() as dialog, ui.card().classes('w-full max-w-lg p-0 gap-0'):
            ui.label('Keep a Notebook Here').classes('text-[19px] font-semibold px-5 pt-4 pb-1')
            ui.label('Its pages stay with this part, ready to make digital.').classes('sm-secondary text-sm px-5 pb-2')
            with ui.scroll_area().classes('w-full h-[60vh]'), ui.list().props('separator').classes('w-full'):
                for book in books:
                    with ui.item(on_click=lambda book=book: dialog.submit(book)).classes('px-5'):
                        with ui.item_section().props('avatar'):
                            ui.icon('sym_r_book_2').classes('sm-section-icon')
                        with ui.item_section():
                            ui.item_label(book['name']).classes('font-medium')
                            when = datetime.fromtimestamp(book['changed']).strftime('%d %b %Y') if book['changed'] else ''
                            ui.item_label(' · '.join(filter(None, [book['folder'], count(book['pages'], 'page'), when]))) \
                                .props('caption')
            with ui.row().classes('w-full justify-end px-3 py-2'):
                ui.button('Cancel', on_click=lambda: dialog.submit(None)).props('flat no-caps')
        book = await ask(dialog)
        if book:
            await self.keep(book, root)

    async def keep_open_notebook(self) -> None:
        page, root = live_page(), live_root()
        books = [book for book in await run.io_bound(remarkable.notebooks, root) if book['id'] == page.get('doc')]
        if books:
            await self.keep(books[0], root)

    async def keep(self, book: dict, root: Path) -> None:
        kept = remarkable.linked(self.path)
        if kept and kept['doc'] != book['id'] and not await confirm(
                f'Keep “{book["name"]}” here instead of “{kept["name"]}”?',
                f'The pages of “{kept["name"]}” here go to the .trash folder of your notes. The notebook stays on your '
                'tablet, and the notes you made from it stay too.', 'Keep Instead'):
            return
        remarkable.link(self.path, book)
        self.kept_pages.refresh()
        await run.io_bound(remarkable.sync, self.path, root)
        self.kept_pages.refresh()
        self.show_live()

    async def stop_keeping(self) -> None:
        if await confirm('Stop keeping this notebook here?',
                         'Its pages here go to the .trash folder of your notes. The notebook stays on your tablet, '
                         'and the notes you made from it stay too.', 'Stop Keeping'):
            remarkable.unlink(self.path)
            self.kept_pages.refresh()
            self.show_live()

    async def view_pages(self, pages: list[dict], at: int) -> dict | None:
        """Pages ({'url', 'title'}) shown large, turned with ‹ ›. Returns the page to make digital, if asked."""
        shown = {'n': at}
        with ui.dialog().props('maximized') as dialog, ui.card().classes('sm-page-viewer w-full p-0 gap-0'):
            with ui.row().classes('sm-sheet-bar w-full items-center no-wrap px-2'):
                ui.button(icon='sym_r_close', on_click=lambda: dialog.submit(None)).props('flat round')
                back = ui.button(icon='sym_r_chevron_left', on_click=lambda: turn(-1)).props('flat round')
                title = ui.label().classes('text-[17px] font-semibold')
                forward = ui.button(icon='sym_r_chevron_right', on_click=lambda: turn(1)).props('flat round')
                ui.space()
                ui.button('Make Digital', icon='sym_r_auto_awesome', on_click=lambda: dialog.submit(pages[shown['n']])) \
                    .props('unelevated rounded no-caps').classes('sm-digital') \
                    .tooltip('The AI writes this page into your notes as clean text, with its drawings as figures')
            with ui.element('div').classes('sm-page-scroll w-full'):
                picture = ui.element('img').props('draggable="false" alt=""').classes('sm-page-big')
        back.set_visibility(len(pages) > 1)
        forward.set_visibility(len(pages) > 1)

        def turn(step: int) -> None:
            shown['n'] = max(0, min(len(pages) - 1, shown['n'] + step))
            picture._props['src'] = pages[shown['n']]['url']  # set as it is: never parsed from a string
            picture.update()
            title.set_text(pages[shown['n']]['title'])
            back.set_enabled(shown['n'] > 0)
            forward.set_enabled(shown['n'] < len(pages) - 1)

        turn(0)
        return await ask(dialog)

    async def show_page(self, page: dict) -> None:
        """A page kept in this part, large."""
        kept = remarkable.pages(self.path)
        name = (remarkable.linked(self.path) or {}).get('name', 'Notebook')
        items = [{'url': f'/handwriting/{self.path}/{item["id"]}.svg?v={item["stamp"]}',
                  'title': f'{name} · Page {item["n"]} of {len(kept)}', 'page': item} for item in kept]
        chosen = await self.view_pages(items, next((n for n, item in enumerate(kept) if item['id'] == page['id']), 0))
        if chosen:
            item = chosen['page']
            await self.assistant.make_digital(f'page {item["n"]} of my handwritten reMarkable notebook “{name}”',
                                              f'page {item["n"]} of “{name}”',
                                              remarkable.page_file(self.path, item['id'], '.png'), chosen['url'])

    # ---------- photos and files ----------

    @ui.refreshable_method
    def files_section(self) -> None:
        files = storage.files(self.path)
        with ui.card().classes('sm-card sm-files-card w-full gap-3'):
            section_header('sym_r_photo_library', 'Photos & Files')
            ui.upload(multiple=True, auto_upload=True, max_file_size=MAX_UPLOAD_MB * 1024 * 1024,
                      label='Drop photos, PDFs or HTML figures here, or click +', on_multi_upload=self.save_uploads,
                      on_rejected=lambda: ui.notify(f'Files over {MAX_UPLOAD_MB} MB were skipped.', type='warning')) \
                .props('flat').classes('sm-drop w-full')
            images = [file for file in files if storage.kind(file) == 'image']
            if images:
                with ui.element('div').classes('sm-photos w-full'):
                    for file in images:
                        with ui.element('div').classes('sm-photo').on('click', lambda file=file: self.show_image(file)):
                            ui.image(file_url(self.path, file)).props('ratio=1.333 fit=contain no-spinner')
                            ui.label(file.name).classes('sm-photo-name')
            for file in (file for file in files if storage.kind(file) == 'html'):
                with ui.expansion(file.name, icon='sym_r_code', value=True).classes('sm-figure w-full'):
                    frame = ui.element('iframe').props('sandbox="allow-scripts allow-popups allow-forms allow-modals"') \
                        .classes('w-full h-[75vh] border-0 bg-white')
                    frame.props['srcdoc'] = html_doc(self.path, file)  # shown from its text: works in any browser
                    with ui.row().classes('w-full items-center px-3 py-1'):
                        ui.link('Open Full Screen', file_url(self.path, file), new_tab=True).classes('sm-link-button')
                        ui.space()
                        ui.button(icon='sym_r_delete', on_click=lambda file=file: self.delete_file(file)) \
                            .props('flat round dense color=grey-7').tooltip('Move to Trash')
            for file in (file for file in files if storage.kind(file) == 'code'):
                with ui.expansion(file.name, icon='sym_r_code').classes('sm-figure w-full'):
                    ui.html(notes.to_html(code_markdown(file))).classes('sm-notes nicegui-markdown w-full px-3')
                    with ui.row().classes('w-full items-center px-3 pb-1'):
                        ui.link('Open File', file_url(self.path, file), new_tab=True).classes('sm-link-button')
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
        self.files_changed()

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
            self.files_changed()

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
        try:
            for shortcut in desktop.add_shortcuts():
                print(f'Added {shortcut}')
        except (OSError, RuntimeError) as error:
            print(f'No icon added: {error}')
            sys.exit(1)
        sys.exit()
    if '--version' in sys.argv:
        print(f'StudyMap {version.VERSION}')
        sys.exit()
    window = '--server' not in sys.argv and desktop.can_open_window()  # its own window, or only the server
    if window and __name__ == '__main__' and desktop.wake_running_app(INSTANCE):
        print('StudyMap is open already: its window came to the front.')
        sys.exit()
    port = int(sys.argv[sys.argv.index('--port') + 1]) if '--port' in sys.argv else PORT
    if window:
        app.native.window_args.update(maximized=True, min_size=(800, 560), text_select=True, background_color='#F5F5F7')
    ui.run(host=HOST, port=port if not window or desktop.port_free(HOST, port) else None, title='StudyMap',
           favicon=desktop.ICON, reload=False, show=False, native=window, window_size=(1360, 860) if window else None,
           reconnect_timeout=30)  # a short sleep, or a busy moment, doesn't lose the page
