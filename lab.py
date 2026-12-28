"""Running a board on a real sample, and looking inside each block, line by line.

▶ Run (above each board) sends the board to runner.py, which runs every block's PyTorch code in a process of its own,
on the GPU. This file starts that process, keeps each part's runs (A, B, C…), draws their numbers as pictures,
compares two runs, and shows it all: the run bar, a block's numbers on the board and in the inspector, the
"Look Inside" sheet (the code with the value after every line, and editing it), and the Compare sheet.
"""
import ast
import asyncio
import base64
import importlib.util
import io
import os
import secrets
import subprocess
import sys
from datetime import datetime
from html import escape
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
from nicegui import app, run, ui
from PIL import Image
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

import layers
import storage

HERE = Path(__file__).parent
BLOCK_CODE = HERE / 'block_code.py'
INSTALL = 'pip install torch --index-url https://download.pytorch.org/whl/cu128'
DEFAULT_TEXT = 'The cat sat on the'
MODELS = {'gpt2': 'GPT-2, trained', 'vit': 'ViT-Base, trained'}
KEEP_RUNS = 8
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
# What a board needs for each trained model, in flow order: (kind, settings that must match)
NEEDS = {
    'gpt2': [('tokens', {}), ('embedding', {'vocab': 50257, 'dim': 768}), ('positional', {}),
             ('transformer', {'heads': 12, 'mlp_ratio': 4, 'dim': 768}), ('layernorm', {}),
             ('lm_head', {'vocab': 50257})],
    'vit': [('image', {'channels': 3, 'height': 224, 'width': 224}), ('patch_embed', {'patch': 16, 'dim': 768}),
            ('cls_token', {}), ('positional', {}), ('transformer', {'heads': 12, 'mlp_ratio': 4, 'dim': 768}),
            ('layernorm', {}), ('classifier', {'classes': 1000})],
}

RUNS: dict[str, list[dict]] = {}  # each part's runs, oldest first
COUNTED: dict[str, int] = {}  # how many runs each part had: the next one gets the next letter


def torch_installed() -> bool:
    return importlib.util.find_spec('torch') is not None


# ---------- the run worker (runner.py, in a process of its own) ----------

class Worker:
    """One PyTorch process for the whole app, started at the first run and kept (with the models it loaded)."""

    def __init__(self) -> None:
        self.process: subprocess.Popen | None = None
        self.connection = None
        self.device = ''
        self.lock = asyncio.Lock()

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None and self.connection is not None

    async def start(self, progress) -> None:
        progress('Starting PyTorch…')
        key = secrets.token_bytes(16)
        listener = Listener(('127.0.0.1', 0), authkey=key)
        storage.APP_FOLDER.mkdir(parents=True, exist_ok=True)
        log = open(storage.APP_FOLDER / 'runner.log', 'w', encoding='utf-8')  # what it printed, if it breaks
        python = Path(sys.executable)
        python = python.with_name('python.exe') if python.name.lower() == 'pythonw.exe' else python
        environment = {**os.environ, 'HF_HUB_DISABLE_SYMLINKS_WARNING': '1', 'PYTHONIOENCODING': 'utf-8'}
        self.process = subprocess.Popen([str(python), str(HERE / 'runner.py'), str(listener.address[1]), key.hex(),
                                         str(os.getpid())],
                                        cwd=HERE, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                        creationflags=NO_WINDOW)
        accepting = asyncio.ensure_future(run.io_bound(listener.accept))
        try:
            while not accepting.done():
                if self.process.poll() is not None:
                    listener.close()
                    raise RuntimeError(f'PyTorch did not start. {self.log_tail()}')
                await asyncio.wait([accepting], timeout=0.5)
            self.connection = accepting.result()
        finally:
            listener.close()
        ready = await run.io_bound(self.connection.recv)
        self.device = ready.get('device', '')

    def log_tail(self) -> str:
        try:
            lines = (storage.APP_FOLDER / 'runner.log').read_text(encoding='utf-8', errors='replace').strip().splitlines()
        except OSError:
            return ''
        return lines[-1] if lines else ''

    async def go(self, job: dict, progress) -> dict:
        """Run a board; progress(text) hears what happens. Returns the result, or raises RuntimeError."""
        async with self.lock:
            if not self.alive():
                await self.start(progress)
            try:
                self.connection.send(job)
                while True:
                    message = await asyncio.wait_for(run.io_bound(self.connection.recv), timeout=900)
                    if message['op'] == 'progress':
                        progress(message['text'])
                    elif message['op'] == 'done':
                        return message['result']
                    else:
                        raise RuntimeError(message.get('error', 'the run failed'))
            except (EOFError, OSError, asyncio.TimeoutError) as error:
                self.stop()
                raise RuntimeError(f'The run stopped ({type(error).__name__}). {self.log_tail()}') from error

    def stop(self) -> None:
        if self.connection is not None:
            try:
                self.connection.send({'op': 'quit'})
            except OSError:
                pass
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process, self.connection = None, None


WORKER = Worker()
app.on_shutdown(WORKER.stop)


# ---------- the board, as the worker needs it ----------

def default_code(kind: str) -> str:
    """The code of a kind of block, as written in block_code.py."""
    source = BLOCK_CODE.read_text(encoding='utf-8')
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == kind:
            return ast.get_source_segment(source, node) + '\n'
    return default_code('custom') if kind != 'custom' else 'def custom(x):\n    return x\n'


def graph(board: dict) -> tuple[dict, list[tuple[str, str]], list[str]]:
    """The board's blocks {id: node}, connections between them, and the order they run in."""
    nodes = {node['id']: node for node in board.get('nodes', [])
             if node.get('type') == 'layer' and node.get('data', {}).get('kind') in layers.LAYERS}
    edges = [(edge['source'], edge['target']) for edge in board.get('edges', [])
             if edge.get('source') in nodes and edge.get('target') in nodes]
    incoming = {node_id: [{'source': s} for s, t in edges if t == node_id] for node_id in nodes}
    return nodes, edges, layers._order(list(nodes), incoming)


def params(node: dict) -> dict:
    data = node['data']
    return {**layers.LAYERS[data['kind']].params, **data.get('params', {})}


def trained_fit(board: dict) -> dict | None:
    """Whether the board can run with a trained model: {'model', 'ok', 'why', 'after'}; None if none is close.
    'after' is a Transformer block to add a missing LayerNorm after."""
    nodes, _, order = graph(board)
    kinds = {node['data']['kind'] for node in nodes.values()}
    model = 'gpt2' if 'tokens' in kinds else 'vit' if 'image' in kinds else None
    if model is None:
        return None
    needs, found = NEEDS[model], 0
    name = 'GPT-2' if model == 'gpt2' else 'ViT-Base'
    last_transformer = None
    for node_id in order:
        if found == len(needs):
            break
        kind, wanted = needs[found]
        node = nodes[node_id]
        if node['data']['kind'] != kind:
            continue
        settings = params(node)
        for key, value in wanted.items():
            if str(settings.get(key, 'auto')).strip() not in {str(value), 'auto'}:
                return {'model': model, 'ok': False, 'after': None,
                        'why': f'{name} needs {key} {value} in “{node["data"].get("name")}”'}
        if kind == 'transformer':
            repeat = settings.get('repeat', 12)
            if not isinstance(repeat, int) or not 1 <= repeat <= 12:
                return {'model': model, 'ok': False, 'after': None, 'why': f'{name} has 12 Transformer layers at most'}
            last_transformer = node_id
        found += 1
    if found == len(needs):
        return {'model': model, 'ok': True, 'why': '', 'after': None}
    missing = layers.LAYERS[needs[found][0]].caption
    if needs[found][0] == 'layernorm' and last_transformer:
        return {'model': model, 'ok': False, 'after': last_transformer,
                'why': f'{name} has a LayerNorm after its Transformer blocks'}
    return {'model': model, 'ok': False, 'after': None, 'why': f'{name} needs a “{missing}” block here, in order'}


# ---------- pictures of numbers ----------

BLUE = np.array([10, 132, 255], np.float32)  # negative, or the size of a positive number
ORANGE = np.array([255, 149, 0], np.float32)  # positive
EMPTY = np.array([229, 229, 234], np.float32)  # -inf, like the masked scores


def colors(data, scale: tuple[float, float] | None = None) -> np.ndarray:
    """Numbers → colors: blue below 0, white at 0, orange above. Only positives: white → blue.
    Without a scale, the brightest color is for the top 2% of sizes, so a few huge numbers don't wash out the rest."""
    data = np.asarray(data, np.float32)
    finite = np.isfinite(data)
    out = np.broadcast_to(EMPTY, data.shape + (3,)).copy()
    if finite.any():
        values = data[finite]
        if scale is None:
            lo = float(values.min())
            top = float(np.percentile(np.abs(values) if lo < 0 else values, 98)) or float(np.abs(values).max())
            scale = (-top, top) if lo < 0 else (0.0, top)
        lo, hi = scale
        with np.errstate(invalid='ignore', divide='ignore'):
            if lo < 0:
                t = np.clip(data / (max(abs(lo), abs(hi)) or 1), -1, 1)
                color = np.where(t[..., None] < 0, BLUE, ORANGE)
                mixed = 255 + np.abs(t)[..., None] * (color - 255)
            else:
                t = np.clip(data / (hi or 1), 0, 1)
                mixed = 255 + t[..., None] * (BLUE - 255)
        out[finite] = mixed[finite]
    return out.astype(np.uint8)


def _url(picture: Image.Image) -> str:
    buffer = io.BytesIO()
    picture.save(buffer, 'PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def _cells(rows: int, columns: int, width: int, height: int) -> tuple[int, int]:
    cell_w = max(1, min(22, width // max(columns, 1)))
    cell_h = max(cell_w, min(22, height // max(rows, 1))) if rows > 1 else max(cell_w, 18)
    return cell_w, min(cell_h, max(1, height // max(rows, 1)))


def picture(view: dict, width: int = 360, height: int = 220, scale=None) -> dict | None:
    """A view as a picture: {'url', 'width', 'height', 'cell'} (cell: the height of one row), or None."""
    kind, data = view.get('kind'), view.get('data')
    if data is None or kind not in {'heat', 'bars', 'grid', 'image'}:
        return None
    cached = f'_picture_{width}x{height}_{scale}'
    if cached in view:
        return view[cached]
    if kind == 'image':
        shown = Image.fromarray(np.asarray(data, np.uint8))
        shown.thumbnail((width, height), Image.Resampling.LANCZOS)
        result = {'url': _url(shown), 'width': shown.width, 'height': shown.height, 'cell': 0}
    elif kind in {'heat', 'bars'}:
        values = np.asarray(data, np.float32)
        values = values[None] if values.ndim == 1 else values
        rows, columns = values.shape
        cell_w, cell_h = _cells(rows, columns, width, height)
        shown = Image.fromarray(colors(values, scale)).resize((columns * cell_w, rows * cell_h), Image.Resampling.NEAREST)
        result = {'url': _url(shown), 'width': shown.width, 'height': shown.height, 'cell': cell_h}
    else:  # slices side by side, 4 to a row, on one color scale
        values = np.asarray(data, np.float32)
        count, rows, columns = values.shape
        across = min(4, count)
        gap = 6
        tile_w = max(8, (width - gap * (across - 1)) // across)
        cell_w, cell_h = _cells(rows, columns, tile_w, tile_w)
        tile_w, tile_h = columns * cell_w, rows * cell_h
        down = -(-count // across)
        finite = values[np.isfinite(values)]
        if scale is None and finite.size:  # one color scale for all slices, so they can be compared
            top = float(np.percentile(np.abs(finite), 98)) or float(np.abs(finite).max())
            scale = (-top, top) if finite.min() < 0 else (0.0, float(np.percentile(finite, 98)) or float(finite.max()))
        sheet = Image.new('RGB', (across * tile_w + gap * (across - 1), down * tile_h + gap * (down - 1)), 'white')
        for n in range(count):
            tile = Image.fromarray(colors(values[n], scale)).resize((tile_w, tile_h), Image.Resampling.NEAREST)
            sheet.paste(tile, ((n % across) * (tile_w + gap), (n // across) * (tile_h + gap)))
        if sheet.width > width:
            sheet = sheet.resize((width, round(sheet.height * width / sheet.width)), Image.Resampling.NEAREST)
        result = {'url': _url(sheet), 'width': sheet.width, 'height': sheet.height, 'cell': 0}
    view[cached] = result
    return result


def shape_text(view: dict | None) -> str:
    if not view or view.get('shape') is None:
        return ''
    return '(' + ', '.join(str(size) for size in view['shape']) + ')'


def difference(a: dict | None, b: dict | None) -> dict | None:
    """B − A, when both are numbers of the same shape."""
    if not a or not b or a.get('kind') != b.get('kind') or a.get('kind') not in {'heat', 'bars', 'grid'}:
        return None
    left, right = np.asarray(a['data'], np.float32), np.asarray(b['data'], np.float32)
    if left.shape != right.shape or a.get('shape') != b.get('shape'):
        return None
    with np.errstate(invalid='ignore'):
        data = right - left
    data[~np.isfinite(data)] = 0
    return {'kind': a['kind'], 'data': data, 'shape': a['shape'], 'stats': {}}


def change(a: dict | None, b: dict | None) -> float | None:
    """How much B differs from A: 0 = the same, 1 = as big as A itself."""
    if a and b and a.get('kind') == b.get('kind') == 'top':
        return 0.0 if [label for label, _ in a['top'][-1]] == [label for label, _ in b['top'][-1]] else 1.0
    if a and b and a.get('kind') == b.get('kind') == 'tokens':
        return 0.0 if a['ids'] == b['ids'] else 1.0
    diff = difference(a, b)
    if diff is None:
        return None
    base = np.asarray(a['data'], np.float32)
    base = np.where(np.isfinite(base), base, 0)
    return float(np.linalg.norm(diff['data']) / (np.linalg.norm(base) + 1e-9))


# ---------- views as HTML (the Look Inside sheet) ----------

def _piece(text: str) -> str:
    return escape(text).replace(' ', '<span class="lb-space">·</span>').replace('\n', '↵')


def _number(value: float) -> str:
    return f'{value:.3g}' if abs(value) < 1e4 else f'{value:.2e}'


def percent(value: float) -> str:
    """0.076 → '7.6%'; tiny chances keep their digits: 0.00017 → '0.017%'."""
    return f'{value * 100:.1f}%' if value >= 0.001 else f'{value * 100:.2g}%'


def view_html(view: dict | None, width: int = 360, height: int = 220, scale=None, rows: bool = True,
              compact: bool = False) -> str:
    """A value as HTML: its shape, its picture (or tokens, or best guesses) and a few of its numbers.
    compact: only the shape and the picture (for the inspector and Compare)."""
    if not view:
        return '<span class="lb-none">—</span>'
    kind = view.get('kind')
    parts = []
    head = [f'<span class="lb-shape">{escape(shape_text(view))}</span>'] if view.get('shape') is not None else []
    if view.get('note') and not compact:
        head.append(f'<span class="lb-note">showing {escape(view["note"])}</span>')
    if kind == 'text':
        return f'<code class="lb-text">{escape(view.get("text", ""))}</code>'
    if head:
        parts.append(f'<div class="lb-head">{" ".join(head)}</div>')
    if kind == 'tokens':
        chips = ''.join(f'<span class="lb-token">{_piece(piece)}<small>{token_id}</small></span>'
                        for piece, token_id in zip(view['pieces'], view['ids']))
        parts.append(f'<div class="lb-tokens">{chips}</div>')
    elif kind == 'top':
        best = view['top'][-1]
        biggest = max(abs(value) for _, value in best) or 1
        lines = ''.join(
            f'<div class="lb-guess"><span class="lb-guess-label">{_piece(label)}</span>'
            f'<span class="lb-guess-bar"><span style="width:{max(2, abs(value) / biggest * 100):.0f}%"></span></span>'
            f'<span class="lb-guess-value">{percent(value)}</span></div>' if view.get('probabilities') else
            f'<div class="lb-guess"><span class="lb-guess-label">{_piece(label)}</span>'
            f'<span class="lb-guess-bar"><span style="width:{max(2, abs(value) / biggest * 100):.0f}%"></span></span>'
            f'<span class="lb-guess-value">{_number(value)}</span></div>' for label, value in best)
        what = 'chances' if view.get('probabilities') else 'scores'
        if not compact:
            parts.append(f'<div class="lb-note">the 5 highest {what}, at the last position</div>')
        parts.append(f'<div class="lb-guesses">{lines}</div>')
    else:
        shown = picture(view, width, height, scale)
        if shown:
            image = f'<img class="lb-pic" src="{shown["url"]}" width="{shown["width"]}" height="{shown["height"]}">'
            labels = view.get('rows') if rows else None
            if kind == 'heat' and labels and shown['cell'] >= 11:
                names = ''.join(f'<div style="height:{shown["cell"]}px">{_piece(label)}</div>' for label in labels[:64])
                image = f'<div class="lb-rows"><div class="lb-row-names">{names}</div>{image}</div>'
            parts.append(image)
    if view.get('numbers') and not compact:
        parts.append(f'<pre class="lb-numbers">{escape(view["numbers"])}</pre>')
    stats = view.get('stats') or {}
    if stats and kind not in {'tokens'} and not compact:
        parts.append(f'<div class="lb-stats">min {_number(stats["min"])} · max {_number(stats["max"])} · '
                     f'mean {_number(stats["mean"])}</div>')
    return f'<div class="lb-view">{"".join(parts)}</div>'


def code_lines(source: str) -> list[str]:
    highlighted = highlight(source, PythonLexer(), HtmlFormatter(nowrap=True)).rstrip('\n').split('\n')
    return highlighted + [''] * (len(source.rstrip('\n').split('\n')) - len(highlighted))


def _values(block: dict | None, layer: int, line: int) -> list[tuple[str, dict]]:
    if not block or not block.get('layers'):
        return []
    lines = block['layers'][min(layer, len(block['layers']) - 1)]
    return lines.get(line, {}).get('values', [])


def _statements(source: str) -> set[int]:
    """The lines of the code that hold a statement (lines that run, unless a branch is skipped)."""
    try:
        function = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef))
    except (SyntaxError, StopIteration):
        return set()
    return {node.lineno for node in ast.walk(function) if isinstance(node, ast.stmt) and node is not function}


def block_html(a: dict | None, b: dict | None, layer: int, source: str) -> str:
    """A block's code with the value after each line: from run A, and B next to it when comparing.
    Lines that didn't run (a branch not taken) are dimmed."""
    comparing = b is not None
    columns = 'lb-grid lb-compare' if comparing else 'lb-grid'
    width = 300 if comparing else 420
    statements = _statements(source)
    ran = set()
    for block in (a, b):
        if block and block.get('layers'):
            ran |= set(block['layers'][min(layer, len(block['layers']) - 1)])
    html = [f'<div class="{columns}">']

    def row(left: str, middle: str, right: str = '', extra: str = '') -> None:
        html.append(f'<div class="lb-row {extra}"><div class="lb-code">{left}</div><div class="lb-value">{middle}</div>'
                    + (f'<div class="lb-value">{right}</div>' if comparing else '') + '</div>')

    def section(title: str, left_views: list, right_views: list) -> None:
        def views(items: list) -> str:
            return ''.join(view_html(item, width) for item in items) or '<span class="lb-none">—</span>'
        row(f'<div class="lb-section">{title}</div>', views(left_views), views(right_views), 'lb-io')

    section('IN', (a or {}).get('inputs', []), (b or {}).get('inputs', []))
    error_line = (a or {}).get('line') or (b or {}).get('line')
    for number, text in enumerate(code_lines(source), start=1):
        code = f'<span class="lb-line">{number}</span><span class="lb-src">{text or " "}</span>'
        left, right = _values(a, layer, number), _values(b, layer, number)
        if not left and not right and number != error_line:
            skipped = ran and number in statements and number not in ran
            row(code, '', '', 'lb-quiet lb-skipped' if skipped else 'lb-quiet')
            continue

        def cell(values: list, other: list | None = None) -> str:
            found = []
            for name, value in values:
                partner = dict(other).get(name) if other is not None else None
                scale = None
                if partner is not None and value.get('stats') and partner.get('stats'):
                    scale = (min(value['stats']['min'], partner['stats']['min']),
                             max(value['stats']['max'], partner['stats']['max']))
                found.append(f'<div class="lb-named"><span class="lb-name">{escape(name)}</span>'
                             f'{view_html(value, width, 200, scale)}</div>')
                diff = difference(partner, value) if other is not None else None
                if diff is not None and not np.any(diff['data']):
                    found.append('<div class="lb-same">the same in both runs</div>')
                elif diff is not None:
                    found.append(f'<div class="lb-named lb-diff"><span class="lb-name">B − A</span>'
                                 f'{view_html(diff, width, 200)}</div>')
            return ''.join(found)

        count = 0
        for block in (a, b):
            if block and block.get('layers'):
                count = max(count, block['layers'][min(layer, len(block['layers']) - 1)].get(number, {}).get('count', 0))
        times = f'<div class="lb-times">ran {count}×, the last shown</div>' if count > 1 else ''
        row(code, times + cell(left), cell(right, left) if comparing else '',
            'lb-error-line' if number == error_line else '')
    section('OUT', [(a or {}).get('output')] if (a or {}).get('output') else [],
            [(b or {}).get('output')] if (b or {}).get('output') else [])
    html.append('</div>')
    return ''.join(html)


def summary_text(result: dict) -> tuple[str, list[tuple[str, float]]]:
    """('next word after “ the”', [(word, chance), …]) or ('it sees', …)."""
    summary = result.get('summary')
    if not summary:
        return '', []
    caption = f'next word after “{summary["after"]}”' if summary['kind'] == 'next' and summary.get('after') else \
        'next word' if summary['kind'] == 'next' else 'it sees'
    return caption, [(label, value) for label, value in summary['top']]


# ---------- on the page ----------

class LabPanel:
    """The run bar above a part's board, and everything that shows a run (see the module doc)."""

    def __init__(self, page) -> None:
        self.page = page
        self.text = DEFAULT_TEXT
        self.image = ''
        self.weights = ''  # chosen: 'random' or a trained model; '' = the best that fits
        self.running = False
        self.progress = ''
        self.shown = -1  # which run the board shows (-1: the newest)
        self.host = ui.element('div')  # the sheets live here: not in the bar or inspector, which are redrawn

    # ----- runs -----

    @property
    def runs(self) -> list[dict]:
        return RUNS.setdefault(self.page.path, [])

    def run_named(self, name: str | None) -> dict | None:
        return next((item for item in self.runs if item['name'] == name), None)

    def current(self) -> dict | None:
        return self.runs[self.shown] if self.runs and -len(self.runs) <= self.shown < len(self.runs) else None

    def images(self) -> dict[str, str]:
        return {str(file): file.name for file in storage.files(self.page.path) if storage.kind(file) == 'image'}

    def inputs(self) -> set[str]:
        nodes, _, _ = graph(self.page.board_data)
        return {node['data']['kind'] for node in nodes.values()} & {'tokens', 'image', 'tensor'}

    def chosen_weights(self, fit: dict | None) -> str:
        if self.weights == 'random' or fit is None or not fit['ok']:
            return 'random'
        return fit['model']

    def job(self, weights: str) -> dict:
        nodes, edges, _ = graph(self.page.board_data)
        sample = {}
        if 'tokens' in self.inputs():
            sample['text'] = self.text
        if 'image' in self.inputs():
            sample['image'] = self.image
        return {'op': 'run', 'weights': weights, 'sample': sample, 'edges': edges,
                'nodes': [{'id': node_id, 'kind': node['data']['kind'], 'name': node['data'].get('name', ''),
                           'params': params(node), 'code': node['data'].get('code') or None}
                          for node_id, node in nodes.items()]}

    async def run(self) -> dict | None:
        """Run the board on the sample; it becomes the newest run (A, B, C…)."""
        if self.running:
            return None
        if not torch_installed():
            ui.notify(f'Running blocks needs PyTorch. In a terminal, in the StudyMap folder: {INSTALL}',
                      type='warning', multi_line=True, close_button=True, timeout=0)
            return None
        nodes, _, _ = graph(self.page.board_data)
        if not nodes:
            ui.notify('Add some blocks to the board first.')
            return None
        if 'image' in self.inputs() and not self.image:
            ui.notify('Choose a photo to run first: add one with “Add Photo…”.', type='warning')
            return None
        if 'tokens' in self.inputs() and not self.text.strip():
            ui.notify('Write a sentence to run first.', type='warning')
            return None
        fit = trained_fit(self.page.board_data)
        weights = self.chosen_weights(fit)
        self.running = True
        self.set_progress('Starting…')
        try:
            result = await WORKER.go(self.job(weights), self.set_progress)
        except Exception as error:  # the worker broke, or could not start: say why, and stay usable
            ui.notify(f'The run failed: {error}', type='negative', multi_line=True, close_button=True)
            return None
        finally:
            self.running = False
            self.set_progress('')
        COUNTED[self.page.path] = COUNTED.get(self.page.path, 0) + 1
        sample = f'“{self.text.strip()}”' if 'tokens' in self.inputs() else \
            Path(self.image).name if 'image' in self.inputs() else 'random numbers'
        record = {'name': _letters(COUNTED[self.page.path] - 1), 'sample': sample, 'weights': weights,
                  'result': result, 'logic': self.page.logic, 'when': datetime.now(),
                  'names': {node_id: node['data'].get('name', '') for node_id, node in nodes.items()}}
        runs = self.runs
        runs.append(record)
        del runs[:-KEEP_RUNS]
        self.shown = -1
        self.show_on_board()
        self.bar.refresh()
        if self.page.selected and self.page.node(self.page.selected):
            self.page.inspect(self.page.selected)
        return record

    def set_progress(self, text: str) -> None:
        self.progress = text
        if hasattr(self, 'progress_label') and not self.progress_label.is_deleted:
            self.progress_label.set_text(text)
        if hasattr(self, 'run_button') and not self.run_button.is_deleted:
            if self.running:
                self.run_button.props('loading')
            else:
                self.run_button.props(remove='loading')

    # ----- the board shows the run -----

    def decorate(self, status: dict) -> dict:
        """Add the shown run's outputs to the shape checks: each block shows its real output, small."""
        record = self.current()
        nodes = status.get('nodes', {})
        for node_id, info in nodes.items():
            info.pop('run', None)
            block = record['result']['nodes'].get(node_id) if record else None
            if not block:
                continue
            out = block.get('output')
            shown = picture(out, 150, 54) if out else None
            text = ''
            if out and out.get('kind') == 'tokens':
                text = ' | '.join(out['pieces'][:12])
            elif out and out.get('kind') == 'top':
                text = ' · '.join(f'{label.strip() or label}' for label, _ in out['top'][-1][:3])
            elif out and out.get('kind') == 'text':
                text = out['text']
            info['run'] = {'name': record['name'], 'shape': shape_text(out), 'img': shown['url'] if shown else '',
                           'text': text[:80], 'error': block.get('error') or ''}
        return status

    def show_on_board(self) -> None:
        self.page.board.set_status(self.decorate(self.page.status))

    # ----- the bar above the board -----

    @ui.refreshable_method
    def bar(self) -> None:
        if not graph(self.page.board_data)[0]:
            return
        inputs = self.inputs()
        fit = trained_fit(self.page.board_data)
        with ui.row().classes('sm-runbar w-full items-center no-wrap gap-2'):
            if 'tokens' in inputs:
                with ui.row().classes('sm-sample grow items-center no-wrap gap-1'):
                    ui.icon('sym_r_text_fields').classes('sm-sample-icon')
                    text = ui.input(value=self.text, placeholder='A sentence to run through the model') \
                        .props('dense borderless').classes('grow')
                    text.on_value_change(lambda e: setattr(self, 'text', e.value))
                    text.on('keydown.enter', self.run)
            if 'image' in inputs:
                pictures = self.images()
                if self.image not in pictures:
                    self.image = next(iter(pictures), '')
                with ui.row().classes('sm-sample grow items-center no-wrap gap-1'):
                    ui.icon('sym_r_image').classes('sm-sample-icon')
                    if pictures:
                        ui.select(pictures, value=self.image, on_change=lambda e: setattr(self, 'image', e.value)) \
                            .props('dense borderless options-dense').classes('grow')
                    else:
                        ui.label('A photo to run (from this part’s Photos & Files)').classes('sm-tertiary text-sm grow')
                    upload = ui.upload(auto_upload=True, on_upload=self.add_photo).props('accept=image/*') \
                        .classes('sm-offscreen')
                    ui.button('Add Photo…', on_click=lambda: upload.run_method('pickFiles')) \
                        .props('flat dense no-caps').classes('sm-tinted')
            if inputs == {'tensor'} or not inputs:
                ui.label('Random numbers go in (set the shape on the input block)').classes('sm-tertiary text-sm grow')
            options = {'random': 'Random weights'}
            if fit and fit['ok']:
                options = {fit['model']: MODELS[fit['model']], **options}
            ui.select(options, value=self.chosen_weights(fit), on_change=lambda e: setattr(self, 'weights', e.value)) \
                .props('dense borderless options-dense').classes('sm-weights')
            if fit and not fit['ok']:
                with ui.button(icon='sym_r_info').props('flat round dense size=sm color=grey-7'):
                    ui.tooltip(f'Trained weights: {fit["why"]}.')
                if fit['after']:
                    ui.button('Add LayerNorm', icon='sym_r_add', on_click=lambda: self.add_layernorm(fit['after'])) \
                        .props('flat dense no-caps').classes('sm-tinted') \
                        .tooltip(f'{fit["why"]}: add it, to use the trained weights')
            self.run_button = ui.button('Run', icon='sym_r_play_arrow', on_click=self.run) \
                .props('unelevated rounded no-caps').classes('sm-run')
            if self.running:
                self.run_button.props('loading')
        with ui.row().classes('sm-runinfo w-full items-center no-wrap gap-2'):
            self.progress_label = ui.label(self.progress).classes('sm-tertiary text-xs')
            record = self.current()
            if record:
                result = record['result']
                where = 'GPU' if 'CPU' not in result['device'] else 'CPU'
                stale = record['logic'] != self.page.logic
                ui.label(f'Run {record["name"]} · {record["sample"]} · {MODELS.get(record["weights"], "random weights")} · '
                         f'{result["ms"]} ms on the {where}' + (' · the board changed since' if stale else '')) \
                    .classes('sm-secondary text-xs truncate')
                caption, top = summary_text(result)
                if top:
                    ui.label(caption + ':').classes('sm-secondary text-xs whitespace-nowrap')
                    for label, value in top[:3]:
                        ui.label(f'{label.strip() or repr(label)} {percent(value)}').classes('sm-guess')
                    if record['weights'] == 'random':
                        ui.label('(random weights: a guess)').classes('sm-tertiary text-xs whitespace-nowrap')
                ui.space()
                if len(self.runs) > 1:
                    names = {n - len(self.runs): f'Run {item["name"]}' for n, item in enumerate(self.runs)}
                    ui.select(names, value=self.shown if self.shown in names else -1, on_change=self.show_run) \
                        .props('dense borderless options-dense').classes('sm-weights')
                    ui.button('Compare', icon='sym_r_compare_arrows', on_click=self.open_compare) \
                        .props('flat dense no-caps').classes('sm-tinted')

    def show_run(self, e) -> None:
        self.shown = e.value
        self.show_on_board()
        self.bar.refresh()
        if self.page.selected:
            self.page.inspect(self.page.selected)

    def board_changed(self) -> None:
        self.bar.refresh()

    async def add_photo(self, e) -> None:
        file = storage.new_file_path(self.page.path, e.file.name)
        await e.file.save(file)
        self.image = str(file)
        self.page.files_changed()
        self.bar.refresh()

    def add_layernorm(self, after: str) -> None:
        import board as canvas
        board = self.page.board_data
        following = next((target for source, target in graph(board)[1] if source == after), None)
        canvas.add_chain(board, [{'kind': 'layernorm', 'name': 'LayerNorm'}], after=after, before=following)
        storage.write_board(self.page.path, board)
        self.page.ai_changed(self.page.path, 'board', [])
        self.bar.refresh()

    # ----- the inspector: a block's run -----

    def block_section(self, node: dict) -> None:
        record = self.current()
        block = record['result']['nodes'].get(node['id']) if record else None
        with ui.column().classes('sm-block-run w-full gap-1'):
            with ui.row().classes('w-full items-center no-wrap gap-2'):
                ui.label(f'Run {record["name"]}' if block else 'Run').classes('sm-panel-caption grow')
                ui.button('Look Inside', icon='sym_r_frame_inspect', on_click=lambda: self.open_inside(node['id'])) \
                    .props('flat dense no-caps').classes('sm-tinted') \
                    .tooltip('Its code, line by line, with the real numbers after each line')
            if block:
                if block.get('error'):
                    ui.label(block['error']).classes('text-negative text-[13px] leading-snug')
                ins = ' + '.join(shape_text(item) for item in block.get('inputs', [])) or 'nothing'
                ui.label(f'{ins} → {shape_text(block.get("output")) or "?"}').classes('lb-shape')
                if block.get('output'):
                    ui.html(view_html(block['output'], 260, 80, rows=False, compact=True)).classes('w-full')
            else:
                ui.label('▶ Run the board (above it) to see the real numbers that go in and come out.') \
                    .classes('sm-secondary text-[13px] leading-snug')

    # ----- Look Inside: the code, line by line -----

    async def open_inside(self, node_id: str, a: str | None = None, b: str | None = None) -> None:
        node = self.page.node(node_id)
        if node is None or node.get('type') != 'layer':
            return
        record = self.run_named(a) or self.current()
        state = {'a': record['name'] if record else None, 'b': b, 'layer': 0, 'editing': False}
        kind = node['data']['kind']
        spec = layers.LAYERS.get(kind, layers.LAYERS['custom'])
        with self.host, ui.dialog().props('maximized') as dialog, ui.card().classes('sm-inside w-full p-0 gap-0'):
            with ui.row().classes('sm-sheet-bar w-full items-center no-wrap px-2 gap-2'):
                ui.button(icon='sym_r_close', on_click=dialog.close).props('flat round')
                with ui.element('div').classes(f'sm-chip-icon fl-c-{spec.color}'):
                    ui.icon(f'sym_r_{spec.icon}')
                with ui.column().classes('gap-0 min-w-0'):
                    ui.label(node['data'].get('name') or spec.caption).classes('text-[17px] font-semibold truncate')
                    ui.label(f'{spec.caption} · {spec.hint}').classes('sm-tertiary text-xs truncate')
                ui.space()
                controls = ui.row().classes('items-center no-wrap gap-2')
            body = ui.column().classes('sm-inside-body w-full gap-3')

        def source() -> str:
            return node['data'].get('code') or default_code(kind)

        def draw() -> None:
            controls.clear()
            body.clear()
            first = self.run_named(state['a'])
            second = self.run_named(state['b']) if state['b'] else None
            block_a = first['result']['nodes'].get(node_id) if first else None
            block_b = second['result']['nodes'].get(node_id) if second else None
            repeats = max(len((block_a or {}).get('layers', [])), len((block_b or {}).get('layers', [])))
            with controls:
                if repeats > 1:
                    ui.button(icon='sym_r_chevron_left', on_click=lambda: turn(-1)).props('flat round dense') \
                        .set_enabled(state['layer'] > 0)
                    ui.label(f'Layer {state["layer"] + 1} of {repeats}').classes('text-sm font-medium')
                    ui.button(icon='sym_r_chevron_right', on_click=lambda: turn(1)).props('flat round dense') \
                        .set_enabled(state['layer'] < repeats - 1)
                names = {item['name']: f'Run {item["name"]} · {item["sample"]}' for item in self.runs}
                if names:
                    ui.select(names, value=state['a'], on_change=lambda e: pick('a', e.value)) \
                        .props('dense outlined options-dense').classes('sm-pick')
                    ui.select({'': 'No comparison', **{key: f'vs. {value}' for key, value in names.items()
                                                      if key != state['a']}},
                              value=state['b'] or '', on_change=lambda e: pick('b', e.value or None)) \
                        .props('dense outlined options-dense').classes('sm-pick')
                if not state['editing']:
                    ui.button('Edit Code', icon='sym_r_edit', on_click=edit).props('flat no-caps').classes('sm-tinted')
                ui.button('Run', icon='sym_r_play_arrow', on_click=rerun).props('unelevated rounded no-caps') \
                    .classes('sm-run')
            with body:
                with ui.row().classes('w-full items-center gap-3'):
                    for label, block in (('A', block_a), ('B', block_b)):
                        if block:
                            ui.label(f'Run {state[label.lower()]}: weights {block.get("weights") or "none"} · '
                                     f'{block.get("ms", 0)} ms').classes('sm-secondary text-xs')
                    if node['data'].get('code'):
                        ui.label('Your own code').classes('sm-tag')
                if not first:
                    ui.label('▶ Run the board to see the value after every line.').classes('sm-live-hint text-sm')
                for block in (block_a, block_b):
                    if block and block.get('error'):
                        where = f' (line {block["line"]})' if block.get('line') else ''
                        ui.label(f'It stopped{where}: {block["error"]}').classes('sm-error-box')
                if state['editing']:
                    editor = ui.codemirror(source(), language='Python').classes('sm-code-editor w-full')
                    with ui.row().classes('gap-2'):
                        ui.button('Run My Code', icon='sym_r_play_arrow',
                                  on_click=lambda: save(editor.value)).props('unelevated rounded no-caps')
                        ui.button('Back to the Original', on_click=lambda: save('')).props('flat no-caps')
                        ui.button('Cancel', on_click=cancel).props('flat no-caps')
                    ui.label('Your code is kept with this block on the board. The variables p (settings), w (weights) '
                             'and sample are there for you; torch, F, math and np too.').classes('sm-tertiary text-xs')
                else:
                    shown_source = (block_a or block_b or {}).get('source') or source()
                    ui.html(block_html(block_a, block_b, state['layer'], shown_source)) \
                        .classes('codehilite w-full')

        def turn(step: int) -> None:
            state['layer'] = max(0, state['layer'] + step)
            draw()

        def pick(which: str, value) -> None:
            state[which] = value
            if state['b'] == state['a']:
                state['b'] = None
            draw()

        def edit() -> None:
            state['editing'] = True
            draw()

        def cancel() -> None:
            state['editing'] = False
            draw()

        async def save(code: str) -> None:
            code = '' if code.strip() == default_code(kind).strip() else code
            self.page.set_data(node_id, {'code': code})
            state['editing'] = False
            await rerun()

        async def rerun() -> None:
            before = state['a']
            record = await self.run()
            if record:
                state['a'], state['b'] = (before, record['name']) if before else (record['name'], None)
            draw()

        draw()
        dialog.open()
        await dialog

    # ----- Compare: two runs, block by block -----

    async def open_compare(self) -> None:
        if len(self.runs) < 2:
            return
        state = {'a': self.runs[-2]['name'], 'b': self.runs[-1]['name']}
        with self.host, ui.dialog().props('maximized') as dialog, ui.card().classes('sm-inside w-full p-0 gap-0'):
            with ui.row().classes('sm-sheet-bar w-full items-center no-wrap px-2 gap-2'):
                ui.button(icon='sym_r_close', on_click=dialog.close).props('flat round')
                ui.label('Compare two runs').classes('text-[17px] font-semibold')
                ui.space()
                names = {item['name']: f'Run {item["name"]} · {item["sample"]} · '
                                       f'{MODELS.get(item["weights"], "random weights")}' for item in self.runs}
                ui.select(names, value=state['a'], on_change=lambda e: pick('a', e.value)) \
                    .props('dense outlined options-dense').classes('sm-pick')
                ui.label('vs.').classes('sm-secondary text-sm')
                ui.select(names, value=state['b'], on_change=lambda e: pick('b', e.value)) \
                    .props('dense outlined options-dense').classes('sm-pick')
            body = ui.column().classes('sm-inside-body w-full gap-3')

        def pick(which: str, value: str) -> None:
            state[which] = value
            draw()

        def draw() -> None:
            body.clear()
            first, second = self.run_named(state['a']), self.run_named(state['b'])
            if not first or not second:
                return
            with body:
                with ui.row().classes('w-full gap-3 no-wrap'):
                    for record in (first, second):
                        caption, top = summary_text(record['result'])
                        with ui.column().classes('sm-card sm-compare-head grow gap-1'):
                            ui.label(f'Run {record["name"]} · {record["sample"]}').classes('font-semibold')
                            ui.label(MODELS.get(record['weights'], 'random weights')).classes('sm-tertiary text-xs')
                            if top:
                                ui.label(caption).classes('sm-secondary text-xs')
                                ui.html(view_html({'kind': 'top', 'probabilities': True, 'top': [top]})).classes('w-full')
                ui.label('How much each block’s output changed (0% = the same)').classes('sm-panel-caption')
                order = second['result']['order']
                for node_id in order:
                    a_block = first['result']['nodes'].get(node_id)
                    b_block = second['result']['nodes'].get(node_id)
                    name = second['names'].get(node_id) or first['names'].get(node_id) or node_id
                    a_out = (a_block or {}).get('output')
                    b_out = (b_block or {}).get('output')
                    amount = change(a_out, b_out)
                    with ui.row().classes('sm-compare-row w-full items-center no-wrap gap-3') \
                            .on('click', lambda node_id=node_id: self.open_inside(node_id, state['a'], state['b'])):
                        ui.label(name).classes('sm-compare-name font-medium truncate')
                        ui.html(view_html(a_out, 220, 60, rows=False) if a_out else '—').classes('sm-compare-cell')
                        ui.html(view_html(b_out, 220, 60, rows=False) if b_out else '—').classes('sm-compare-cell')
                        if amount is None:
                            ui.label('different shapes' if a_out and b_out else 'only in one run') \
                                .classes('sm-tertiary text-xs sm-compare-bar')
                        else:
                            ui.html(f'<div class="sm-change"><span style="width:{min(100, amount * 100):.0f}%"></span>'
                                    f'</div><div class="sm-change-text">{amount * 100:.0f}%</div>') \
                                .classes('sm-compare-bar')
                ui.label('Tap a block to see its code with both runs side by side, line by line.') \
                    .classes('sm-tertiary text-xs')

        draw()
        dialog.open()
        await dialog


def _letters(n: int) -> str:
    """0 → A, 25 → Z, 26 → AA"""
    name = ''
    n += 1
    while n:
        n, rest = divmod(n - 1, 26)
        name = chr(65 + rest) + name
    return name
