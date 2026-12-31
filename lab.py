"""Running a board on a real sample, and looking inside each block, line by line.

The sample is on the board's input block (a sentence, or a photo). ▶ Run (above each board) sends the board to
runner.py, which runs every block's PyTorch code in a process of its own, on the GPU, in the Python environment you
picked (envs.py). This file starts that process, keeps each part's runs (A, B, C…), draws their numbers as pictures,
compares two runs, and shows it all: the run bar, a block's numbers on the board and in the inspector, the Step by Step
sheet (the model as drawings A–D, walked step by step with Back and Next, with your notes on each step), the "Look
Inside" sheet (Code: the value after every line, and editing it), and the Compare sheet.
"""
import ast
import asyncio
import base64
import hashlib
import io
import json
import os
import re
import secrets
import subprocess
import tokenize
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

import envs
import gates
import layers
import notes
import storage

HERE = Path(__file__).parent
BLOCK_CODE = HERE / 'block_code.py'
INSTALL = 'python install.py'  # adds PyTorch built for this computer (and the rest)
DEFAULT_TEXT = 'The cat sat on the'
MODELS = {'gpt2': 'GPT-2, trained', 'vit': 'ViT-Base, trained'}
LOSSES = {'cross_entropy', 'detection_loss'}  # a board with one goes backward too (runner.py)


def is_loss(data: dict) -> bool:
    """A loss block: a loss kind, or any block named “… loss” (as runner.is_loss)."""
    return data.get('kind') in LOSSES or 'loss' in str(data.get('name', '')).lower()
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
RUNNABLE_PHOTOS = {'.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp'}  # photos a run can open (not .svg)
SAMPLE_PHOTO = {'path': ''}  # the photo runs use when a part has none: found by sample_photo()
TRUSTED = storage.APP_FOLDER / 'trusted_code.json'  # block code this computer wrote or approved (never synced)


# ----- block code that came from somewhere else runs only once you trust it -----

def code_key(code: str) -> str:
    return hashlib.sha256(code.replace('\r\n', '\n').strip().encode('utf-8')).hexdigest()


def trusted() -> set[str]:
    try:
        return set(json.loads(TRUSTED.read_text(encoding='utf-8')))
    except (OSError, ValueError, TypeError):
        return set()


def trust(codes) -> None:
    """Remember code as this computer's own: it runs without asking from now on."""
    keys = trusted() | {code_key(code) for code in codes if code and code.strip()}
    TRUSTED.parent.mkdir(parents=True, exist_ok=True)
    TRUSTED.write_text(json.dumps(sorted(keys)), encoding='utf-8')


def untrusted(nodes: dict, only: set[str] | None = None) -> dict[str, str]:
    """The blocks (of these, if only) whose own code this computer didn't write or approve: {id: code}. Their code
    came with your topics (from GitHub), and runs with your rights here, so you read it first. The built-in code of
    each kind of block (block_code.py) is part of StudyMap, not of your topics."""
    known = trusted()
    return {node_id: node['data']['code'] for node_id, node in nodes.items()
            if (not only or node_id in only) and (node['data'].get('code') or '').strip()
            and code_key(node['data']['code']) not in known}


def sample_photo() -> str:
    """Two cats on a couch (the COCO photo in Hugging Face's examples), downloaded once. Offline: simple shapes."""
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download('huggingface/cats-image', 'cats_image.jpeg', repo_type='dataset',
                               revision='4613f5f1d3642cc2d56ffdf1b58c9d0f912cdc1f')  # this exact photo
    except Exception:
        from PIL import ImageDraw
        target = storage.APP_FOLDER / 'sample-shapes.png'
        if not target.exists():
            picture = Image.new('RGB', (224, 224), 'white')
            draw = ImageDraw.Draw(picture)
            draw.ellipse((24, 40, 104, 120), fill=(255, 59, 48))
            draw.rectangle((124, 110, 200, 186), fill=(10, 132, 255))
            target.parent.mkdir(parents=True, exist_ok=True)
            picture.save(target)
        return str(target)


# ---------- the run worker (runner.py, in a process of its own) ----------

class Worker:
    """One PyTorch process for the whole app, started at the first run and kept (with the models it loaded).
    It runs in the Python environment you picked (envs.py); picking another starts it again there."""

    def __init__(self) -> None:
        self.process: subprocess.Popen | None = None
        self.connection = None
        self.device = ''
        self.python = ''
        self.lock = asyncio.Lock()

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None and self.connection is not None

    async def start(self, progress, env: dict) -> None:
        progress('Starting PyTorch…' if env['id'] == envs.BUILT_IN else f'Starting PyTorch in “{env["name"]}”…')
        key = secrets.token_bytes(16)
        listener = Listener(('127.0.0.1', 0), authkey=key)
        storage.APP_FOLDER.mkdir(parents=True, exist_ok=True)
        log = open(storage.APP_FOLDER / 'runner.log', 'w', encoding='utf-8')  # what it printed, if it breaks
        environment = {**envs.variables(env), 'HF_HUB_DISABLE_SYMLINKS_WARNING': '1'}
        self.python = env['python']
        self.process = subprocess.Popen([env['python'], str(HERE / 'runner.py'), str(listener.address[1]), key.hex(),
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

    async def go(self, job: dict, progress, env: dict) -> dict:
        """Run a board in an environment; progress(text) hears what happens. Returns the result, or raises RuntimeError."""
        async with self.lock:
            if self.alive() and self.python != env['python']:
                self.stop()
            if not self.alive():
                await self.start(progress, env)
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
envs.before_change(lambda python: WORKER.stop() if WORKER.python == python else None)  # pip can change its files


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


def facts(node: dict, shape: str = '') -> list[str]:
    """The settings that matter, in a few words, for the block on the board: “×12 layers”, “12 heads”, “width 768”.
    shape: its checked output shape, for sizes set to auto."""
    p, kind = params(node), node['data']['kind']
    sizes = layers.parse_shape(shape) if shape.startswith('(') else ()
    width = p.get('dim') if isinstance(p.get('dim'), int) else sizes[-1] if sizes and isinstance(sizes[-1], int) else None

    def number(value) -> str:
        return f'{value:,}' if isinstance(value, int) else str(value)

    found = []
    if kind == 'transformer':
        found = [f'×{p["repeat"]} layers' if p.get('repeat', 1) != 1 else '1 layer', f'{p["heads"]} heads']
        if width:
            found += [f'width {number(width)}', f'MLP {number(width * p.get("mlp_ratio", 4))}']
        found += ['masked'] if p.get('causal') == 'yes' else []
    elif kind == 'mha':
        found = [f'{p["heads"]} heads'] + ([f'width {number(width)}'] if width else []) + \
            (['masked'] if p.get('causal') == 'yes' else [])
    elif kind == 'embedding':
        found = [f'{number(p["vocab"])} tokens × {number(p["dim"])}']
    elif kind == 'patch_embed':
        found = [f'{p["patch"]}×{p["patch"]} patches', f'width {number(p["dim"])}']
    elif kind == 'conv2d':
        found = [f'{p["out_channels"]} filters {p["kernel"]}×{p["kernel"]}'] + \
            ([f'stride {p["stride"]}'] if p.get('stride', 1) != 1 else [])
    elif kind == 'linear':
        found = [f'→ {number(p["out_features"])}']
    elif kind == 'ffn' and width:
        found = [f'{number(width)} → {number(p["hidden"])} → {number(width)}']
    elif kind == 'lm_head':
        found = [f'{number(p["vocab"])} scores']
    elif kind == 'classifier':
        found = [f'{number(p["classes"])} classes']
    elif kind in {'det_tokens', 'take_last'}:
        found = [f'{p["count"]} queries' if kind == 'det_tokens' else f'last {p["count"]}']
    elif kind == 'positional':
        found = [str(p.get('type', 'sine'))]
    elif kind == 'image':
        found = [f'{p["height"]}×{p["width"]}', f'{p["channels"]} channel' + ('s' if p['channels'] != 1 else '')]
    elif kind == 'maxpool':
        found = [f'{p["kernel"]}×{p["kernel"]}']
    elif kind == 'cross_entropy' and str(p.get('target', 'auto')) != 'auto':
        found = [f'target {p["target"]}']
    def numbers(text: str) -> set[str]:
        return set(re.findall(r'\d+', text.replace(',', '')))

    named = numbers(str(node['data'].get('name', '')))
    if kind in {'linear', 'lm_head', 'classifier', 'det_tokens', 'take_last'}:  # “Linear 512”: no “→ 512”
        found = [fact for fact in found if not numbers(fact) <= named]
    return found


def trained_fit(board: dict) -> dict | None:
    """Whether the board can run with a trained model: {'model', 'ok', 'why', 'after'}; None if none is close.
    'after' is a Transformer block to add a missing LayerNorm after."""
    nodes, _, order = graph(board)
    kinds = {node['data']['kind'] for node in nodes.values()}
    if {'tokens', 'image'} <= kinds:
        return None  # text and an image together: a vision-language model, no trained one here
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
    if a and b and a.get('kind') == b.get('kind') == 'text':
        return 0.0 if a.get('text') == b.get('text') else 1.0
    if a and b and a.get('kind') == b.get('kind') == 'image':  # pictures: how far apart their pixels are
        left, right = np.asarray(a['data'], np.float32), np.asarray(b['data'], np.float32)
        return float(np.abs(left - right).mean() / 255) if left.shape == right.shape else None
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


def same_results(a: dict, b: dict) -> bool:
    """Whether two runs gave every block the same output."""
    first, second = a['result']['nodes'], b['result']['nodes']
    if set(first) != set(second):
        return False
    for node_id, block in first.items():
        mine, theirs = block.get('output'), second[node_id].get('output')
        if mine is None and theirs is None:
            continue
        amount = change(theirs, mine)
        if amount is None or amount > 1e-6:
            return False
    return True


# ---------- views as HTML (the Look Inside sheet) ----------

def _piece(text: str) -> str:
    return escape(text).replace(' ', '<span class="lb-space">·</span>').replace('\n', '↵')


def _number(value: float) -> str:
    return f'{value:.3g}' if abs(value) < 1e4 else f'{value:.2e}'


def percent(value: float) -> str:
    """0.076 → '7.6%'; tiny chances keep their digits: 0.00017 → '0.017%'."""
    return f'{value * 100:.1f}%' if value >= 0.001 else f'{value * 100:.2g}%'


def view_html(view: dict | None, width: int = 360, height: int = 220, scale=None, rows: bool = True,
              compact: bool = False, shape: bool = True) -> str:
    """A value as HTML: its shape, its picture (or tokens, or best guesses) and a few of its numbers.
    compact: only the shape and the picture (for the inspector and Compare); shape: False when it shows already."""
    if not view:
        return '<span class="lb-none">—</span>'
    kind = view.get('kind')
    parts = []
    head = [f'<span class="lb-shape">{escape(shape_text(view))}</span>'] \
        if shape and view.get('shape') is not None else []
    if view.get('note') and not compact:
        head.append(f'<span class="lb-note">showing {escape(view["note"])}</span>')
    if kind == 'text':
        return f'<code class="lb-text">{escape(view.get("text", ""))}</code>'
    if head:
        parts.append(f'<div class="lb-head">{" ".join(head)}</div>')
    if kind == 'tokens':
        chips = ''.join('<span class="lb-token lb-masked" title="no right answer here: left out of the loss">'
                        'none<small>−100</small></span>' if token_id == -100 else
                        f'<span class="lb-token">{_piece(piece)}<small>{token_id}</small></span>'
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


def _values(block: dict | None, layer: int, line: int, what: str = 'values') -> list[tuple[str, dict]]:
    """What a line set, in a run (what='grads': the gradients of those values, if the run went backward)."""
    if not block or not block.get('layers'):
        return []
    lines = block['layers'][min(layer, len(block['layers']) - 1)]
    return lines.get(line, {}).get(what, [])


def _statements(source: str) -> set[int]:
    """The lines of the code that hold a statement (lines that run, unless a branch is skipped)."""
    try:
        function = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef))
    except (SyntaxError, StopIteration):
        return set()
    return {node.lineno for node in ast.walk(function) if isinstance(node, ast.stmt) and node is not function}


STEP = re.compile(r'(\d+)\.\s*(.*)')


def steps(source: str) -> list[dict]:
    """What happens inside a block, as steps: [{'number', 'title', 'lines'}].
    A numbered comment (# 1. normalize each token) starts a step, and the lines up to the next number belong to it;
    lines before the first number are its sizes. Without numbered comments, each line is a step, named by its comment."""
    try:
        function = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef))
    except (SyntaxError, StopIteration):
        return []
    comments = {}
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                comments[token.start[0]] = token.string.lstrip('#').strip()
    except (tokenize.TokenError, SyntaxError):
        pass
    lines = sorted({node.lineno for node in ast.walk(function)
                    if isinstance(node, ast.stmt) and node is not function and not isinstance(node, ast.Return)})
    numbered = any(STEP.match(comments.get(line, '')) for line in lines)
    found: list[dict] = []
    for line in lines:
        match = STEP.match(comments.get(line, '')) if numbered else None
        if match:
            found.append({'number': int(match.group(1)), 'title': match.group(2), 'lines': [line], 'numbered': True})
        elif numbered and found:
            found[-1]['lines'].append(line)
        elif numbered:
            found.append({'number': 0, 'title': 'its sizes', 'lines': [line], 'numbered': True})
        else:
            found.append({'number': len(found) + 1, 'title': comments.get(line, ''), 'lines': [line], 'numbered': False})
    return found


def step_values(block: dict | None, layer: int, step: dict, what: str = 'values') -> list[tuple[str, dict]]:
    """The values a step set (each name's last value), in a run; what='grads': their gradients (going backward)."""
    found: dict[str, dict] = {}
    if not block or not block.get('layers'):
        return []
    lines = block['layers'][min(layer, len(block['layers']) - 1)]
    for line in step['lines']:
        for name, value in lines.get(line, {}).get(what, []):
            found.pop(name, None)
            found[name] = value
    return list(found.items())


def weight_bars(norms: dict[str, float]) -> str:
    """Each weight's gradient size, as bars."""
    top = max(norms.values(), default=0) or 1
    rows = ''.join(f'<div class="lb-guess"><span class="lb-guess-label">{escape(name)}</span>'
                   f'<span class="lb-guess-bar sm-grad-bar"><span style="width:{max(2, value / top * 100):.0f}%">'
                   f'</span></span><span class="lb-guess-value">{_number(value)}</span></div>'
                   for name, value in norms.items())
    return f'<div class="lb-guesses">{rows}</div>'


_thumbs: dict[tuple, str] = {}


def thumbnail(path: str, size: int = 220) -> str:
    """A photo, small, as a data URL (for its block on the board)."""
    try:
        key = (path, os.path.getmtime(path), size)
        if key not in _thumbs:
            with Image.open(path) as photo:
                photo = photo.convert('RGB')
                photo.thumbnail((size, size), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                photo.save(buffer, 'JPEG', quality=82)
            _thumbs[key] = 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()
        return _thumbs[key]
    except (OSError, ValueError):
        return ''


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

        def cell(values: list, other: list | None = None, block: dict | None = None) -> str:
            found = []
            gradients = dict(_values(block, layer, number, 'grads'))
            for name, value in values:
                partner = dict(other).get(name) if other is not None else None
                scale = None
                if partner is not None and value.get('stats') and partner.get('stats'):
                    scale = (min(value['stats']['min'], partner['stats']['min']),
                             max(value['stats']['max'], partner['stats']['max']))
                found.append(f'<div class="lb-named"><span class="lb-name">{escape(name)}</span>'
                             f'{view_html(value, width, 200, scale)}</div>')
                if name in gradients:
                    found.append(f'<div class="lb-named lb-grad"><span class="lb-name">∂loss/∂{escape(name)}</span>'
                                 f'{view_html(gradients[name], width, 160)}</div>')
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
        row(code, times + cell(left, None, a), cell(right, left, b) if comparing else '',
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

# ----- Step by Step: the walk, and what its drawings stand for -----

# which step of the built-in code each box of the attention (C) and feed-forward (D) drawings stands for
INSIDE_ATTENTION = {'transformer': {'qkv': 2, 'scores': 3, 'softmax': 4, 'concat': 5, 'proj': 6},
                    'mha': {'qkv': 1, 'scores': 2, 'softmax': 3, 'concat': 4, 'proj': 5}}
INSIDE_FFN = {'transformer': {'norm': 7, 'widen': 8, 'narrow': 9}, 'ffn': {'widen': 1, 'narrow': 2}}


def latest_run(runs: list[dict], shown: dict | None, node_id: str) -> dict | None:
    """The run a block shows: the shown run, or when that one ran only some blocks (the selected ones) without this
    one, the newest run before it that ran this block."""
    if shown is None:
        return None
    for item in reversed(runs[:runs.index(shown) + 1]):
        if node_id in item['result']['nodes']:
            return item
    return None


def block_source(node: dict, block: dict | None) -> str:
    """A block's code: as it ran, else its own, else the built-in code of its kind."""
    return (block or {}).get('source') or node['data'].get('code') or default_code(node['data']['kind'])


def block_steps(node: dict, record: dict | None) -> list[dict]:
    """The steps inside a block (from its code), when it has more than one."""
    block = record['result']['nodes'].get(node['id']) if record else None
    found = steps(block_source(node, block))
    return found if len(found) >= 2 else []


def tour_stops(board: dict, record: dict | None) -> list[tuple[str, int | None]]:
    """Where Back and Next go: each block in the order it runs (node id, None), then each step inside it."""
    nodes, _, order = graph(board)
    stops = []
    for node_id in order:
        stops.append((node_id, None))
        stops += [(node_id, n) for n in range(len(block_steps(nodes[node_id], record)))]
    return stops


def inside_steps(node: dict, found: list[dict], table: dict) -> dict[str, int]:
    """Which step (its index in found) each box of a drawing stands for. Only for the built-in code."""
    if node['data'].get('code'):
        return {}
    index = {step['number']: n for n, step in enumerate(found)}
    return {box: index[number] for box, number in table.get(node['data']['kind'], {}).items() if number in index}


def head_pictures(view: dict | None, count: int = 4) -> list[str]:
    """Where each head's tokens looked (rows: tokens, blue: where they look), from a run's (heads, T, T) values."""
    if not view or view.get('kind') != 'grid':
        return []
    data = np.asarray(view['data'], np.float32)
    return [picture({'kind': 'heat', 'data': data[n]}, 84, 84, scale=(0.0, 1.0))['url']
            for n in range(min(count, len(data)))]


def notes_box(read, save, files: str, title: str, placeholder: str) -> None:
    """Notes written right where you are: shown as text (the pencil changes them), or while empty, a box to write in.
    read() gives the text; save(text) keeps it, when you leave the box."""
    box = ui.column().classes('w-full gap-1 sm-block-notes')

    def show(editing: bool) -> None:
        box.clear()
        text = read()
        with box:
            with ui.row().classes('w-full items-center no-wrap gap-1'):
                ui.icon('sym_r_edit_note').classes('sm-block-notes-icon')
                ui.label(title).classes('sm-block-notes-title grow')
                if text.strip() and not editing:
                    ui.button(icon='sym_r_edit', on_click=lambda: show(True)) \
                        .props('flat round dense size=sm color=primary').tooltip('Write here')
            if text.strip() and not editing:
                ui.html(notes.render(text, files)).classes('sm-notes nicegui-markdown sm-panel-notes w-full')
                return
            area = ui.textarea(value=text, placeholder=placeholder) \
                .props('outlined autogrow dense').classes('w-full sm-block-notes-input')

            def done() -> None:
                save(area.value)
                if area.value.strip():
                    show(False)
            area.on('blur', done)
            if editing:
                area.run_method('focus')

    show(False)


class LabPanel:
    """The run bar above a part's board, and everything that shows a run (see the module doc)."""

    def __init__(self, page, auto: bool = True) -> None:
        self.page = page
        self.weights = ''  # chosen: 'random' or a trained model; '' = the best that fits
        self.running = False
        self.progress = ''
        self.shown = -1  # which run the board shows (-1: the newest)
        self.direction = 'forward'  # what the board shows of a run: outputs, or (backward) their gradients
        self.sheet_progress = None  # the Step by Step sheet's progress, while it is open
        self.code_open: set[str] = set()  # the blocks whose code is open in the panel
        self.host = ui.element('div')  # the sheets live here: not in the bar or inspector, which are redrawn
        if auto:
            with self.host:
                ui.timer(0.8, self.first_run, once=True)

    async def first_run(self) -> None:
        """Opening a part runs its board, so each block shows its real result right away: once, and again while some
        block has no run (like after a block's own page ran only the blocks up to it)."""
        nodes = graph(self.page.board_data)[0]
        if nodes and any(self.run_for(node_id) is None for node_id in nodes):
            await self.run(quiet=True)

    # ----- the sample: on the board's input block (a sentence, or a photo) -----

    def input_node(self, kind: str) -> dict | None:
        """The block the sample is on: the first Image block, or for text the first Text block (else the first
        Tokenizer with nothing before it)."""
        nodes, edges, order = graph(self.page.board_data)
        if kind == 'text':
            fed = {target for _, target in edges}
            return next((nodes[node_id] for node_id in order if nodes[node_id]['data']['kind'] == 'text'), None) or \
                next((nodes[node_id] for node_id in order
                      if nodes[node_id]['data']['kind'] == 'tokens' and node_id not in fed), None)
        return next((nodes[node_id] for node_id in order if nodes[node_id]['data']['kind'] == kind), None)

    @property
    def text(self) -> str:
        node = self.input_node('text')
        return node['data'].get('sample', DEFAULT_TEXT) if node else DEFAULT_TEXT

    @property
    def image(self) -> str:
        """The photo that goes in (its file), or ''."""
        node = self.input_node('image')
        pictures = self.images()
        wanted = node['data'].get('photo') if node else None
        return next((path for path, name in pictures.items() if name == wanted), next(iter(pictures), ''))

    def set_text(self, text: str) -> None:
        node = self.input_node('text')
        if node and text != self.text:
            self.page.set_data(node['id'], {'sample': text})
            self.show_on_board()

    def set_image(self, path: str) -> None:
        node = self.input_node('image')
        if node and path:
            self.page.set_data(node['id'], {'photo': Path(path).name})
            self.show_on_board()

    def sample_editor(self, on_enter=None, big: bool = False) -> None:
        """Change the sample: the sentence, or which photo (and add one). on_enter: async, after a change."""
        inputs = self.inputs()

        async def changed(path: str | None = None) -> None:
            if path is None:
                self.set_text(text.value)
            else:
                self.set_image(path)
            if on_enter:
                await on_enter()

        if 'text' in inputs:
            with ui.row().classes('sm-sample w-full items-center no-wrap gap-1' + (' sm-sample-big' if big else '')):
                ui.icon('sym_r_text_fields').classes('sm-sample-icon')
                text = ui.input(value=self.text, placeholder='A sentence to run through the model') \
                    .props('dense borderless').classes('grow')
                text.on('blur', lambda: self.set_text(text.value))
                text.on('keydown.enter', lambda: changed())
        if 'image' in inputs:
            pictures = self.images()
            with ui.row().classes('sm-sample-photos w-full items-center gap-2'):
                for path, name in list(pictures.items())[:12]:
                    photo = ui.element('img') \
                        .classes('sm-sample-photo' + (' sm-sample-photo-on' if path == self.image else '')) \
                        .on('click', lambda path=path: changed(path))
                    photo._props.update(src=thumbnail(path, 160), alt=name, title=name, draggable='false')
                upload = ui.upload(auto_upload=True, on_upload=lambda e: self.add_photo(e, on_enter)) \
                    .props('accept=image/*').classes('sm-offscreen')
                ui.button('Add Photo…', icon='sym_r_add_photo_alternate',
                          on_click=lambda: upload.run_method('pickFiles')).props('flat dense no-caps').classes('sm-tinted')
        if inputs == {'tensor'}:
            ui.label('Random numbers go in, in the shape set on the input block.').classes('sm-tertiary text-sm')

    # ----- runs -----

    @property
    def runs(self) -> list[dict]:
        return RUNS.setdefault(self.page.path, [])

    def run_named(self, name: str | None) -> dict | None:
        return next((item for item in self.runs if item['name'] == name), None)

    def current(self) -> dict | None:
        return self.runs[self.shown] if self.runs and -len(self.runs) <= self.shown < len(self.runs) else None

    def images(self) -> dict[str, str]:
        """The photos a run can use: this part's, else a sample photo (two cats), so an image always goes in."""
        found = {str(file): file.name for file in storage.files(self.page.path)
                 if file.suffix.lower() in RUNNABLE_PHOTOS}
        if not found and SAMPLE_PHOTO['path']:
            found[SAMPLE_PHOTO['path']] = 'cats.jpg (a sample)'
        return found

    def inputs(self) -> set[str]:
        """What the board takes in: 'text' (a Text block or a Tokenizer), 'image', 'tensor'."""
        kinds = {node['data']['kind'] for node in graph(self.page.board_data)[0].values()}
        return (kinds & {'image', 'tensor'}) | ({'text'} if kinds & {'text', 'tokens'} else set())

    def sample_name(self) -> str:
        """The sample, as a run names it: “the sentence”, the photo's name, or random numbers."""
        return f'“{self.text.strip()}”' if 'text' in self.inputs() else \
            Path(self.image).name if 'image' in self.inputs() else 'random numbers'

    def chosen_weights(self, fit: dict | None) -> str:
        if self.weights == 'random' or fit is None or not fit['ok']:
            return 'random'
        return fit['model']

    def job(self, weights: str, only: set[str] | None = None) -> dict:
        """What the worker runs: the board's blocks (or only these), their connections and the sample."""
        nodes, edges, _ = graph(self.page.board_data)
        if only:
            nodes = {node_id: node for node_id, node in nodes.items() if node_id in only}
            edges = [(source, target) for source, target in edges if source in only and target in only]
        sample = {}
        if 'text' in self.inputs():
            sample['text'] = self.text
        if 'image' in self.inputs():
            sample['image'] = self.image
        return {'op': 'run', 'weights': weights, 'sample': sample, 'edges': edges,
                'nodes': [{'id': node_id, 'kind': node['data']['kind'], 'name': node['data'].get('name', ''),
                           'params': params(node), 'code': node['data'].get('code') or None}
                          for node_id, node in nodes.items()]}

    async def run_selected(self, ids: list[str]) -> dict | None:
        """▶ Run Selected, on the board: only the selected blocks, and what feeds them."""
        return await self.run(chosen=set(ids or []))

    def run_for(self, node_id: str) -> dict | None:
        return latest_run(self.runs, self.current(), node_id)

    def upstream(self, chosen: set[str]) -> set[str]:
        """These blocks, and every block that feeds them."""
        nodes, edges, _ = graph(self.page.board_data)
        chosen = chosen & set(nodes)
        found, waiting = set(chosen), list(chosen)
        while waiting:
            node_id = waiting.pop()
            for source, target in edges:
                if target == node_id and source not in found:
                    found.add(source)
                    waiting.append(source)
        return found

    def check_sample(self) -> list:
        """The data gates (gates.py) on the sample, before it goes into the model."""
        found = []
        if 'text' in self.inputs():
            found += gates.check_text(self.text)
        if 'image' in self.inputs() and self.image:
            node = self.input_node('image')
            channels = params(node).get('channels', 3) if node else 3
            found += gates.check_image(self.image, channels if isinstance(channels, int) else 3)
        return found

    async def run_anyway(self, findings: list) -> bool:
        """The sample was stopped by the data gates: say why. Running it anyway shows what bad data does."""
        with self.host, ui.dialog() as dialog, ui.card().classes('sm-settings sm-gate-card w-full max-w-md p-5 gap-2'):
            with ui.row().classes('items-center no-wrap gap-2'):
                ui.icon('sym_r_block').classes('sm-gate-icon')
                ui.label('The data check stopped this sample').classes('text-[17px] font-semibold')
            ui.label('In a real pipeline it would not reach the model:').classes('sm-secondary text-sm')
            for finding in findings:
                ui.label(str(finding)).classes('sm-gate ' + ('sm-gate-stop' if finding.level == gates.STOP
                                                            else 'sm-gate-warn'))
            with ui.row().classes('w-full justify-end gap-2 mt-2'):
                ui.button('Cancel', on_click=lambda: dialog.submit(False)).props('flat no-caps')
                ui.button('Run Anyway', on_click=lambda: dialog.submit(True)) \
                    .props('unelevated rounded no-caps color=negative')
        answer = await dialog
        dialog.delete()
        return bool(answer)

    async def review_code(self, foreign: dict[str, str]) -> bool:
        """Code on this board that this computer didn't write or approve: show it, and run it only if you trust it."""
        nodes = graph(self.page.board_data)[0]
        with self.host, ui.dialog() as dialog, ui.card().classes('sm-settings sm-gate-card w-full max-w-2xl p-5 gap-2'):
            with ui.row().classes('items-center no-wrap gap-2'):
                ui.icon('sym_r_shield').classes('sm-gate-icon sm-review-icon')
                ui.label('Code from another computer').classes('text-[17px] font-semibold')
            many = len(foreign) != 1
            ui.label(f'{len(foreign)} block{"s" if many else ""} on this board {"run their" if many else "runs its"} '
                     'own code, which came with your topics from GitHub. StudyMap runs it with your rights on this '
                     'computer, so read it first. Once you trust it, it runs here without asking (until it changes).') \
                .classes('sm-secondary text-sm')
            with ui.column().classes('w-full gap-2 sm-review-list'):
                for node_id, code in foreign.items():
                    ui.label(node_name(nodes[node_id])).classes('text-[14px] font-semibold mt-1')
                    ui.code(code, language='python').classes('w-full sm-review-code')
            with ui.row().classes('w-full justify-end gap-2 mt-2'):
                ui.button('Not Now', on_click=lambda: dialog.submit(False)).props('flat no-caps')
                ui.button('Trust and Run', icon='sym_r_play_arrow', on_click=lambda: dialog.submit(True)) \
                    .props('unelevated rounded no-caps')
        answer = await dialog
        dialog.delete()
        if answer:
            trust(foreign.values())
        return bool(answer)

    async def run(self, quiet: bool = False, part: str | None = None, chosen: set[str] | None = None) -> dict | None:
        """Run the board on the sample; it becomes the newest run (A, B, C…). quiet: say nothing if it can't run.
        part: only this block, and what feeds it; chosen: only these blocks (selected), and what feeds them."""
        if self.running:
            return None
        nodes, _, _ = graph(self.page.board_data)
        if not nodes:
            if not quiet:
                ui.notify('Add some blocks to the board first.')
            return None
        if 'image' in self.inputs() and not self.image:
            SAMPLE_PHOTO['path'] = await run.io_bound(sample_photo)
            self.show_on_board()
        if 'text' in self.inputs() and not self.text.strip():
            if not quiet:
                ui.notify('Write a sentence on the Text block first.', type='warning')
            return None
        findings = await run.io_bound(self.check_sample)
        if gates.stopped(findings) and (quiet or not await self.run_anyway(findings)):
            return None
        env = envs.chosen()
        info = await run.io_bound(envs.look, env)
        if info['error'] or info['missing']:
            if quiet:
                return None
            if not envs.can_change(env):
                ui.notify(f'Running blocks needs PyTorch. In a terminal, in the StudyMap folder: {INSTALL}',
                          type='warning', multi_line=True, close_button=True, timeout=0)
            else:
                ui.notify(f'“{env["name"]}” ' + (info['error'] or 'needs ' + ', '.join(info['missing']) +
                                                  ' to run boards.'), type='warning', multi_line=True)
                await self.open_envs(env['id'])
            return None
        only = self.upstream({part} if part else chosen or set())
        foreign = untrusted(nodes, only)
        if foreign and (quiet or not await self.review_code(foreign)):
            self.bar.refresh()  # it offers “Review code”
            return None
        fit = trained_fit(self.page.board_data)
        weights = self.chosen_weights(fit)
        self.running = True
        self.set_progress('Starting…')
        try:
            result = await WORKER.go(self.job(weights, only), self.set_progress, env)
        except Exception as error:  # the worker broke, or could not start: say why, and stay usable
            if not quiet:
                ui.notify(f'The run failed: {error}', type='negative', multi_line=True, close_button=True)
            return None
        finally:
            self.running = False
            self.set_progress('')
        COUNTED[self.page.path] = COUNTED.get(self.page.path, 0) + 1
        record = {'name': _letters(COUNTED[self.page.path] - 1), 'sample': self.sample_name(), 'weights': weights,
                  'env': '' if env['id'] == envs.BUILT_IN else env['name'], 'only': len(only),
                  'checks': [str(finding) for finding in findings + gates.check_outputs(result)],
                  'result': result, 'logic': self.page.logic, 'when': datetime.now(),
                  'names': {node_id: node['data'].get('name', '') for node_id, node in nodes.items()}}
        runs = self.runs
        runs.append(record)
        del runs[:-KEEP_RUNS]
        self.shown = -1
        self.show_on_board()
        self.page.board.run_method('glow', list(result['nodes']))  # what ran lights up
        self.bar.refresh()
        if self.page.selected and self.page.node(self.page.selected):
            self.page.inspect(self.page.selected)
        return record

    def set_progress(self, text: str) -> None:
        self.progress = text
        for label in (getattr(self, 'progress_label', None), self.sheet_progress):
            if label is not None and not label.is_deleted:
                label.set_text(text)
        if hasattr(self, 'run_button') and not self.run_button.is_deleted:
            if self.running:
                self.run_button.props('loading')
            else:
                self.run_button.props(remove='loading')

    # ----- the board shows the run -----

    def decorate(self, status: dict) -> dict:
        """Add the sample to the input blocks, and the runs to the shape checks: each block shows its real output from
        the shown run, small (or, going backward, its gradient: how the loss changes with it). A block that run left
        out (only selected blocks ran) shows its newest earlier run."""
        current = self.current()
        nodes = status.setdefault('nodes', {})
        board_nodes, _, _ = graph(self.page.board_data)
        text_node = self.input_node('text') if 'text' in self.inputs() else None
        for node_id, node in board_nodes.items():
            info = nodes.setdefault(node_id, {})
            for key in ('sample', 'run', 'ran'):
                info.pop(key, None)
            info['facts'] = facts(node, info.get('shape', ''))
            if text_node and node_id == text_node['id']:
                info['sample'] = {'text': f'“{self.text}”'}
            elif node['data']['kind'] == 'image':
                photo = self.image
                info['sample'] = {'img': thumbnail(photo), 'text': Path(photo).name} if photo else \
                    {'text': 'Runs on a sample photo (or add yours)'}
            record = self.run_for(node_id)
            block = record['result']['nodes'].get(node_id) if record else None
            if not block:
                continue
            info['ran'] = record is current
            if node['data']['kind'] in {'text', 'image'} and not block.get('error'):
                continue  # its sample shows already: the run would show it again
            backward = self.direction == 'backward' and record['result'].get('backward')
            out = block.get('output')
            gradient = backward and block.get('grad')
            if gradient:
                out = block['grad']
            shown = picture(out, 150, 54) if out else None
            text = ''
            if out and out.get('kind') == 'tokens':
                text = ' | '.join(piece or '–' for piece in out['pieces'][:12])
            elif out and out.get('kind') == 'top':
                text = ' · '.join(f'{label.strip() or label}' for label, _ in out['top'][-1][:3])
            elif out and out.get('kind') == 'text':
                text = ('loss ' if is_loss(node['data']) else '') + out['text']
            info['run'] = {'name': f'{record["name"]} · ∂loss' if gradient else record['name'],
                           'shape': shape_text(out), 'img': shown['url'] if shown else '',
                           'text': text[:80], 'error': block.get('error') or '', 'grad': bool(gradient),
                           'old': record is not current}
        return status

    def show_on_board(self) -> None:
        self.page.board.set_status(self.decorate(self.page.status))

    # ----- the bar above the board -----

    @ui.refreshable_method
    def bar(self) -> None:
        if not graph(self.page.board_data)[0]:
            return
        fit = trained_fit(self.page.board_data)
        with ui.row().classes('sm-runbar w-full items-center gap-2'):
            self.run_button = ui.button('Run', icon='sym_r_play_arrow', on_click=lambda: self.run()) \
                .props('unelevated rounded no-caps').classes('sm-run') \
                .tooltip('Run the sample through every block: each one shows what came out')
            if self.running:
                self.run_button.props('loading')
            ui.button('Step by Step', icon='sym_r_format_list_numbered', on_click=lambda: self.open_steps()) \
                .props('flat no-caps').classes('sm-tinted') \
                .tooltip('Every block in order, with what happens inside it and the real numbers')
            with ui.row().classes('sm-runbar-info grow items-center no-wrap gap-2 min-w-0'):
                self.progress_label = ui.label(self.progress).classes('sm-tertiary text-xs')
                record = self.current()
                if record and not self.progress:
                    result = record['result']
                    where = 'GPU' if 'CPU' not in result['device'] else 'CPU'
                    stale = record['logic'] != self.page.logic
                    part = f' · {record["only"]} blocks' if record.get('only') else ''
                    ui.label(f'Run {record["name"]}{part} · {record["sample"]} · {result["ms"]} ms on the {where}'
                             + (' · the board changed since' if stale else '')) \
                        .classes('sm-secondary text-xs truncate')
                    if record.get('checks'):
                        stop = any(check.startswith('✋') for check in record['checks'])
                        with ui.label(f'{"✋" if stop else "⚠"} data').classes('sm-gate-chip' + (' sm-gate-chip-stop'
                                                                                               if stop else '')):
                            ui.tooltip('\n'.join(record['checks'])).classes('sm-gate-tip')
                    backward = result.get('backward')
                    if backward and backward.get('loss') is not None:
                        ui.label(f'loss {backward["loss"]:.3g}').classes('sm-guess sm-loss') \
                            .tooltip('How wrong the model is on this sample. Backward shows each block’s gradient: '
                                     'how the loss changes with what came out of it.')
                        ui.toggle({'forward': 'Forward', 'backward': 'Backward'}, value=self.direction,
                                  on_change=lambda e: self.set_direction(e.value)) \
                            .props('dense no-caps unelevated rounded toggle-color=primary').classes('sm-direction')
                    elif backward and backward.get('error'):
                        ui.label(f'backward: {backward["error"]}').classes('text-negative text-xs truncate')
                elif not record and not self.progress:
                    ui.label('Run runs every block. To run only some: drag a box around them, then ▶ Run Selected.') \
                        .classes('sm-tertiary text-xs truncate')
            foreign = untrusted(graph(self.page.board_data)[0])
            if foreign:
                ui.button('Review Code', icon='sym_r_shield', on_click=lambda: self.run()) \
                    .props('flat dense no-caps').classes('sm-review-chip') \
                    .tooltip(f'{len(foreign)} block{"s" if len(foreign) != 1 else ""} here run code that came from '
                             'another computer: read it, then run it if you trust it')
            self.settings(fit)
            if len(self.runs) > 1:
                names = {n - len(self.runs): f'Run {item["name"]}' for n, item in enumerate(self.runs)}
                ui.select(names, value=self.shown if self.shown in names else -1, on_change=self.show_run) \
                    .props('dense borderless options-dense').classes('sm-weights sm-runs') \
                    .tooltip('Which run the board shows')
                ui.button('Compare', icon='sym_r_compare_arrows', on_click=self.open_compare) \
                    .props('flat dense no-caps').classes('sm-tinted')

    def settings(self, fit: dict | None) -> None:
        """Which weights, and which Python environment."""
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
        env = envs.chosen()
        with ui.button(env['name'], icon='sym_r_deployed_code').props('flat dense no-caps').classes('sm-env-button'):
            ui.tooltip('Where the blocks run: a Python environment, with its libraries')
            with ui.menu().classes('sm-env-menu'):
                for item in envs.every():
                    with ui.item(on_click=lambda item=item: self.use_env(item)):
                        with ui.item_section().props('side'):
                            ui.icon('sym_r_check').classes('sm-env-tick' + ('' if item['id'] == env['id'] else ' invisible'))
                        with ui.item_section():
                            ui.item_label(item['name'])
                            ui.item_label({'built in': 'StudyMap’s own', 'yours': 'yours'}.get(item['where'], item['where'])) \
                                .props('caption')
                ui.separator()
                with ui.item(on_click=lambda: self.open_envs()):
                    with ui.item_section().props('side'):
                        ui.icon('sym_r_tune')
                    with ui.item_section():
                        ui.item_label('Environments & Libraries…')

    def use_env(self, env: dict) -> None:
        envs.choose(env['id'])
        self.bar.refresh()

    def set_direction(self, direction: str) -> None:
        self.direction = direction
        self.show_on_board()

    async def open_envs(self, show: str | None = None, adding: str = '') -> None:
        with self.host:
            await envs.manager(show, adding)
        if not self.page.board.is_deleted:
            self.bar.refresh()

    async def add_library(self, name: str) -> None:
        """A block's code imports a library the environment doesn't have: add it there (or in a new one)."""
        env = envs.chosen()
        await self.open_envs(env['id'] if envs.can_change(env) else 'new', name)

    def show_run(self, e) -> None:
        self.shown = e.value
        self.show_on_board()
        self.bar.refresh()
        if self.page.selected:
            self.page.inspect(self.page.selected)

    def board_changed(self) -> None:
        self.bar.refresh()

    async def add_photo(self, e, then=None) -> None:
        file = storage.new_file_path(self.page.path, e.file.name)
        await e.file.save(file)
        self.page.files_changed()
        self.set_image(str(file))
        if then:
            await then()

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
        """A block in the panel: the sample that goes in, what came out (in its latest run), and inside it: its code,
        step by step, with the real value after each step. Change the code and ▶ Run it right here."""
        node_id, kind = node['id'], node['data']['kind']
        record = self.run_for(node_id)
        block = record['result']['nodes'].get(node_id) if record else None
        with ui.column().classes('sm-block-run w-full gap-1'):
            if self.inputs() & {'text', 'image'}:
                ui.label('Sample · what goes in').classes('sm-panel-caption')
                self.sample_editor(self.run)
            ui.label(f'Run {record["name"]} · what came out' if block else 'Run').classes('sm-panel-caption mt-1')
            if block and record is not self.current():
                ui.label(f'Run {self.current()["name"]} ran only the selected blocks, so this is the latest run of '
                         'this one.').classes('sm-tertiary text-[12px] leading-snug')
            if block:
                if block.get('error'):
                    ui.label(block['error']).classes('text-negative text-[13px] leading-snug')
                    self.library_button(block['error'])
                out = shape_text(block.get('output'))
                if out:
                    ins = ' + '.join(shape_text(item) for item in block.get('inputs', [])) or 'the sample'
                    ui.label(f'{ins} → {out}').classes('lb-shape')
                if block.get('output') and kind not in {'text', 'image'}:
                    ui.html(view_html(block['output'], 340, 80, rows=False, compact=True, shape=False)) \
                        .classes('w-full')
                if block.get('grad'):
                    ui.label('Backward · ∂loss/∂out').classes('sm-panel-caption sm-grad-name mt-1')
                    ui.html(view_html(block['grad'], 340, 70, rows=False, compact=True)).classes('w-full')
            else:
                ui.label('Run it to see the real numbers that go in and come out.') \
                    .classes('sm-secondary text-[13px] leading-snug')
        self.block_code(node, block)
        with ui.row().classes('w-full items-center no-wrap gap-1'):
            ui.button('Step by Step', icon='sym_r_format_list_numbered',
                      on_click=lambda: self.open_steps(node_id, run_now=block is None)) \
                .props('flat no-caps').classes('sm-tinted grow') \
                .tooltip('This block in the whole model, with drawings, step by step')
            ui.button('Full Code', icon='sym_r_open_in_full', on_click=lambda: self.open_inside(node_id)) \
                .props('flat no-caps').classes('sm-tinted') \
                .tooltip('Its code full size, line by line, and two runs side by side')

    def block_code(self, node: dict, block: dict | None) -> None:
        """Inside a block, in the panel: its code, a step at a time (numbered comments make the steps), with the value
        each step made in the run. The pencil changes the code; ▶ Run runs the block (and what feeds it)."""
        node_id, kind = node['id'], node['data']['kind']
        state = {'editing': False}
        box = ui.column().classes('sm-block-code w-full gap-1')

        async def save(code: str) -> None:
            code = '' if code.strip() == default_code(kind).strip() else code
            trust([code])  # written here: this computer's own
            self.page.set_data(node_id, {'code': code})
            state['editing'] = False
            draw()
            await self.run(part=node_id)

        def edit(on: bool) -> None:
            state['editing'] = on
            self.code_open.add(node_id)
            draw()

        def draw() -> None:
            box.clear()
            count = len(steps(block_source(node, block)))
            opened = self.code_open
            with box, ui.expansion('Inside · its code', icon='sym_r_code',
                                   caption=f'{count} step{"s" if count != 1 else ""} · the value after each · edit, run',
                                   value=node_id in opened,
                                   on_value_change=lambda e: opened.add(node_id) if e.value else opened.discard(node_id)) \
                    .classes('sm-fold sm-fold-small w-full'):
                with ui.row().classes('w-full items-center no-wrap gap-1'):
                    if node['data'].get('code'):
                        ui.label('yours').classes('sm-tag')
                    ui.space()
                    if not state['editing']:
                        ui.button(icon='sym_r_edit', on_click=lambda: edit(True)) \
                            .props('flat round dense size=sm color=primary').tooltip('Change its code')
                    ui.button('Run', icon='sym_r_play_arrow', on_click=lambda: self.run(part=node_id)) \
                        .props('unelevated rounded dense no-caps').classes('sm-block-code-run') \
                        .tooltip('Run this block (and the blocks that feed it) on the sample')
                if state['editing']:
                    editor = ui.codemirror(node['data'].get('code') or default_code(kind), language='Python') \
                        .classes('sm-code-editor sm-block-editor w-full')
                    with ui.row().classes('items-center gap-1'):
                        ui.button('Run My Code', icon='sym_r_play_arrow', on_click=lambda: save(editor.value)) \
                            .props('unelevated rounded dense no-caps')
                        ui.button('Original', on_click=lambda: save('')).props('flat dense no-caps') \
                            .tooltip('Back to the original code of this kind of block')
                        ui.button('Cancel', on_click=lambda: edit(False)).props('flat dense no-caps')
                    ui.label('p: its settings · w: its weights · sample: the sample. “# 1. what it does” comments '
                             'make the steps.').classes('sm-tertiary text-[11.5px] leading-snug')
                    return
                source = block_source(node, block)
                lines = [re.sub(r'\s*<span class="c1">.*?</span>', '', line) for line in code_lines(source)]
                ran = set(block['layers'][0]) if block and block.get('layers') else set()
                repeats = len((block or {}).get('layers', []))
                if repeats > 1:
                    ui.label(f'The values of layer 1 of {repeats} (Step by Step goes through all of them)') \
                        .classes('sm-tertiary text-[11.5px]')
                for step in steps(source):
                    skipped = bool(ran) and not any(line in ran for line in step['lines'])
                    with ui.column().classes('sm-block-step w-full gap-1' + (' sm-sbs-skipped' if skipped else '')):
                        with ui.row().classes('w-full items-center no-wrap gap-2'):
                            ui.label(str(step['number']) if step['number'] else '·').classes('sm-sbs-number')
                            ui.label(step['title'] or 'this line').classes('text-[13px] font-medium leading-snug')
                        code = ''.join(f'<div>{lines[line - 1] or " "}</div>' for line in step['lines']
                                       if line <= len(lines))
                        ui.html(f'<div class="sm-sbs-code codehilite">{code}</div>').classes('w-full')
                        values = step_values(block, 0, step)
                        sizes = [(name, value) for name, value in values if value.get('kind') == 'text']
                        if sizes:
                            ui.label('  ·  '.join(f'{name} = {value["text"]}' for name, value in sizes)) \
                                .classes('sm-sbs-sizes sm-block-sizes')
                        for name, value in [(name, value) for name, value in values if value.get('kind') != 'text'][:2]:
                            ui.label(name).classes('lb-name')
                            ui.html(view_html(value, 330, 60, rows=False, compact=True)).classes('w-full')
                if not block:
                    ui.label('▶ Run shows the value after each step.').classes('sm-tertiary text-[12px]')

        draw()

    def library_button(self, error: str | None) -> None:
        """When a block's code imports a library its environment doesn't have: a button to add it."""
        name = envs.missing_module(error)
        if name:
            ui.button(f'Add {name}', icon='sym_r_download', on_click=lambda: self.add_library(name)) \
                .props('unelevated rounded dense no-caps').classes('self-start') \
                .tooltip('Add this library to the Python environment the blocks run in')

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
                        self.library_button(block['error'])
                if state['editing']:
                    editor = ui.codemirror(source(), language='Python').classes('sm-code-editor w-full')
                    with ui.row().classes('gap-2'):
                        ui.button('Run My Code', icon='sym_r_play_arrow',
                                  on_click=lambda: save(editor.value)).props('unelevated rounded no-caps')
                        ui.button('Back to the Original', on_click=lambda: save('')).props('flat no-caps')
                        ui.button('Cancel', on_click=cancel).props('flat no-caps')
                    ui.label('Your code is kept with this block on the board. The variables p (settings), w (weights) '
                             'and sample are there for you; torch, F, math and np too. Import any library of the '
                             'environment the blocks run in. Comments like “# 1. what it does” make the steps of '
                             'Step by Step.').classes('sm-tertiary text-xs')
                else:
                    changed = block_a and block_b and block_a.get('source') != block_b.get('source')
                    if changed:  # line numbers differ: show the newer code, with its own numbers
                        ui.label(f'The code changed between Run {state["a"]} and Run {state["b"]}, so these are '
                                 f'Run {state["b"]}’s lines and numbers. Step by Step compares what came out.') \
                            .classes('sm-live-hint')
                        ui.html(block_html(block_b, None, state['layer'], block_b['source'])).classes('codehilite w-full')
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
            trust([code])  # written here: this computer's own
            self.page.set_data(node_id, {'code': code})
            state['editing'] = False
            await rerun()

        async def rerun() -> None:
            before = state['a']
            record = await self.run(part=node_id)
            if record:
                state['a'], state['b'] = (before, record['name']) if before else (record['name'], None)
            draw()

        draw()
        dialog.open()
        await dialog

    # ----- Step by Step: the sample, then each block, with what happens inside it -----

    async def open_steps(self, focus: str | None = None, run_now: bool = False) -> None:
        """The model as a walk through drawings: A the whole model, B inside the block you are on, C inside its
        attention (head by head), D inside its feed-forward. Below them: that step with its real numbers and code, and
        your notes on it. Back and Next go through every block, and every step inside it.
        focus: a block to start at; run_now: run first."""
        state = {'b': None, 'layer': {}, 'at': (focus, None)}
        with self.host, ui.dialog().props('maximized') as dialog, ui.card().classes('sm-inside w-full p-0 gap-0'):
            with ui.row().classes('sm-sheet-bar w-full items-center no-wrap px-2 gap-2'):
                ui.button(icon='sym_r_close', on_click=dialog.close).props('flat round')
                with ui.column().classes('gap-0 min-w-0'):
                    ui.label('Step by Step').classes('text-[17px] font-semibold')
                    subtitle = ui.label('').classes('sm-tertiary text-xs truncate')
                ui.space()
                controls = ui.row().classes('items-center no-wrap gap-2')
            body = ui.column().classes('sm-inside-body sm-tour w-full gap-3')

        def go(stop: tuple) -> None:
            state['at'] = stop
            draw()

        def draw() -> None:
            controls.clear()
            body.clear()
            record = self.current()
            other = self.run_named(state['b'])
            if other is None or other is record:
                other, state['b'] = None, None
            same = bool(record and other and same_results(record, other))
            if record:
                where = 'GPU' if 'CPU' not in record['result']['device'] else 'CPU'
                subtitle.set_text(f'Run {record["name"]} · {record["sample"]} · '
                                  f'{MODELS.get(record["weights"], "random weights")}'
                                  + (f' · in {record["env"]}' if record.get('env') else '')
                                  + f' · {record["result"]["ms"]} ms on the {where}'
                                  + (f' · the same results as Run {other["name"]}' if same else
                                     f' · compared with Run {other["name"]}' if other else ''))
            else:
                subtitle.set_text('Not run yet')
            if same:
                other = None  # nothing to point out, step by step
            with controls:
                self.sheet_progress = ui.label(self.progress).classes('sm-tertiary text-xs')
                names = {item['name']: f'vs. Run {item["name"]} · {item["sample"]}' for item in self.runs
                         if not record or item['name'] != record['name']}
                if names:
                    ui.select({'': 'Compare with…', **names}, value=state['b'] or '',
                              on_change=lambda e: (state.update(b=e.value or None), draw())) \
                        .props('dense outlined options-dense').classes('sm-pick')
                self.settings(trained_fit(self.page.board_data))
                ui.button('Run', icon='sym_r_play_arrow', on_click=lambda: again(None)) \
                    .props('unelevated rounded no-caps').classes('sm-run')
            board = self.page.board_data
            nodes, _, order = graph(board)
            stops = tour_stops(board, record)
            if state['at'] not in stops:
                node_id = state['at'][0] if state['at'][0] in nodes else (order[0] if order else None)
                state['at'] = (node_id, None)
            with body:
                if not order:
                    ui.label('Add blocks to the board first.').classes('sm-live-hint')
                    return
                node_id, sub = state['at']
                node = nodes[node_id]
                kind = node['data']['kind']
                here = self.run_for(node_id) or record  # a run of only some blocks: this one's latest run
                found = block_steps(node, here)
                block = here['result']['nodes'].get(node_id) if here else None
                repeats = len((block or {}).get('layers', []))
                layer = min(state['layer'].get(node_id, 0), max(repeats - 1, 0))
                self.tour_strip(order, nodes, node_id, go)
                with ui.element('div').classes('sm-tour-drawings w-full'):
                    self.drawing_model(order, nodes, node_id, go)
                    self.drawing_inside(node, block, found, layer, sub, go)
                    if kind in INSIDE_ATTENTION:
                        self.drawing_attention(node, block, found, layer, sub, go)
                    if kind in INSIDE_FFN:
                        self.drawing_ffn(node, block, found, sub, go)
                self.tour_detail(node, order, here, other, found, layer, repeats, sub, stops, state, go, again)

        async def again(node_id: str | None) -> None:
            before = self.current()
            record = await (self.run(part=node_id) if node_id else self.run())
            if record and before:
                state['b'] = before['name']  # what changed since the last run
            if not dialog.is_deleted:
                draw()

        draw()
        dialog.open()
        if run_now:
            await again(focus)
        await dialog
        self.sheet_progress = None

    # the drawings of Step by Step

    def tour_strip(self, order: list[str], nodes: dict, current: str, go) -> None:
        """The blocks in the order they run, numbered: tap one to go there. ✎ marks a block with your step notes."""
        with ui.row().classes('sm-tour-strip w-full no-wrap gap-1'):
            for n, node_id in enumerate(order):
                node = nodes[node_id]
                written = '### Step ' in self.block_notes(node)
                with ui.row().classes('sm-tour-pill no-wrap items-center gap-1'
                                      + (' sm-tour-on' if node_id == current else '')) \
                        .on('click', lambda node_id=node_id: go((node_id, None))):
                    ui.label(str(n + 1)).classes('sm-tour-num')
                    ui.label(node['data'].get('name') or layers.LAYERS[node['data']['kind']].caption) \
                        .classes('sm-tour-pill-name')
                    if written:
                        ui.icon('sym_r_edit_note').classes('sm-tour-noted').tooltip('You wrote notes on its steps')

    def drawing_model(self, order: list[str], nodes: dict, current: str, go) -> None:
        """A: the whole model, top to bottom, with its settings and the shape that comes out of each block."""
        status = self.page.status.get('nodes', {})
        with ui.column().classes('sm-tour-drawing gap-0'):
            ui.label('A · The whole model').classes('sm-tour-title')
            for n, node_id in enumerate(order):
                node = nodes[node_id]
                spec = layers.LAYERS.get(node['data']['kind'], layers.LAYERS['custom'])
                record = self.run_for(node_id)
                block = record['result']['nodes'].get(node_id) if record else None
                designed = status.get(node_id, {}).get('shape', '')
                with ui.row().classes('sm-tour-box w-full no-wrap items-center gap-2'
                                      + (' sm-tour-on' if node_id == current else '')
                                      + (' sm-tour-bad' if block and block.get('error') else '')) \
                        .on('click', lambda node_id=node_id: go((node_id, None))):
                    ui.label(str(n + 1)).classes('sm-tour-num')
                    with ui.column().classes('gap-0 min-w-0'):
                        ui.label(node['data'].get('name') or spec.caption).classes('sm-tour-name')
                        settings = ' · '.join(facts(node, designed))
                        if settings:
                            ui.label(settings).classes('sm-tour-facts')
                shape = shape_text(block.get('output')) if block and block.get('output') else designed
                if shape and shape != 'text' and n < len(order) - 1:
                    ui.label(f'↓ {shape}').classes('sm-tour-shape')

    def drawing_inside(self, node: dict, block: dict | None, found: list[dict], layer: int, sub: int | None,
                       go) -> None:
        """B: inside the block you are on: its steps (from its code), each with the shape it makes."""
        spec = layers.LAYERS.get(node['data']['kind'], layers.LAYERS['custom'])
        name = node['data'].get('name') or spec.caption
        code = block_source(node, block).split('\n')
        with ui.column().classes('sm-tour-drawing gap-0'):
            ui.label(f'B · Inside {name}').classes('sm-tour-title')
            ins = ' + '.join(shape_text(item) for item in (block or {}).get('inputs', []) if shape_text(item))
            if ins:
                ui.label(f'in {ins}').classes('sm-tour-shape')
            if not found:
                with ui.row().classes('sm-tour-box w-full no-wrap items-center gap-2'
                                      + (' sm-tour-on' if sub is None else '')) \
                        .on('click', lambda: go((node['id'], None))):
                    ui.label(spec.hint).classes('sm-tour-name')
            for n, step in enumerate(found):
                made = next((shape_text(value) for _, value in reversed(step_values(block, layer, step))
                             if value.get('shape')), '')
                title = step['title'] or code[step['lines'][0] - 1].split('#')[0].strip()
                with ui.row().classes('sm-tour-box w-full no-wrap items-center gap-2'
                                      + (' sm-tour-on' if n == sub else '')) \
                        .on('click', lambda n=n: go((node['id'], n))):
                    ui.label(str(step['number']) if step['number'] else '·').classes('sm-tour-num')
                    with ui.column().classes('gap-0 min-w-0'):
                        ui.label(title).classes('sm-tour-name')
                        if made:
                            ui.label(made).classes('sm-tour-facts sm-tour-mono')
            out = shape_text(block.get('output')) if block and block.get('output') else ''
            if out:
                ui.label(f'out {out}').classes('sm-tour-shape')

    @staticmethod
    def tour_op(label: str, node_id: str, step: int | None, sub: int | None, go, extra: str = ''):
        """One box of a drawing, going to the step inside the block it stands for."""
        box = ui.label(label).classes('sm-tour-op' + extra + (' sm-tour-on' if step is not None and step == sub else ''))
        if step is not None:
            box.classes('sm-tour-link').on('click', lambda: go((node_id, step)))
        return box

    def drawing_attention(self, node: dict, block: dict | None, found: list[dict], layer: int, sub: int | None,
                          go) -> None:
        """C: inside attention, head by head: Q K V → Q·Kᵀ ÷ √d → mask → softmax → × V, then the heads are joined
        and mixed by W_o. After a run, each head shows where its tokens really looked."""
        p, kind = params(node), node['data']['kind']
        heads = p['heads'] if isinstance(p.get('heads'), int) and p['heads'] > 0 else 1
        width = (block or {}).get('inputs', [{}])[0].get('shape', [None])[-1] if block and block.get('inputs') else \
            p.get('dim') if isinstance(p.get('dim'), int) else None
        size = width // heads if isinstance(width, int) else None
        causal = p.get('causal') == 'yes' or (p.get('causal') == 'auto' and 'text' in self.inputs())
        at = inside_steps(node, found, INSIDE_ATTENTION)
        looked = next((value for _, value in step_values(block, layer, found[at['softmax']])
                       if value.get('kind') == 'grid'), None) if 'softmax' in at else None
        pictures = head_pictures(looked)
        shown = min(heads, 4)
        with ui.column().classes('sm-tour-drawing gap-1'):
            ui.label(f'C · Inside attention · {heads} heads').classes('sm-tour-title')
            if size:
                ui.label(f'each head works on {size} of the {width} numbers').classes('sm-tour-shape')
            with ui.row().classes('sm-tour-heads no-wrap gap-2'):
                for head in range(shown):
                    with ui.column().classes('sm-tour-head gap-1'):
                        ui.label(f'Head {head + 1}').classes('sm-tour-head-name')
                        self.tour_op('Q  K  V', node['id'], at.get('qkv'), sub, go)
                        self.tour_op(f'Q·Kᵀ ÷ √{size or "d"}', node['id'], at.get('scores'), sub, go)
                        if causal:
                            self.tour_op('Mask', node['id'], at.get('scores'), sub, go, ' sm-tour-mask')
                        self.tour_op('Softmax', node['id'], at.get('softmax'), sub, go)
                        if head < len(pictures):
                            ui.html(f'<img class="sm-tour-att" src="{pictures[head]}" alt="" '
                                    f'title="Head {head + 1}: each row is a token, the blue where it looks">')
                        self.tour_op('× V', node['id'], at.get('concat'), sub, go)
                if heads > shown:
                    ui.label(f'+{heads - shown} more heads').classes('sm-tour-more')
            self.tour_op(f'Concat heads → {width}' if width else 'Concat heads', node['id'], at.get('concat'), sub,
                         go, ' sm-tour-wide')
            self.tour_op('Linear W_o' + (' + add back' if kind == 'transformer' else ''), node['id'], at.get('proj'),
                         sub, go, ' sm-tour-wide')

    def drawing_ffn(self, node: dict, block: dict | None, found: list[dict], sub: int | None, go) -> None:
        """D: inside the feed-forward: each token on its own, made wider, through GELU, and back."""
        p, kind = params(node), node['data']['kind']
        width = (block or {}).get('inputs', [{}])[0].get('shape', [None])[-1] if block and block.get('inputs') else \
            p.get('dim') if isinstance(p.get('dim'), int) else None
        hidden = p.get('hidden') if kind == 'ffn' else \
            width * p['mlp_ratio'] if isinstance(width, int) and isinstance(p.get('mlp_ratio'), (int, float)) else None
        hidden = int(hidden) if isinstance(hidden, (int, float)) else None
        at = inside_steps(node, found, INSIDE_FFN)
        with ui.column().classes('sm-tour-drawing gap-1'):
            ui.label('D · Inside feed-forward').classes('sm-tour-title')
            ui.label('each token on its own').classes('sm-tour-shape')
            if kind == 'transformer':
                self.tour_op('LayerNorm', node['id'], at.get('norm'), sub, go, ' sm-tour-wide')
            self.tour_op(f'Linear W_in  {width} → {hidden}' if width and hidden else 'Linear W_in (wider)',
                         node['id'], at.get('widen'), sub, go, ' sm-tour-wide')
            self.tour_op('GELU', node['id'], at.get('widen'), sub, go, ' sm-tour-wide')
            self.tour_op(f'Linear W_out  {hidden} → {width}' if width and hidden else 'Linear W_out (back)',
                         node['id'], at.get('narrow'), sub, go, ' sm-tour-wide')
            if kind == 'transformer':
                self.tour_op('+ add back (residual)', node['id'], at.get('narrow'), sub, go, ' sm-tour-wide')

    # the step you are on

    def block_notes(self, node: dict) -> str:
        child = self.page.child(node['data'].get('name') or layers.LAYERS[node['data']['kind']].caption)
        return storage.read_notes(child) if storage.exists(child) else ''

    def tour_detail(self, node: dict, order: list[str], record: dict | None, other: dict | None, found: list[dict],
                    layer: int, repeats: int, sub: int | None, stops: list, state: dict, go, again) -> None:
        node_id, kind = node['id'], node['data']['kind']
        spec = layers.LAYERS.get(kind, layers.LAYERS['custom'])
        name = node['data'].get('name') or spec.caption
        block = record['result']['nodes'].get(node_id) if record else None
        partner = other['result']['nodes'].get(node_id) if other else None
        step = found[sub] if sub is not None else None
        number = order.index(node_id) + 1
        position = stops.index((node_id, sub))

        def turn(change: int) -> None:
            state['layer'][node_id] = max(0, min(repeats - 1, layer + change))
            go((node_id, sub))

        with ui.column().classes('sm-tour-detail w-full gap-3'):
            with ui.row().classes('w-full items-center no-wrap gap-3'):
                with ui.element('div').classes(f'sm-chip-icon fl-c-{spec.color}'):
                    ui.icon(f'sym_r_{spec.icon}')
                with ui.column().classes('gap-0 min-w-0 grow'):
                    if step:
                        ui.label(f'{number}.{step["number"]} · {step["title"] or "this line"}') \
                            .classes('text-[17px] font-semibold')
                        ui.label(f'Inside {name}').classes('sm-tertiary text-xs')
                    else:
                        ui.label(f'{number} · {name}').classes('text-[17px] font-semibold')
                        ui.label(f'{spec.caption} · {spec.hint}').classes('sm-tertiary text-xs')
                if repeats > 1:
                    ui.button(icon='sym_r_chevron_left', on_click=lambda: turn(-1)).props('flat round dense') \
                        .set_enabled(layer > 0)
                    ui.label(f'Layer {layer + 1} of {repeats}').classes('text-sm font-medium whitespace-nowrap')
                    ui.button(icon='sym_r_chevron_right', on_click=lambda: turn(1)).props('flat round dense') \
                        .set_enabled(layer < repeats - 1)
                ui.button('Code', icon='sym_r_code',
                          on_click=lambda: self.open_inside(node_id, record and record['name'], other and other['name'])) \
                    .props('flat dense no-caps').classes('sm-tinted') \
                    .tooltip('Line by line, with the numbers after each line; edit it there')
                ui.button('Run', icon='sym_r_play_arrow', on_click=lambda: again(node_id)) \
                    .props('flat dense no-caps').classes('sm-tinted') \
                    .tooltip('Run this block (and what comes before it) and see what changed')
            holder = self.input_node('text')
            if step is None and (kind == 'image' or (holder and holder['id'] == node_id)):
                self.sample_editor(lambda: again(None), big=True)
                if record and record.get('checks'):
                    for check in record['checks']:
                        ui.label(check).classes('sm-gate ' + ('sm-gate-stop' if check.startswith('✋')
                                                              else 'sm-gate-warn'))
            if not block:
                ui.label('▶ Run to see what goes in, what happens inside and what comes out.') \
                    .classes('sm-tertiary text-sm')
            elif block.get('error'):
                where = f' (line {block["line"]})' if block.get('line') else ''
                ui.label(f'It stopped{where}: {block["error"]}').classes('sm-error-box')
                self.library_button(block['error'])
            elif step:
                lines = [re.sub(r'\s*<span class="c1">.*?</span>', '', line)
                         for line in code_lines(block_source(node, block))]
                ran = set(block['layers'][layer]) if block.get('layers') else set()
                self.step_row(step, block, partner, layer, lines, ran, other)
            else:
                with ui.row().classes('w-full items-start no-wrap gap-4'):
                    with ui.column().classes('sm-sbs-side gap-1'):
                        ui.label('In').classes('sm-sbs-key')
                        ui.html(''.join(view_html(item, 320, 120, rows=False, compact=True)
                                        for item in block['inputs']) or '<span class="sm-tertiary text-sm">the sample</span>')
                    ui.icon('sym_r_arrow_forward').classes('sm-sbs-arrow')
                    with ui.column().classes('sm-sbs-side gap-1'):
                        with ui.row().classes('items-center no-wrap gap-2'):
                            ui.label('Out').classes('sm-sbs-key')
                            if partner:
                                self.change_badge(change(partner.get('output'), block.get('output')), other['name'])
                        ui.html(view_html(block.get('output'), 320, 120, rows=False, compact=True))
                if block.get('grad') or any(block.get('weight_grads') or []):
                    self.backward_row(block, layer)
                if is_loss(node['data']) and record['result'].get('backward'):
                    ui.label('Backpropagation starts here: the loss is one number, and its gradient flows back through '
                             'every block (Backward, above the board). Grey chips with −100 have no right answer, '
                             'like image tokens: they are left out of the loss, so nothing is learned from them.') \
                        .classes('sm-live-hint')
            self.step_notes(node, step)
            with ui.row().classes('sm-tour-nav w-full items-center no-wrap'):
                ui.button('Back', icon='sym_r_arrow_back', on_click=lambda: go(stops[position - 1])) \
                    .props('flat rounded no-caps').set_enabled(position > 0)
                ui.space()
                ui.label(f'Step {position + 1} of {len(stops)}').classes('sm-tertiary text-sm')
                ui.space()
                ui.button('Next', on_click=lambda: go(stops[position + 1])) \
                    .props('unelevated rounded no-caps icon-right=sym_r_arrow_forward') \
                    .set_enabled(position < len(stops) - 1)

    def step_notes(self, node: dict, step: dict | None) -> None:
        """Your notes on the step you are on. They live in the block's notes: on a step inside it, under
        '### Step N · its title'; on the block itself, the notes above those."""
        name = node['data'].get('name') or layers.LAYERS[node['data']['kind']].caption
        child = self.page.child(name)
        heading = f'Step {step["number"]} · {step["title"]}'.rstrip(' ·') if step else None

        def read() -> str:
            text = self.block_notes(node)
            return notes.section(text, heading) if heading else notes.above_steps(text)[0]

        def save(value: str) -> None:
            text = self.block_notes(node)
            if heading:
                new = notes.with_section(text, heading, value)
            else:
                new = '\n\n'.join(part for part in (value.strip(), notes.above_steps(text)[1]) if part)
                new = new + '\n' if new else ''
            self.page.save_block_notes(child, name, new)

        notes_box(read, save, f'/files/{child}/', 'My notes on this step' if step else f'My notes on {name}',
                  'Write what you understood, or what is still unclear…')

    def step_row(self, step: dict, block: dict, partner: dict | None, layer: int, lines: list[str], ran: set,
                 other: dict | None) -> None:
        values = step_values(block, layer, step)
        gradients = dict(step_values(block, layer, step, 'grads'))
        before = dict(step_values(partner, layer, step)) if partner else {}
        skipped = bool(ran) and not any(line in ran for line in step['lines'])
        with ui.row().classes('sm-sbs-step w-full items-start no-wrap gap-4' + (' sm-sbs-skipped' if skipped else '')):
            with ui.column().classes('sm-sbs-left gap-1'):
                with ui.row().classes('items-center no-wrap gap-2'):
                    ui.label(str(step['number']) if step['number'] else '·').classes('sm-sbs-number')
                    ui.label(step['title'] or 'this line').classes('text-[14px] font-medium')
                    if skipped:
                        ui.label('not run this time').classes('sm-tag sm-tag-gray')
                code = ''.join(f'<div>{lines[line - 1] or " "}</div>' for line in step['lines'] if line <= len(lines))
                ui.html(f'<div class="sm-sbs-code codehilite">{code}</div>').classes('w-full')
            with ui.column().classes('sm-sbs-values gap-2'):
                sizes = [(name, value) for name, value in values if value.get('kind') == 'text']
                if sizes:
                    ui.label('  ·  '.join(f'{name} = {value["text"]}' for name, value in sizes)) \
                        .classes('sm-sbs-sizes')
                for name, value in [(name, value) for name, value in values if value.get('kind') != 'text'][:4]:
                    with ui.column().classes('gap-1'):
                        with ui.row().classes('items-center no-wrap gap-2'):
                            ui.label(name).classes('lb-name')
                            if partner:
                                self.change_badge(change(before.get(name), value), other['name'])
                        ui.html(view_html(value, 320, 110, rows=False, compact=True))
                        if name in gradients:
                            ui.label(f'∂loss/∂{name}').classes('lb-name sm-grad-name')
                            ui.html(view_html(gradients[name], 320, 90, rows=False, compact=True))

    @staticmethod
    def backward_row(block: dict, layer: int) -> None:
        """Backpropagation, for one block: the gradient of what came out, and how much each weight would change."""
        grads = block.get('weight_grads') or []
        weights = grads[min(layer, len(grads) - 1)] if grads else {}
        with ui.row().classes('sm-sbs-backward w-full items-start no-wrap gap-4'):
            with ui.column().classes('sm-sbs-side gap-1'):
                ui.label('Backward · ∂loss/∂out').classes('sm-sbs-key sm-sbs-key-grad')
                ui.label('How the loss changes when each number that came out changes a little').classes(
                    'sm-tertiary text-xs')
                ui.html(view_html(block.get('grad'), 320, 110, rows=False, compact=True))
            with ui.column().classes('sm-sbs-side gap-1'):
                ui.label('Its weights · gradient size').classes('sm-sbs-key sm-sbs-key-grad')
                if weights:
                    ui.label('How strongly training would change each one (the gradient’s size)').classes(
                        'sm-tertiary text-xs')
                    ui.html(weight_bars(weights)).classes('w-full')
                else:
                    ui.label('No weights: nothing here is learned').classes('sm-tertiary text-xs')

    @staticmethod
    def change_badge(amount: float | None, name: str) -> None:
        if amount is None:
            return
        if amount < 1e-6:
            ui.label(f'same as Run {name}').classes('sm-badge-same')
        else:
            ui.label(f'{amount * 100:.0f}% changed since Run {name}' if amount >= 0.005 else
                     f'a little changed since Run {name}').classes('sm-badge-changed')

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


# ----- a block's own page: the block itself, full size -----

def node_name(node: dict) -> str:
    return node['data'].get('name') or layers.LAYERS.get(node['data'].get('kind'), layers.LAYERS['custom']).caption


def block_of(path: str) -> str | None:
    """The block on the parent's board that opens this part (the part is named after it), or None."""
    import board as canvas
    parent = storage.parent_path(path)
    if not parent:
        return None
    slug = path.rsplit('/', 1)[1]
    return next((node['id'] for node in storage.read_board(parent).get('nodes', [])
                 if node.get('type') == 'layer' and storage.slugify(canvas.name_of(node)) == slug), None)


class _QuietBoard:
    """Stands in for the board on a page that doesn't show it."""
    is_deleted = False

    def run_method(self, *args, **kwargs) -> None:
        pass

    def set_status(self, *args) -> None:
        pass


class ParentBoard:
    """The board a block is on, for the block's own page: what LabPanel needs of a part's page to run that board
    (its runs are the same as there: A, B, C…), and to keep a changed sample or code in its board.json."""

    def __init__(self, path: str, node_id: str, redraw) -> None:
        import board as canvas
        self.canvas = canvas
        self.path = path
        self.board_data = canvas.clean_board(storage.read_board(path)) or {'nodes': [], 'edges': []}
        self.logic = canvas.logic(self.board_data)
        self.status = layers.check(self.board_data)
        self.selected = node_id  # after a run, the page redraws this block (inspect)
        self.board = _QuietBoard()
        self.redraw = redraw

    def node(self, node_id) -> dict | None:
        return self.canvas.find(self.board_data, node_id)

    def child(self, name: str) -> str:
        return self.canvas.child_path(self.path, name)

    def set_data(self, node_id: str, changes: dict) -> None:
        node = self.node(node_id)
        if node is None:
            return
        node['data'].update(changes)
        storage.write_board(self.path, self.board_data)
        self.logic = self.canvas.logic(self.board_data)
        self.status = layers.check(self.board_data)

    def inspect(self, _node_id) -> None:
        self.redraw()

    def files_changed(self) -> None:
        pass

    def ai_changed(self, *args) -> None:
        pass

    def save_block_notes(self, child: str, name: str, text: str) -> None:
        if text != (storage.read_notes(child) if storage.exists(child) else ''):
            storage.ensure_part(child, name)
            storage.write_notes(child, text)


class BlockPage:
    """Under a block's board, on its own page: two sections that open when tapped and close again (the board comes
    first). “Pass the sample through”: the sample, In → this layer → Out, and its gradients. “Its code, step by step”:
    the real value of each step; edit and run it. They run the board the block is on."""

    def __init__(self, parent_path: str, node_id: str) -> None:
        self.node_id = node_id
        self.state = {'layer': 0, 'editing': False, 'open': set()}
        self.box = ui.column().classes('sm-blockpage w-full gap-3')
        self.parent = ParentBoard(parent_path, node_id, self.draw)
        self.lab = LabPanel(self.parent, auto=False)
        self.draw()
        with self.lab.host:
            ui.timer(0.6, self.catch_up, once=True)

    async def catch_up(self) -> None:
        """Opening a block passes the sample through it, when its latest run had another sample (or there is none)."""
        if self.parent.node(self.node_id) is None or self.lab.running:
            return
        record = self.lab.run_for(self.node_id)
        if record is None or record['sample'] != self.lab.sample_name() or record['logic'] != self.parent.logic:
            await self.lab.run(quiet=True, part=self.node_id)

    def fold(self, key: str, icon: str, title: str, caption: str) -> ui.expansion:
        """A section that opens when tapped, and closes again; it stays as it was when the page redraws."""
        opened = self.state['open']
        return ui.expansion(title, icon=icon, caption=caption, value=key in opened,
                            on_value_change=lambda e: opened.add(key) if e.value else opened.discard(key)) \
            .classes('sm-fold w-full')

    def draw(self) -> None:
        if self.box.is_deleted:
            return
        self.box.clear()
        node = self.parent.node(self.node_id)
        if node is None:
            return
        lab, node_id, kind = self.lab, self.node_id, node['data']['kind']
        spec = layers.LAYERS.get(kind, layers.LAYERS['custom'])
        record = lab.run_for(node_id)
        block = record['result']['nodes'].get(node_id) if record else None
        repeats = len((block or {}).get('layers', []))
        layer = min(self.state['layer'], max(repeats - 1, 0))
        out = shape_text((block or {}).get('output'))
        summary = (f'Run {record["name"]} · {record["sample"]}' + (f' → {out}' if out else '')) if block else \
            'Not run yet: open to pass the sample through'
        with self.box:
            with self.fold('run', 'sym_r_play_circle', 'Pass the sample through this layer', summary):
                with ui.row().classes('w-full items-center no-wrap gap-2'):
                    found = facts(node, self.parent.status.get('nodes', {}).get(node_id, {}).get('shape', ''))
                    with ui.row().classes('grow gap-1'):
                        for fact in found:
                            ui.label(fact).classes('sm-blockpage-fact')
                    lab.run_button = ui.button('Pass Through', icon='sym_r_play_arrow',
                                               on_click=lambda: lab.run(part=node_id)) \
                        .props('unelevated rounded no-caps' + (' loading' if lab.running else '')).classes('sm-run') \
                        .tooltip('Pass the sample through this layer (and the layers before it)')
                    ui.button('Step by Step', icon='sym_r_format_list_numbered',
                              on_click=lambda: lab.open_steps(node_id)).props('flat no-caps').classes('sm-tinted')
                if lab.inputs() & {'text', 'image'}:
                    lab.sample_editor(lambda: lab.run(part=node_id), big=True)
                if block:
                    self.flow(node, spec, record, block, layer)
                else:
                    ui.label('▶ Pass Through shows what reaches this layer and what it gives.') \
                        .classes('sm-tertiary text-sm')
            source = block_source(node, block)
            count = len(steps(source))
            with self.fold('code', 'sym_r_code', 'Its code, step by step',
                           f'{count} step{"s" if count != 1 else ""} · the value after each one · edit and run it'):
                self.inside(node, block, layer, repeats)

    def flow(self, node: dict, spec, record: dict, block: dict, layer: int) -> None:
        """The sample's way through this layer: In → the layer → Out (and backward, the gradients)."""
        lab, node_id = self.lab, self.node_id
        if record is not lab.current():
            ui.label(f'Run {record["name"]}: the latest run of this block (Run {lab.current()["name"]} ran only '
                     'selected blocks)').classes('sm-tertiary text-xs')
        if block.get('error'):
            where = f' (line {block["line"]})' if block.get('line') else ''
            ui.label(f'It stopped{where}: {block["error"]}').classes('sm-error-box')
            lab.library_button(block['error'])
        sources = [self.parent.node(source) for source, target in graph(self.parent.board_data)[1] if target == node_id]
        with ui.row().classes('w-full items-stretch no-wrap gap-3'):
            with ui.column().classes('sm-blockpage-flow gap-1'):
                came = ', '.join(node_name(item) for item in sources if item)
                ui.label('In · what reaches this layer' + (f' (from {came})' if came else '')).classes('sm-sbs-key')
                ui.html(''.join(view_html(item, 420, 120, rows=False, compact=True) for item in block['inputs'])
                        or '<span class="sm-tertiary text-sm">the sample itself</span>')
            ui.icon('sym_r_arrow_forward').classes('sm-sbs-arrow self-center')
            with ui.column().classes(f'sm-blockpage-layer fl-c-{spec.color} items-center justify-center gap-1'):
                ui.icon(f'sym_r_{spec.icon}').classes('sm-blockpage-layer-icon')
                ui.label(node_name(node)).classes('text-[15px] font-semibold text-center')
                ui.label(f'{block["ms"]} ms' if block.get('ms') else spec.caption).classes('sm-tertiary text-xs')
            ui.icon('sym_r_arrow_forward').classes('sm-sbs-arrow self-center')
            with ui.column().classes('sm-blockpage-flow gap-1'):
                ui.label('Out · what this layer gives').classes('sm-sbs-key')
                ui.html(view_html(block.get('output'), 420, 120, rows=False, compact=True))
        if block.get('grad') or any(block.get('weight_grads') or []):
            lab.backward_row(block, layer)

    def inside(self, node: dict, block: dict | None, layer: int, repeats: int) -> None:
        kind = node['data']['kind']
        with ui.row().classes('w-full items-center no-wrap gap-2'):
            if node['data'].get('code'):
                ui.label('Your own code').classes('sm-tag')
            ui.space()
            if repeats > 1:
                ui.button(icon='sym_r_chevron_left', on_click=lambda: self.turn(-1)).props('flat round dense') \
                    .set_enabled(layer > 0)
                ui.label(f'Layer {layer + 1} of {repeats}').classes('text-sm font-medium whitespace-nowrap')
                ui.button(icon='sym_r_chevron_right', on_click=lambda: self.turn(1)).props('flat round dense') \
                    .set_enabled(layer < repeats - 1)
            if not self.state['editing']:
                ui.button('Edit Code', icon='sym_r_edit', on_click=lambda: self.edit(True)) \
                    .props('flat no-caps').classes('sm-tinted')
                ui.button('Full Code', icon='sym_r_open_in_full', on_click=lambda: self.lab.open_inside(self.node_id)) \
                    .props('flat no-caps').classes('sm-tinted') \
                    .tooltip('Full size, line by line, and two runs side by side')
        if self.state['editing']:
            editor = ui.codemirror(node['data'].get('code') or default_code(kind), language='Python') \
                .classes('sm-code-editor w-full')
            with ui.row().classes('items-center gap-2'):
                ui.button('Run My Code', icon='sym_r_play_arrow', on_click=lambda: self.save(editor.value)) \
                    .props('unelevated rounded no-caps')
                ui.button('Back to the Original', on_click=lambda: self.save('')).props('flat no-caps')
                ui.button('Cancel', on_click=lambda: self.edit(False)).props('flat no-caps')
            ui.label('Your code is kept with this block on the board. p: its settings · w: its weights · sample: the '
                     'sample; torch, F, math and np too. Comments like “# 1. what it does” make the steps.') \
                .classes('sm-tertiary text-xs')
            return
        source = block_source(node, block)
        lines = [re.sub(r'\s*<span class="c1">.*?</span>', '', line) for line in code_lines(source)]
        ran = set(block['layers'][layer]) if block and block.get('layers') else set()
        for step in steps(source):
            self.lab.step_row(step, block or {}, None, layer, lines, ran, None)

    def turn(self, change: int) -> None:
        self.state['layer'] = max(0, self.state['layer'] + change)
        self.draw()

    def edit(self, on: bool) -> None:
        self.state['editing'] = on
        self.state['open'].add('code')
        self.draw()

    async def save(self, code: str) -> None:
        kind = self.parent.node(self.node_id)['data']['kind']
        code = '' if code.strip() == default_code(kind).strip() else code
        trust([code])  # written here: this computer's own
        self.parent.set_data(self.node_id, {'code': code})
        self.state['editing'] = False
        self.draw()
        await self.lab.run(part=self.node_id)


def _letters(n: int) -> str:
    """0 → A, 25 → Z, 26 → AA"""
    name = ''
    n += 1
    while n:
        n, rest = divmod(n - 1, 26)
        name = chr(65 + rest) + name
    return name
