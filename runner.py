"""The run worker: runs a board's blocks on a real sample with PyTorch, in its own process (lab.py starts it).

Each block's code (block_code.py, or the code you changed) runs once per block, in the board's order, on the GPU if
there is one. While it runs, the value after every line is noted, as a small picture's worth of numbers (a "view").
Weights are trained ones (GPT-2, ViT-Base) when the board matches that model, else small random ones that stay the
same from run to run, so two runs can be compared.
"""
import ast
import hashlib
import inspect
import itertools
import json
import math
import os
import sys
import time
import traceback
from multiprocessing.connection import Client
from pathlib import Path

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')  # on a Mac: what the Apple GPU can't do runs on the CPU
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import block_code

MAX_ROWS, MAX_COLS, MAX_SLICES = 64, 96, 12  # how much of a big tensor a view keeps
GPT2 = 'openai-community/gpt2'
VIT = 'google/vit-base-patch16-224'
# The exact versions of the trained weights: a change on Hugging Face can't swap what runs here
REVISIONS = {GPT2: '607a30d783dfa663caf39e06633721c8d4cfcd7e', VIT: '3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3'}
LOSSES = {'cross_entropy', 'detection_loss'}  # with one of these on the board, the run goes backward too


def is_loss(node: dict) -> bool:
    """A loss block: a loss kind, or any block named “… loss” (like your own, written in a Custom layer)."""
    return node['kind'] in LOSSES or 'loss' in str(node.get('name', '')).lower()

def _device() -> str:
    """Where blocks run: an NVIDIA GPU (CUDA), a Mac's GPU (MPS), or the CPU. STUDYMAP_DEVICE can choose."""
    wanted = os.environ.get('STUDYMAP_DEVICE', '').lower()
    if wanted in {'cpu', 'cuda', 'mps'}:
        return wanted
    if torch.cuda.is_available():
        return 'cuda'
    mps = getattr(torch.backends, 'mps', None)
    if mps is not None and mps.is_available():
        try:  # it is there, but does it work here?
            x = torch.randn(4, 8, device='mps')
            (x @ x.T).softmax(-1).sum().item()
            return 'mps'
        except Exception:
            pass
    return 'cpu'


DEVICE = _device()
DEVICE_NAME = (torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'Apple GPU (MPS)' if DEVICE == 'mps'
               else 'CPU')
torch.set_default_device(DEVICE)

_cache: dict = {}  # loaded models, the tokenizer, and random weights (the same every run)


# ---------- the sample ----------

class Tokenizer:
    """GPT-2's tokenizer: text → token ids, and back."""

    def __init__(self) -> None:
        from tokenizers import Tokenizer as Fast
        self.fast = Fast.from_pretrained(GPT2)
        self.size = self.fast.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self.fast.encode(text).ids

    def piece(self, token_id: int) -> str:
        return self.fast.decode([int(token_id)])


class Sample:
    """What a run starts from, given to block code as `sample`."""

    def __init__(self, text: str | None, image: Image.Image | None, tokenizer: Tokenizer | None) -> None:
        self.text, self.image, self.tokenizer = text, image, tokenizer
        self.is_text = text is not None
        self.ids = None  # the token ids, once the tokens block ran
        self.pieces: list[str] | None = None  # the same, as text: one label per row of a view
        self.labels: list[str] | None = None  # class names, for a trained classifier
        self.kind = ''  # the kind of block running now
        self.backward = False  # whether this run goes backward too (the board has a loss)
        self.watched: list[tuple[dict, str, torch.Tensor]] = []  # values whose gradient to show: (line, name, value)
        self.weights_of: dict = {}  # each block's weights, for their gradients


def tokenizer() -> Tokenizer:
    if 'tokenizer' not in _cache:
        _cache['tokenizer'] = Tokenizer()
    return _cache['tokenizer']


# ---------- views: what a value looks like, small enough to send ----------

def _stats(t: torch.Tensor) -> dict:
    finite = t[torch.isfinite(t)] if t.is_floating_point() else t.float()
    if finite.numel() == 0:
        return {}
    finite = finite.float()
    return {'min': finite.min().item(), 'max': finite.max().item(), 'mean': finite.mean().item(),
            'std': finite.std().item() if finite.numel() > 1 else 0.0}


def _numbers(t: torch.Tensor) -> str:
    """Small tensors are shown as their numbers."""
    if t.numel() > 24:
        return ''
    values = t.detach().float().cpu().numpy() if t.is_floating_point() else t.detach().cpu().numpy()
    return np.array2string(values, precision=3, suppress_small=True, separator=' ', max_line_width=60)


def view(value, ctx: Sample, name: str = '') -> dict:
    """A value, as the app shows it: its shape and a picture's worth of numbers."""
    if isinstance(value, torch.Tensor):
        return _tensor_view(value.detach(), ctx)
    if isinstance(value, Image.Image):
        picture = value.convert('RGB')
        picture.thumbnail((224, 224))
        return {'kind': 'image', 'shape': [value.height, value.width], 'data': np.asarray(picture),
                'text': f'a {value.width}×{value.height} picture'}
    if isinstance(value, (bool, int, float)):
        return {'kind': 'text', 'text': f'{value:.4g}' if isinstance(value, float) else str(value)}
    if isinstance(value, list) and value and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        return _tensor_view(torch.tensor(value), ctx)  # like the token ids, before they become a tensor
    if isinstance(value, (tuple, list, torch.Size)) and len(value) <= 12 and all(isinstance(v, (int, float)) for v in value):
        return {'kind': 'text', 'text': str(tuple(value))}
    if isinstance(value, str):
        return {'kind': 'text', 'text': repr(value[:200])}
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):  # like the pieces of text
        shown = repr(list(value[:24]))
        return {'kind': 'text', 'text': shown if len(value) <= 24 else shown[:-1] + f', … {len(value)} in all]'}
    if value is None:
        return {'kind': 'text', 'text': 'None'}
    return {'kind': 'text', 'text': type(value).__name__}


def _label_space(size: int, ctx: Sample) -> list[str] | None:
    """Names for the last dimension: words of the vocabulary, or class names."""
    if ctx.tokenizer is not None and size == ctx.tokenizer.size:
        return ['vocab']
    if ctx.labels and size == len(ctx.labels):
        return ctx.labels
    return None


def _label(space: list[str], index: int, ctx: Sample) -> str:
    return ctx.tokenizer.piece(index) if space == ['vocab'] else space[index]


def _are_tokens(ids: list[int], ctx: Sample) -> bool:
    """Token ids: made by the tokens block, or a piece of them (like the next words, in the loss)."""
    if ctx.tokenizer is None or not ids or not all(0 <= i < ctx.tokenizer.size for i in ids):
        return False
    if ctx.kind == 'tokens':
        return True
    known = ctx.ids.reshape(-1).tolist() if ctx.ids is not None else []
    return any(known[n:n + len(ids)] == ids for n in range(len(known) - len(ids) + 1))


def _tensor_view(t: torch.Tensor, ctx: Sample) -> dict:
    shape = list(t.shape)
    base = {'shape': shape, 'dtype': str(t.dtype).replace('torch.', '')}
    if t.dim() == 0:
        return {**base, 'kind': 'text', 'text': f'{t.item():.4g}' if t.is_floating_point() else str(t.item())}
    if t.dtype == torch.bool:
        t = t.float()
    stats = _stats(t)
    while t.dim() > 1 and t.shape[0] == 1:  # a batch of one: show the one
        t = t[0]
    note = []
    while t.dim() > 3:
        note.append(f'the 1st of {t.shape[0]}')
        t = t[0]
    if not t.is_floating_point():  # token ids
        ids = t.reshape(-1)[:MAX_COLS].tolist()
        if t.dim() == 1 and _are_tokens(ids, ctx):
            return {**base, 'kind': 'tokens', 'ids': ids, 'pieces': [ctx.tokenizer.piece(i) for i in ids],
                    'stats': stats}
        if t.dim() == 1 and -100 in ids and _are_tokens([i for i in ids if i != -100], ctx):  # labels: -100 = none
            return {**base, 'kind': 'tokens', 'ids': ids, 'stats': stats,
                    'pieces': [ctx.tokenizer.piece(i) if i != -100 else '' for i in ids]}
        numbers = _numbers(t)  # whole numbers stay whole: [0 1 2], not [0. 1. 2.]
        t = t.float()
    else:
        numbers = None
    space = _label_space(t.shape[-1], ctx)
    if space and t.dim() <= 2:
        rows = t if t.dim() == 2 else t[None]
        probabilities = bool(rows.min() >= 0) and torch.allclose(rows.sum(-1), torch.ones(len(rows)), atol=1e-3)
        top = []
        for row in rows[-8:]:  # the last positions: what comes next
            values, indices = row.float().topk(5)
            top.append([[_label(space, i, ctx), v] for i, v in zip(indices.tolist(), values.tolist())])
        return {**base, 'kind': 'top', 'top': top, 'probabilities': probabilities, 'stats': stats,
                'text': f'the 5 highest of {t.shape[-1]:,}'}
    numbers = _numbers(t) if numbers is None else numbers
    if t.dim() == 3 and t.shape[0] in (1, 3) and min(t.shape[1:]) >= 8:  # a picture
        picture = t.float()
        picture = (picture - picture.min()) / (picture.max() - picture.min() + 1e-8)
        if picture.shape[1] > 224:
            picture = F.interpolate(picture[None], size=(224, round(224 * picture.shape[2] / picture.shape[1])),
                                    mode='area')[0]
        data = (picture.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        return {**base, 'kind': 'image', 'data': data[..., 0] if data.shape[2] == 1 else data, 'stats': stats,
                'note': ', '.join(note)}
    if t.dim() == 3:  # slices side by side: heads, or channels
        count = t.shape[0]
        data = t[:MAX_SLICES, :MAX_ROWS, :MAX_COLS].float().cpu().numpy()
        if count > MAX_SLICES:
            note.append(f'the first {MAX_SLICES} of {count}')
        if t.shape[1] > MAX_ROWS or t.shape[2] > MAX_COLS:
            note.append(f'each: the first {min(t.shape[1], MAX_ROWS)}×{min(t.shape[2], MAX_COLS)}')
        return {**base, 'kind': 'grid', 'data': data, 'stats': stats, 'note': ', '.join(note), 'numbers': numbers}
    if t.dim() == 2:
        data = t[:MAX_ROWS, :MAX_COLS].float().cpu().numpy()
        if t.shape[0] > MAX_ROWS:
            note.append(f'the first {MAX_ROWS} of {t.shape[0]} rows')
        if t.shape[1] > MAX_COLS:
            note.append(f'the first {MAX_COLS} of {t.shape[1]} numbers in each row')
        rows = ctx.pieces if ctx.pieces and len(ctx.pieces) == t.shape[0] else None
        return {**base, 'kind': 'heat', 'data': data, 'rows': rows, 'stats': stats, 'note': ', '.join(note),
                'numbers': numbers}
    data = t[:MAX_COLS].float().cpu().numpy()
    if t.shape[0] > MAX_COLS:
        note.append(f'the first {MAX_COLS} of {t.shape[0]}')
    return {**base, 'kind': 'bars', 'data': data, 'stats': stats, 'note': ', '.join(note), 'numbers': numbers}


# ---------- running a block's code, line by line ----------

def _names(target) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [name for item in target.elts for name in _names(item)]
    if isinstance(target, (ast.Subscript, ast.Attribute)):
        return _names(target.value)  # pe[:, 0::2] = … changes pe
    if isinstance(target, ast.Starred):
        return _names(target.value)
    return []


def assigned(function: ast.FunctionDef) -> dict[int, list[str]]:
    """For each line: the names it sets (whose values are shown after it)."""
    found: dict[int, list[str]] = {}
    for node in ast.walk(function):
        targets = node.targets if isinstance(node, ast.Assign) else \
            [node.target] if isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For)) else []
        for target in targets:
            for name in _names(target):
                if name not in found.setdefault(node.lineno, []):
                    found[node.lineno].append(name)
    return found


def load(source: str, filename: str):
    """The block's function, compiled from its code."""
    tree = ast.parse(source)
    function = next((node for node in tree.body if isinstance(node, ast.FunctionDef)), None)
    if function is None:
        raise ValueError('The code needs a function: def name(x): …')
    namespace = {'torch': torch, 'F': F, 'math': math, 'np': np, 'itertools': itertools}
    # running a block's code is what this worker is for (it runs in its own process, on this computer)
    exec(compile(tree, filename, 'exec'), namespace)  # nosec B102
    return namespace[function.name], assigned(function)


def traced(function, wanted: dict[int, list[str]], args: list, kwargs: dict, ctx: Sample) -> tuple[object, dict]:
    """Call the block's function; note the values each line set. Returns (result, {line: {'values', 'count'}})."""
    code = function.__code__
    lines: dict[int, dict] = {}
    current = [None]

    def note(frame, line: int) -> None:
        record = lines.setdefault(line, {'values': {}, 'count': 0, 'tensors': {}})
        record['count'] += 1
        for name in wanted.get(line, []):
            if name in frame.f_locals:
                value = frame.f_locals[name]
                record['values'][name] = view(value, ctx, name)
                if ctx.backward and isinstance(value, torch.Tensor) and value.requires_grad:
                    value.retain_grad()  # its gradient shows next to it, after the run went backward
                    record['tensors'][name] = value

    def local(frame, event, arg):
        if event == 'line':
            if current[0] is not None:
                note(frame, current[0])
            current[0] = frame.f_lineno
        elif event == 'return':
            if current[0] is not None:
                note(frame, current[0])
            current[0] = None
        return local

    sys.settrace(lambda frame, event, arg: local if frame.f_code is code else None)
    try:
        result = function(*args, **kwargs)
    finally:
        sys.settrace(None)
    found = {line: {'values': list(record['values'].items()), 'count': record['count']}
             for line, record in lines.items()}
    for line, record in lines.items():
        ctx.watched += [(found[line], name, value) for name, value in record['tensors'].items()]
    return result, found


def error_line(error: BaseException, filename: str) -> int | None:
    found = [frame.lineno for frame in traceback.extract_tb(error.__traceback__) if frame.filename == filename]
    return found[-1] if found else None


# ---------- weights ----------

def _seed(node_id: str, kind: str) -> torch.Generator:
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(int(hashlib.md5(f'{node_id}:{kind}'.encode(), usedforsecurity=False).hexdigest()[:8], 16))
    return generator


def _whole(value, fallback: int) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else fallback


def random_weights(node_id: str, kind: str, p: dict, ins: list) -> dict | list | None:
    """Small random weights, made the same way every time for this block (so runs can be compared)."""
    g = _seed(node_id, kind)
    x = ins[0] if ins and isinstance(ins[0], torch.Tensor) else None
    last = x.shape[-1] if x is not None and x.dim() else 1

    def randn(*shape, std=0.02):
        return torch.randn(*shape, generator=g) * std

    def zeros(*shape):
        return torch.zeros(*shape)

    if kind == 'embedding':
        return {'table': randn(_whole(p.get('vocab'), 50257), _whole(p.get('dim'), 768))}
    if kind == 'patch_embed':
        channels, s, dim = x.shape[1], _whole(p.get('patch'), 16), _whole(p.get('dim'), 768)
        return {'W': randn(dim, channels, s, s, std=1 / math.sqrt(channels * s * s)), 'b': zeros(dim)}
    if kind == 'cls_token':
        return {'cls': randn(1, 1, last)}
    if kind == 'det_tokens':
        return {'queries': randn(1, _whole(p.get('count'), 3), last, std=1.0)}
    if kind == 'positional':
        return {'table': randn(max(1024, x.shape[1]), last)}
    if kind in {'mha', 'transformer'}:
        d = last
        hidden = d * _whole(p.get('mlp_ratio'), 4)

        def layer():
            return {'ln1_g': torch.ones(d), 'ln1_b': zeros(d), 'qkv': randn(d, 3 * d), 'qkv_b': zeros(3 * d),
                    'proj': randn(d, d), 'proj_b': zeros(d), 'ln2_g': torch.ones(d), 'ln2_b': zeros(d),
                    'fc': randn(d, hidden), 'fc_b': zeros(hidden), 'out': randn(hidden, d), 'out_b': zeros(d)}
        return [layer() for _ in range(max(1, _whole(p.get('repeat'), 1)))] if kind == 'transformer' else layer()
    if kind == 'linear':
        out = _whole(p.get('out_features'), 768)
        return {'W': randn(last, out, std=1 / math.sqrt(last)), 'b': zeros(out)}
    if kind == 'ffn':
        hidden = _whole(p.get('hidden'), 4 * last)
        return {'W1': randn(last, hidden, std=1 / math.sqrt(last)), 'b1': zeros(hidden),
                'W2': randn(hidden, last, std=1 / math.sqrt(hidden)), 'b2': zeros(last)}
    if kind == 'layernorm':
        return {'g': torch.ones(last), 'b': zeros(last)}
    if kind == 'batchnorm':
        channels = x.shape[1]
        return {'g': torch.ones(1, channels, 1, 1), 'b': zeros(1, channels, 1, 1)}
    if kind == 'conv2d':
        channels, out, k = x.shape[1], _whole(p.get('out_channels'), 64), _whole(p.get('kernel'), 3)
        return {'W': randn(out, channels, k, k, std=math.sqrt(2 / (channels * k * k))), 'b': zeros(out)}
    if kind == 'lm_head':
        return {'W': randn(last, _whole(p.get('vocab'), 50257))}
    if kind == 'classifier':
        classes = _whole(p.get('classes'), 1000)
        return {'W': randn(last, classes, std=1 / math.sqrt(last)), 'b': zeros(classes)}
    return None


def _download(repo: str, name: str, progress) -> Path | None:
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(repo, name, revision=REVISIONS[repo], local_files_only=True))
    except Exception:  # not downloaded yet
        progress(f'Downloading {repo.split("/")[-1]} ({name}), only the first time…')
        try:
            return Path(hf_hub_download(repo, name, revision=REVISIONS[repo]))
        except Exception as error:
            if 'Entry' in type(error).__name__ or '404' in str(error):
                return None
            raise


def trained(model: str, progress) -> dict:
    """The trained model's weights, on the GPU, loaded once."""
    if model in _cache:
        return _cache[model]
    repo = GPT2 if model == 'gpt2' else VIT
    weights = _download(repo, 'model.safetensors', progress)
    progress('Loading the trained weights…')
    if weights is not None:
        from safetensors.torch import load_file
        state = load_file(str(weights), device=DEVICE)
    else:  # an older format
        state = torch.load(_download(repo, 'pytorch_model.bin', progress), map_location=DEVICE, weights_only=True)
    state = {key.removeprefix('transformer.'): value.float() for key, value in state.items()}
    labels = None
    if model == 'vit':
        id2label = json.loads(_download(repo, 'config.json', progress).read_text(encoding='utf-8'))['id2label']
        labels = [id2label[str(n)].split(',')[0] for n in range(len(id2label))]
    _cache[model] = {'state': state, 'labels': labels}
    return _cache[model]


def _gpt2_layer(s: dict, n: int) -> dict:
    h = f'h.{n}.'
    return {'ln1_g': s[h + 'ln_1.weight'], 'ln1_b': s[h + 'ln_1.bias'],
            'qkv': s[h + 'attn.c_attn.weight'], 'qkv_b': s[h + 'attn.c_attn.bias'],
            'proj': s[h + 'attn.c_proj.weight'], 'proj_b': s[h + 'attn.c_proj.bias'],
            'ln2_g': s[h + 'ln_2.weight'], 'ln2_b': s[h + 'ln_2.bias'],
            'fc': s[h + 'mlp.c_fc.weight'], 'fc_b': s[h + 'mlp.c_fc.bias'],
            'out': s[h + 'mlp.c_proj.weight'], 'out_b': s[h + 'mlp.c_proj.bias']}


def _vit_layer(s: dict, n: int) -> dict:
    h = f'vit.encoder.layer.{n}.'
    a = h + 'attention.attention.'
    return {'ln1_g': s[h + 'layernorm_before.weight'], 'ln1_b': s[h + 'layernorm_before.bias'],
            'qkv': torch.cat([s[a + 'query.weight'], s[a + 'key.weight'], s[a + 'value.weight']]).T.contiguous(),
            'qkv_b': torch.cat([s[a + 'query.bias'], s[a + 'key.bias'], s[a + 'value.bias']]),
            'proj': s[h + 'attention.output.dense.weight'].T.contiguous(), 'proj_b': s[h + 'attention.output.dense.bias'],
            'ln2_g': s[h + 'layernorm_after.weight'], 'ln2_b': s[h + 'layernorm_after.bias'],
            'fc': s[h + 'intermediate.dense.weight'].T.contiguous(), 'fc_b': s[h + 'intermediate.dense.bias'],
            'out': s[h + 'output.dense.weight'].T.contiguous(), 'out_b': s[h + 'output.dense.bias']}


def trained_weights(model: str, order: list[dict], progress) -> tuple[dict, list[str] | None]:
    """Which blocks get the trained model's weights: {node id: weights}. Blocks not in the model keep random ones."""
    loaded = trained(model, progress)
    s = loaded['state']
    found: dict = {}
    taken: set[str] = set()  # kinds that appear once in the model: the first such block gets them
    for node in order:
        kind, p = node['kind'], node['params']
        once = kind in {'embedding', 'patch_embed', 'cls_token', 'positional', 'transformer', 'lm_head', 'classifier'}
        if once and kind in taken:
            continue
        if kind == 'layernorm' and ('transformer' not in taken or 'layernorm' in taken):
            continue  # only the norm after the last Transformer block is in the model
        if model == 'gpt2':
            if kind == 'embedding':
                found[node['id']] = {'table': s['wte.weight']}
            elif kind == 'positional':
                found[node['id']] = {'table': s['wpe.weight']}
            elif kind == 'transformer':
                found[node['id']] = [_gpt2_layer(s, n) for n in range(min(12, _whole(p.get('repeat'), 12)))]
            elif kind == 'layernorm':
                found[node['id']] = {'g': s['ln_f.weight'], 'b': s['ln_f.bias']}
            elif kind == 'lm_head':
                found[node['id']] = {'W': s['wte.weight'].T}  # GPT-2 reuses the embedding table
        else:
            prefix = 'vit.embeddings.'
            if kind == 'patch_embed':
                found[node['id']] = {'W': s[prefix + 'patch_embeddings.projection.weight'],
                                     'b': s[prefix + 'patch_embeddings.projection.bias']}
            elif kind == 'cls_token':
                found[node['id']] = {'cls': s[prefix + 'cls_token']}
            elif kind == 'positional':
                found[node['id']] = {'table': s[prefix + 'position_embeddings'][0]}
            elif kind == 'transformer':
                found[node['id']] = [_vit_layer(s, n) for n in range(min(12, _whole(p.get('repeat'), 12)))]
            elif kind == 'layernorm':
                found[node['id']] = {'g': s['vit.layernorm.weight'], 'b': s['vit.layernorm.bias']}
            elif kind == 'classifier':
                found[node['id']] = {'W': s['classifier.weight'].T, 'b': s['classifier.bias']}
        if node['id'] in found:
            taken.add(kind)
    return found, loaded['labels']


# ---------- running a board ----------

def _order(nodes: dict, incoming: dict) -> list[str]:
    waiting = {node_id: set(incoming[node_id]) for node_id in nodes}
    order, ready = [], [node_id for node_id in nodes if not waiting[node_id]]
    while ready:
        node_id = ready.pop(0)
        order.append(node_id)
        for other in nodes:
            if node_id in waiting[other]:
                waiting[other].discard(node_id)
                if not waiting[other] and other not in order and other not in ready:
                    ready.append(other)
    return order


def _sizes(text) -> list[int]:
    sizes = [size.strip() for size in str(text).strip().strip('()[]').split(',') if size.strip()]
    return [int(size) if size.isdigit() else 1 if size == 'B' else 8 for size in sizes]


def _summary(order: list[str], outputs: dict, ctx: Sample) -> dict | None:
    """What the model predicts: the next word, or what the picture shows."""
    for node_id in reversed(order):
        out = outputs.get(node_id)
        if not isinstance(out, torch.Tensor) or not out.is_floating_point() or out.dim() < 2:
            continue
        space = _label_space(out.shape[-1], ctx)
        if not space:
            continue
        scores = out.reshape(-1, out.shape[-1])[-1].float()
        if not (scores.min() >= 0 and abs(scores.sum().item() - 1) < 1e-3):
            scores = scores.softmax(-1)
        values, indices = scores.topk(5)
        after = ctx.tokenizer.piece(ctx.ids[0, -1].item()) if space == ['vocab'] and ctx.ids is not None else None
        return {'kind': 'next' if space == ['vocab'] else 'class', 'after': after,
                'top': [[_label(space, i, ctx), v] for i, v in zip(indices.tolist(), values.tolist())]}
    return None


def run(job: dict, progress) -> dict:
    """Run every block of the board, in order, on the sample."""
    started = time.perf_counter()
    torch.manual_seed(0)
    nodes = {node['id']: node for node in job['nodes']}
    incoming = {node_id: [] for node_id in nodes}
    for source, target in job['edges']:
        if source in nodes and target in nodes:
            incoming[target].append(source)
    order = _order(nodes, incoming)
    sample = job['sample']
    picture = Image.open(sample['image']) if sample.get('image') else None
    text = sample.get('text') if any(node['kind'] in {'tokens', 'text'} for node in nodes.values()) else None
    ctx = Sample(text, picture, tokenizer() if text is not None or job['weights'] == 'gpt2' else None)
    ctx.backward = any(is_loss(node) for node in nodes.values())
    weights, labels = {}, None
    if job['weights'] in {'gpt2', 'vit'}:
        weights, labels = trained_weights(job['weights'], [nodes[node_id] for node_id in order], progress)
        ctx.labels = labels
    progress('Running…')
    outputs, results = {}, {}
    used = set()
    with torch.set_grad_enabled(ctx.backward):  # going backward needs what forward did; else, keep nothing
        for node_id in order:
            ctx.kind = nodes[node_id]['kind']
            results[node_id] = run_block(nodes[node_id], [outputs.get(s) for s in incoming[node_id]],
                                         incoming[node_id], outputs, weights, used, ctx, job['weights'])
            if ctx.kind == 'tokens' and isinstance(outputs.get(node_id), torch.Tensor):
                ctx.ids = outputs[node_id]
                ctx.pieces = [ctx.tokenizer.piece(i) for i in ctx.ids.reshape(-1).tolist()] if ctx.tokenizer else None
        ctx.kind = ''
        summary = _summary(order, outputs, ctx)
    backward = None
    if ctx.backward:
        progress('Going backward…')
        backward = go_backward(order, nodes, outputs, results, ctx)
    for key in [key for key in _cache if isinstance(key, tuple) and key not in used]:
        del _cache[key]  # random weights of blocks that changed or went away
    name = DEVICE_NAME
    return {'nodes': results, 'order': order, 'summary': summary, 'device': name, 'backward': backward,
            'ms': round((time.perf_counter() - started) * 1000), 'weights': job['weights'], 'tokens': ctx.pieces}


def go_backward(order: list[str], nodes: dict, outputs: dict, results: dict, ctx: Sample) -> dict:
    """Backpropagation: from the loss back through every block. Each value gets its gradient: how much the loss
    would change if that value changed a little (what training uses to change the weights)."""
    started = time.perf_counter()
    losses = [outputs[node_id] for node_id in order if is_loss(nodes[node_id])
              and isinstance(outputs.get(node_id), torch.Tensor) and outputs[node_id].dim() == 0
              and outputs[node_id].requires_grad]
    if not losses:
        return {'loss': None, 'error': 'the loss did not run', 'ms': 0}
    total = sum(losses)
    try:
        total.backward()
    except Exception as error:
        return {'loss': float(total.detach()), 'error': f'{type(error).__name__}: {error}', 'ms': 0}
    for node_id in order:
        out, result = outputs.get(node_id), results[node_id]
        if isinstance(out, torch.Tensor) and out.grad is not None:
            result['grad'] = view(out.grad, ctx)
        weights = ctx.weights_of.get(node_id)
        if weights:
            result['weight_grads'] = [{name: float(t.grad.norm()) for name, t in layer.items()
                                       if isinstance(t, torch.Tensor) and t.grad is not None}
                                      for layer in (weights if isinstance(weights, list) else [weights])]
    for line, name, value in ctx.watched:
        if value.grad is not None:
            line.setdefault('grads', []).append((name, view(value.grad, ctx)))
    ctx.watched.clear()
    return {'loss': float(total.detach()), 'error': None, 'ms': round((time.perf_counter() - started) * 1000)}


def run_block(node: dict, ins: list, sources: list[str], outputs: dict, trained_found: dict, used: set,
              ctx: Sample, model: str) -> dict:
    node_id, kind = node['id'], node['kind']
    p = dict(node['params'])
    if kind == 'tensor':
        p['sizes'] = _sizes(p.get('shape', '(B, 8)'))
    source = node.get('code') or inspect.getsource(getattr(block_code, kind, block_code.custom))
    filename = f'<block {node_id}>'
    result = {'source': source, 'weights': None, 'inputs': [], 'output': None, 'layers': [], 'error': None,
              'line': None, 'ms': 0}
    if any(source_id not in outputs for source_id in sources):
        result['error'] = 'its input did not run'
        return result
    if kind == 'tokens' and not ins:  # no Text block before it: the sample's sentence
        ins = [ctx.text]
    result['inputs'] = [view(x, ctx) for x in ins]
    w = None
    if node_id in trained_found:
        w = trained_found[node_id]
        result['weights'] = {'gpt2': 'GPT-2, trained', 'vit': 'ViT-Base, trained'}[model]
        if kind == 'positional':
            p['type'] = 'learned'  # the trained models learned their positions
    else:
        key = (node_id, kind, json.dumps(p, sort_keys=True, default=str),
               tuple(tuple(x.shape) for x in ins if isinstance(x, torch.Tensor)))
        used.add(key)
        if key not in _cache:
            try:
                _cache[key] = random_weights(node_id, kind, p, ins)
            except Exception as error:
                result['error'] = f'Could not make its weights: {error}'
                return result
        w = _cache[key]
        if w is not None:
            result['weights'] = 'random (the same every run)'
    if ctx.backward and w is not None:  # the weights' gradients: how training would change them
        ctx.weights_of[node_id] = w
        for layer in (w if isinstance(w, list) else [w]):
            for tensor in layer.values():
                if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
                    tensor.grad = None
                    try:
                        tensor.requires_grad_(True)
                    except RuntimeError:  # a view of another weight: its gradient shows there
                        pass
    started = time.perf_counter()
    try:
        function, wanted = load(source, filename)
        params = inspect.signature(function).parameters.values()
        extras = {'p': p, 'sample': ctx}
        takes_all = any(param.kind == param.VAR_POSITIONAL for param in params)
        positional = [param for param in params if param.name not in {'p', 'w', 'sample'}
                      and param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)]
        if not takes_all and len(ins) < len(positional):
            raise ValueError(f'it takes {len(positional)} input(s): connect them on the left')
        x = list(ins) if takes_all else list(ins)[:len(positional)]
        out = None
        for layer in (w if isinstance(w, list) else [w]):
            extras['w'] = layer
            kwargs = {param.name: extras[param.name] for param in params if param.name in extras}
            out, lines = traced(function, wanted, x, kwargs, ctx)
            result['layers'].append(lines)
            x = [out]
    except Exception as error:  # a mistake in the code: say which line
        result['error'] = f'{type(error).__name__}: {error}'
        result['line'] = error_line(error, filename)
        return result
    finally:
        result['ms'] = round((time.perf_counter() - started) * 1000, 1)
    if ctx.backward and isinstance(out, torch.Tensor) and out.requires_grad:
        out.retain_grad()
    outputs[node_id] = out
    result['output'] = view(out, ctx)
    return result


def _alive(pid: int) -> bool:
    """Whether the app that started this worker still runs."""
    if sys.platform == 'win32':
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return False
        try:
            return ctypes.windll.kernel32.WaitForSingleObject(handle, 0) == 0x102  # still running
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        import os
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main() -> None:
    port, key, parent = int(sys.argv[1]), bytes.fromhex(sys.argv[2]), int(sys.argv[3])
    connection = Client(('127.0.0.1', port), authkey=key)
    connection.send({'op': 'ready', 'device': DEVICE_NAME})
    while True:
        try:
            while not connection.poll(2):
                if not _alive(parent):  # the app is gone (even if it crashed): free the GPU
                    return
            job = connection.recv()
        except (EOFError, OSError):  # the app closed
            break
        if job.get('op') == 'quit':
            break
        try:
            result = run(job, lambda text: connection.send({'op': 'progress', 'text': text}))
            connection.send({'op': 'done', 'result': result})
        except Exception as error:
            traceback.print_exc()
            connection.send({'op': 'failed', 'error': f'{type(error).__name__}: {error}'})


if __name__ == '__main__':
    main()
