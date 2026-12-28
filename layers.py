"""The library of ML parts for the board, and the shape checks that color connections green or red.

A shape is a tuple of sizes, like ('B', 'T', 768): numbers are known sizes, letters are free sizes (batch, tokens).
Each kind of layer turns its input shapes into an output shape, or raises ShapeError saying why they don't fit.
To add a new kind of layer, add one entry to LAYERS.
"""
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field

Shape = tuple[int | str, ...]
TEXT: Shape = ('text',)  # what a Text block gives: words, not numbers yet


class ShapeError(Exception):
    """The inputs don't fit this layer."""


@dataclass
class Layer:
    caption: str
    icon: str  # a Material Symbols name
    color: str  # card color family, see static/style.css (.fl-c-…)
    category: str
    shape: Callable[[list[Shape], dict], Shape]
    params: dict = field(default_factory=dict)  # name: default value ('auto' = take it from the input)
    inputs: str = 'one'  # 'none', 'one', 'optional' (none or one), 'many' or 'any' (none, one or more)
    hint: str = ''


# ---------- small helpers ----------

def fmt(shape: Shape | None) -> str:
    if shape is None:
        return ''
    if shape == TEXT:
        return 'text'
    return 'scalar' if shape == () else '(' + ', '.join(str(size) for size in shape) + ')'


def parse_shape(text: str) -> Shape:
    """'(B, T, 768)' -> ('B', 'T', 768)"""
    sizes = [size.strip() for size in str(text).strip().strip('()[]').split(',') if size.strip()]
    return tuple(int(size) if size.isdigit() else size for size in sizes)


def _number(params: dict, name: str) -> int:
    value = str(params[name]).strip()
    if not re.fullmatch(r'-?\d+', value):
        raise ShapeError(f'{name} should be a number, not “{value}”')
    return int(value)


def _auto(params: dict, name: str, size: int | str) -> int | str:
    """The parameter's value, or the input's size if it is 'auto'; raises if they disagree."""
    if str(params.get(name, 'auto')).strip() == 'auto':
        return size
    value = _number(params, name)
    if isinstance(size, int) and size != value:
        raise ShapeError(f'{name} is {value}, but the input has {size}')
    return value


def _rank(shape: Shape, rank: int, what: str) -> None:
    if len(shape) != rank:
        raise ShapeError(f'expects {what}, gets {fmt(shape)}')


def _known(*sizes: int | str) -> bool:
    return all(isinstance(size, int) for size in sizes)


def _same(ins: list[Shape], params: dict) -> Shape:
    return ins[0]


# ---------- what each layer does to a shape ----------

def _image(ins, p):
    return ('B', _number(p, 'channels'), _number(p, 'height'), _number(p, 'width'))


def _text(ins, p):
    return TEXT


def _tokens(ins, p):
    if ins and ins[0] != TEXT:
        raise ShapeError(f'expects text: connect a Text block, not {fmt(ins[0])}')
    return ('B', parse_shape(p['length'])[0] if str(p['length']).strip() else 'T')


def _tensor(ins, p):
    return parse_shape(p['shape'])


def _embedding(ins, p):
    shape = ins[0]
    _rank(shape, 2, 'token ids shaped (B, T)')
    return (*shape, _number(p, 'dim'))


def _patch_embedding(ins, p):
    shape = ins[0]
    _rank(shape, 4, 'an image shaped (B, C, H, W)')
    patch = _number(p, 'patch')
    _, _, height, width = shape
    for name, size in (('height', height), ('width', width)):
        if isinstance(size, int) and size % patch:
            raise ShapeError(f'{name} {size} can’t be cut into {patch}×{patch} patches')
    count = (height // patch) * (width // patch) if _known(height, width) else 'N'
    return (shape[0], count, _number(p, 'dim'))


def _cls_token(ins, p):
    shape = ins[0]
    _rank(shape, 3, 'tokens shaped (B, N, D)')
    count = shape[1] + 1 if isinstance(shape[1], int) else f'{shape[1]}+1'
    return (shape[0], count, shape[2])


def _det_tokens(ins, p):
    shape = ins[0]
    _rank(shape, 3, 'tokens shaped (B, N, D)')
    queries = _number(p, 'count')
    count = shape[1] + queries if isinstance(shape[1], int) else f'{shape[1]}+{queries}'
    return (shape[0], count, shape[2])


def _take_last(ins, p):
    shape = ins[0]
    _rank(shape, 3, 'tokens shaped (B, N, D)')
    return (shape[0], _number(p, 'count'), shape[2])


def _to_tokens(ins, p):
    shape = ins[0]
    _rank(shape, 4, 'a feature map shaped (B, C, H, W)')
    _, channels, height, width = shape
    return (shape[0], height * width if _known(height, width) else f'{height}·{width}', channels)


def _last_dim(name: str) -> Callable[[list[Shape], dict], Shape]:
    def check(ins, p):
        _auto(p, name, ins[0][-1])
        return ins[0]
    return check


def _conv2d(ins, p):
    shape = ins[0]
    _rank(shape, 4, 'an image shaped (B, C, H, W)')
    batch, channels, height, width = shape
    _auto(p, 'in_channels', channels)
    kernel, stride, padding = _number(p, 'kernel'), _number(p, 'stride'), _number(p, 'padding')
    sizes = []
    for size in (height, width):
        if not isinstance(size, int):
            sizes.append('?')
            continue
        out = (size + 2 * padding - kernel) // stride + 1
        if out < 1:
            raise ShapeError(f'a {kernel}×{kernel} kernel doesn’t fit in {size} pixels')
        sizes.append(out)
    return (batch, _number(p, 'out_channels'), *sizes)


def _pool2d(ins, p):
    shape = ins[0]
    _rank(shape, 4, 'an image shaped (B, C, H, W)')
    kernel, stride = _number(p, 'kernel'), _number(p, 'stride')
    sizes = [(size - kernel) // stride + 1 if isinstance(size, int) else '?' for size in shape[2:]]
    if any(isinstance(size, int) and size < 1 for size in sizes):
        raise ShapeError('the image is too small for this pooling')
    return (*shape[:2], *sizes)


def _batchnorm(ins, p):
    shape = ins[0]
    if len(shape) < 2:
        raise ShapeError(f'expects channels in the 2nd place, gets {fmt(shape)}')
    _auto(p, 'channels', shape[1])
    return shape


def _global_pool(ins, p):
    shape = ins[0]
    _rank(shape, 4, 'an image shaped (B, C, H, W)')
    return shape[:2]


def _flatten(ins, p):
    shape = ins[0]
    if len(shape) < 2:
        raise ShapeError(f'nothing to flatten in {fmt(shape)}')
    rest = shape[1:]
    return (shape[0], math.prod(rest) if _known(*rest) else '·'.join(str(size) for size in rest))


def _attention(ins, p):
    shape = ins[0]
    _rank(shape, 3, 'tokens shaped (B, T, D)')
    dim, heads = _auto(p, 'dim', shape[2]), _number(p, 'heads')
    if isinstance(dim, int) and dim % heads:
        raise ShapeError(f'{dim} features can’t be split evenly into {heads} heads')
    return shape


def _linear(ins, p):
    shape = ins[0]
    _auto(p, 'in_features', shape[-1])
    return (*shape[:-1], _number(p, 'out_features'))


def _ffn(ins, p):
    _auto(p, 'dim', ins[0][-1])
    _number(p, 'hidden')
    return ins[0]


def _add(ins, p):
    first = ins[0]
    for other in ins[1:]:
        if len(other) != len(first) or any(_known(a, b) and a != b for a, b in zip(first, other)):
            raise ShapeError(f'can only add equal shapes: {fmt(first)} and {fmt(other)}')
    return first


def _concat(ins, p):
    axis = _number(p, 'dim')
    first = ins[0]
    if any(len(other) != len(first) for other in ins):
        raise ShapeError('all inputs need the same number of dimensions')
    axis = axis % len(first)
    for other in ins[1:]:
        for n, (a, b) in enumerate(zip(first, other)):
            if n != axis and _known(a, b) and a != b:
                raise ShapeError(f'sizes differ outside the joined dimension: {fmt(first)} and {fmt(other)}')
    sizes = [shape[axis] for shape in ins]
    total = sum(sizes) if _known(*sizes) else '+'.join(str(size) for size in sizes)
    return (*first[:axis], total, *first[axis + 1:])


def _pool_tokens(ins, p):
    shape = ins[0]
    _rank(shape, 3, 'tokens shaped (B, N, D)')
    return (shape[0], shape[2])


def _lm_head(ins, p):
    _auto(p, 'dim', ins[0][-1])
    return (*ins[0][:-1], _number(p, 'vocab'))


def _classifier(ins, p):
    shape = ins[0]
    if len(shape) == 3:
        raise ShapeError('expects one vector per example (B, D): add “Mean over tokens” or “Take CLS token” first')
    _rank(shape, 2, 'one vector per example (B, D)')
    _auto(p, 'dim', shape[1])
    return (shape[0], _number(p, 'classes'))


def _cross_entropy(ins, p):
    if len(ins[0]) < 2:
        raise ShapeError(f'expects scores for each class, gets {fmt(ins[0])}')
    if len(ins[0]) == 2 and str(p.get('target', 'auto')).strip() == 'auto':
        raise ShapeError('set target: the number of the right class')
    return ()


def _detection_loss(ins, p):
    if len(ins) != 2:
        raise ShapeError('takes two inputs: the class scores and the boxes of the queries')
    scores, boxes = ins
    _rank(scores, 3, 'class scores shaped (B, Q, classes + 1)')
    _rank(boxes, 3, 'boxes shaped (B, Q, 4)')
    if _known(boxes[2]) and boxes[2] != 4:
        raise ShapeError(f'a box is 4 numbers (center x, center y, width, height), not {boxes[2]}: connect the '
                         'class scores first, then the boxes')
    if _known(scores[1], boxes[1]) and scores[1] != boxes[1]:
        raise ShapeError(f'{scores[1]} queries have scores but {boxes[1]} have boxes')
    return ()


def _custom(ins, p):
    out = str(p.get('output', 'same')).strip()
    if out in {'', 'same'}:
        if not ins:
            raise ShapeError('write its output shape (like (B, 10)), or connect an input')
        return ins[0]
    return parse_shape(out)


LAYERS: dict[str, Layer] = {
    'text': Layer('Text', 'notes', 'gray', 'Inputs', _text, {}, 'none', 'The sentence that goes in'),
    'image': Layer('Image', 'image', 'gray', 'Inputs', _image, {'channels': 3, 'height': 224, 'width': 224},
                   'none', 'A batch of images'),
    'tokens': Layer('Tokenizer', 'text_fields', 'gray', 'Inputs', _tokens, {'length': 'T'}, 'optional',
                    'Text → token ids (GPT-2’s tokenizer)'),
    'tensor': Layer('Tensor', 'data_array', 'gray', 'Inputs', _tensor, {'shape': '(B, 768)'}, 'none',
                    'Any input with a shape you choose'),
    'embedding': Layer('Token embedding', 'view_week', 'pink', 'Embeddings', _embedding,
                       {'vocab': 50257, 'dim': 768}, hint='Looks up a vector for each token id'),
    'patch_embed': Layer('Patch embedding', 'grid_view', 'pink', 'Embeddings', _patch_embedding,
                         {'patch': 16, 'dim': 768}, hint='Cuts an image into patches, one vector each'),
    'cls_token': Layer('CLS token', 'add_box', 'pink', 'Embeddings', _cls_token,
                       hint='Adds one learned token in front'),
    'det_tokens': Layer('Object queries', 'select_all', 'pink', 'Embeddings', _det_tokens, {'count': 3},
                        hint='Adds learned query tokens: each one looks for an object'),
    'positional': Layer('Positional encoding', 'waves', 'pink', 'Embeddings', _last_dim('dim'),
                        {'dim': 'auto', 'type': 'sine'}, hint='Adds where each token is'),
    'conv2d': Layer('Conv2d', 'grid_on', 'teal', 'Convolution', _conv2d,
                    {'in_channels': 'auto', 'out_channels': 64, 'kernel': 3, 'stride': 1, 'padding': 1},
                    hint='Slides small filters over the image'),
    'maxpool': Layer('MaxPool2d', 'compress', 'teal', 'Convolution', _pool2d, {'kernel': 2, 'stride': 2},
                     hint='Keeps the largest value in each window'),
    'batchnorm': Layer('BatchNorm2d', 'balance', 'yellow', 'Normalization', _batchnorm, {'channels': 'auto'},
                       hint='Normalizes each channel over the batch'),
    'global_pool': Layer('Global avg pool', 'filter_center_focus', 'teal', 'Convolution', _global_pool,
                         hint='Averages each channel to one number'),
    'flatten': Layer('Flatten', 'view_stream', 'gray', 'Operations', _flatten, hint='Turns a grid into one long vector'),
    'mha': Layer('Multi-head attention', 'hub', 'orange', 'Attention & Transformers', _attention,
                 {'dim': 'auto', 'heads': 12, 'causal': 'auto'}, hint='Each token looks at the others'),
    'transformer': Layer('Transformer block', 'view_in_ar', 'orange', 'Attention & Transformers', _attention,
                         {'dim': 'auto', 'heads': 12, 'mlp_ratio': 4, 'repeat': 12, 'causal': 'auto'},
                         hint='Attention + feed-forward, with skips'),
    'linear': Layer('Linear', 'linear_scale', 'indigo', 'MLP', _linear, {'in_features': 'auto', 'out_features': 768},
                    hint='y = xW + b'),
    'ffn': Layer('Feed-forward', 'lan', 'blue', 'MLP', _ffn, {'dim': 'auto', 'hidden': 3072},
                 hint='Two linear layers with an activation between'),
    'layernorm': Layer('LayerNorm', 'balance', 'yellow', 'Normalization', _last_dim('dim'), {'dim': 'auto'},
                       hint='Normalizes each token’s features'),
    'relu': Layer('ReLU', 'show_chart', 'green', 'Activations', _same, hint='max(0, x)'),
    'gelu': Layer('GELU', 'show_chart', 'green', 'Activations', _same, hint='A smooth ReLU, used in Transformers'),
    'softmax': Layer('Softmax', 'bar_chart', 'green', 'Activations', _same, {'dim': -1},
                     hint='Turns scores into probabilities'),
    'sigmoid': Layer('Sigmoid', 'show_chart', 'green', 'Activations', _same, hint='Squeezes each number into 0…1'),
    'dropout': Layer('Dropout', 'grain', 'gray', 'Operations', _same, {'p': 0.1},
                     hint='Randomly zeroes values while training'),
    'identity': Layer('Pass-through', 'radio_button_unchecked', 'gray', 'Operations', _same,
                      hint='A tap to branch a skip connection from'),
    'add': Layer('Add', 'add', 'gray', 'Operations', _add, inputs='many', hint='Adds equal shapes (residual)'),
    'concat': Layer('Concat', 'merge', 'gray', 'Operations', _concat, {'dim': -1}, 'many',
                    hint='Joins tensors along one dimension'),
    'mean_tokens': Layer('Mean over tokens', 'functions', 'gray', 'Operations', _pool_tokens,
                         hint='Averages all tokens into one vector'),
    'take_cls': Layer('Take CLS token', 'output', 'gray', 'Operations', _pool_tokens,
                      hint='Keeps only the first token'),
    'take_last': Layer('Take last tokens', 'output', 'gray', 'Operations', _take_last, {'count': 3},
                       hint='Keeps the last tokens (like the object queries)'),
    'to_tokens': Layer('Grid → tokens', 'view_comfy', 'gray', 'Operations', _to_tokens,
                       hint='Each position of a feature map becomes a token'),
    'lm_head': Layer('LM head', 'linear_scale', 'indigo', 'Heads & losses', _lm_head, {'dim': 'auto', 'vocab': 50257},
                     hint='Scores every word in the vocabulary'),
    'classifier': Layer('Classifier head', 'label', 'indigo', 'Heads & losses', _classifier,
                        {'dim': 'auto', 'classes': 1000}, hint='Scores each class'),
    'cross_entropy': Layer('Cross-entropy loss', 'trending_down', 'red', 'Heads & losses', _cross_entropy,
                           {'target': 'auto'},
                           hint='How wrong the scores are; backprop starts here'),
    'detection_loss': Layer('Detection loss', 'center_focus_strong', 'red', 'Heads & losses', _detection_loss,
                            {'targets': '0: 0.27 0.55 0.48 0.80; 0: 0.75 0.50 0.45 0.85'}, 'many',
                            'Matches queries to objects, then class + box loss'),
    'output': Layer('Output', 'logout', 'gray', 'Heads & losses', _same, hint='The end of the model'),
    'custom': Layer('Custom layer', 'widgets', 'purple', 'Other', _custom, {'output': 'same'}, 'any',
                    hint='Anything else: write its code, and its output shape (or “same”)'),
}

HINTS = [('lm head', 'lm_head'), ('next token', 'output'), ('patch', 'patch_embed'), ('embed', 'embedding'),
         ('image', 'image'), ('position', 'positional'), ('cls', 'cls_token'), ('attention', 'mha'),
         ('transformer', 'transformer'), ('encoder', 'transformer'), ('decoder', 'transformer'),
         ('head', 'classifier'), ('feed', 'ffn'), ('mlp', 'ffn'), ('conv', 'conv2d'), ('pool', 'maxpool'),
         ('batchnorm', 'batchnorm'), ('norm', 'layernorm'), ('relu', 'relu'), ('gelu', 'gelu'),
         ('softmax', 'softmax'), ('dropout', 'dropout'), ('flatten', 'flatten'), ('concat', 'concat'),
         ('loss', 'cross_entropy'), ('linear', 'linear'), ('projection', 'linear'), ('token', 'tokens'),
         ('sentence', 'text'), ('prompt', 'text'), ('text', 'text'), ('output', 'output'), ('input', 'tensor')]


def guess_kind(name: str) -> str:
    """'Multi-head attention' -> 'mha'"""
    lower = name.lower()
    return next((kind for hint, kind in HINTS if hint in lower), 'custom')


# ---------- checking a whole board ----------

def _order(ids: list[str], incoming: dict[str, list[dict]]) -> list[str]:
    """Layers in an order where every layer comes after its inputs; layers in a loop are left out."""
    waiting = {node_id: {edge['source'] for edge in incoming[node_id]} for node_id in ids}
    order: list[str] = []
    ready = [node_id for node_id in ids if not waiting[node_id]]
    while ready:
        node_id = ready.pop(0)
        order.append(node_id)
        for other in ids:
            if node_id in waiting[other]:
                waiting[other].discard(node_id)
                if not waiting[other] and other not in order and other not in ready:
                    ready.append(other)
    return order


def check(board: dict) -> dict:
    """Work out every layer's input and output shapes. Returns
    {'nodes': {id: {'shape', 'inputs', 'error', 'warning'}},
     'edges': {id: {'state': ok/bad/unknown/warn, 'label', 'message'}}}."""
    layers = {node['id']: node for node in board.get('nodes', [])
              if node.get('type') == 'layer' and node.get('data', {}).get('kind') in LAYERS}
    edges = [edge for edge in board.get('edges', []) if edge.get('source') in layers and edge.get('target') in layers]
    incoming: dict[str, list[dict]] = {node_id: [] for node_id in layers}
    for edge in edges:
        incoming[edge['target']].append(edge)
    shapes: dict[str, Shape] = {}
    nodes: dict[str, dict] = {}
    order = _order(list(layers), incoming)
    for node_id in layers:
        if node_id not in order:
            nodes[node_id] = {'shape': '', 'inputs': [], 'error': 'is part of a loop', 'warning': ''}
    for node_id in order:
        data = layers[node_id]['data']
        layer = LAYERS[data['kind']]
        params = {**layer.params, **data.get('params', {})}
        status = {'shape': '', 'inputs': [], 'error': '', 'warning': ''}
        ins = [shapes.get(edge['source']) for edge in incoming[node_id]]
        status['inputs'] = [fmt(shape) if shape is not None else '?' for shape in ins]
        try:
            if layer.inputs == 'none':
                if ins:
                    status['warning'] = 'an input block ignores what is connected to it'
                shapes[node_id] = layer.shape([], params)
            elif layer.inputs in {'optional', 'any'} and not ins:
                shapes[node_id] = layer.shape([], params)
            elif not ins:
                status['warning'] = 'connect an input on the left'
            elif all(shape is not None for shape in ins):
                if layer.inputs in {'one', 'optional'} and len(ins) > 1:
                    raise ShapeError('takes one input: join several with Add or Concat first')
                if layer.inputs == 'many' and len(ins) < 2:
                    status['warning'] = 'usually joins two or more inputs'
                shapes[node_id] = layer.shape(ins, params)
        except ShapeError as error:
            status['error'] = str(error)
        status['shape'] = fmt(shapes.get(node_id))
        nodes[node_id] = status
    result_edges: dict[str, dict] = {}
    for edge in edges:
        shape, target = shapes.get(edge['source']), nodes.get(edge['target'], {})
        state = 'unknown' if shape is None else 'bad' if target.get('error') else 'ok'
        result_edges[edge['id']] = {'state': state, 'label': fmt(shape), 'message': target.get('error', '')}
        if layers[edge['source']]['data']['kind'] == 'softmax' and layers[edge['target']]['data']['kind'] == 'cross_entropy':
            target['warning'] = 'cross-entropy expects raw scores (logits): remove the Softmax before it'
            result_edges[edge['id']]['state'] = 'warn'
    return {'nodes': nodes, 'edges': result_edges}


# ---------- ready-made pieces for the library ----------

def _chain(names: list[tuple[str, str, dict]], y: int = 0, step: int = 320) -> dict:
    """Layers in a row, each connected to the next."""
    nodes = [{'id': f'n{n}', 'type': 'layer', 'position': {'x': n * step, 'y': y},
              'data': {'kind': kind, 'name': name, 'params': params}} for n, (kind, name, params) in enumerate(names)]
    edges = [{'id': f'e{n}', 'source': f'n{n}', 'target': f'n{n + 1}'} for n in range(len(nodes) - 1)]
    return {'nodes': nodes, 'edges': edges}


def _graph(nodes: list[tuple], links: list[tuple[str, str]]) -> dict:
    """Layers at given places: (id, kind, name, x, y, params), with connections (from id, to id)."""
    return {'nodes': [{'id': node_id, 'type': 'layer', 'position': {'x': x, 'y': y},
                       'data': {'kind': kind, 'name': name, 'params': params}}
                      for node_id, kind, name, x, y, params in nodes],
            'edges': [{'id': f'e{n}', 'source': a, 'target': b} for n, (a, b) in enumerate(links)]}


def _transformer_inside() -> dict:
    """A pre-norm Transformer block, as in GPT-2 and ViT: two sub-layers, each with a skip connection."""
    return _graph([('in', 'tensor', 'Tokens in', 0, 0, {'shape': '(B, T, 768)'}),
                   ('ln1', 'layernorm', 'LayerNorm', 320, 0, {}),
                   ('attn', 'mha', 'Multi-head attention', 640, 0, {}),
                   ('add1', 'add', 'Add', 960, 160, {}),
                   ('ln2', 'layernorm', 'LayerNorm', 1080, 0, {}),
                   ('ffn', 'ffn', 'Feed-forward', 1400, 0, {}),
                   ('add2', 'add', 'Add', 1720, 160, {})],
                  [('in', 'ln1'), ('ln1', 'attn'), ('attn', 'add1'), ('in', 'add1'), ('add1', 'ln2'),
                   ('ln2', 'ffn'), ('ffn', 'add2'), ('add1', 'add2')])


def _resnet_block() -> dict:
    """A ResNet basic block: two 3×3 convolutions, and the input added back before the last ReLU."""
    return _graph([('in', 'tensor', 'Feature map in', 0, 0, {'shape': '(B, 64, 56, 56)'}),
                   ('c1', 'conv2d', 'Conv2d', 320, 0, {'out_channels': 64}),
                   ('b1', 'batchnorm', 'BatchNorm2d', 640, 0, {}),
                   ('r1', 'relu', 'ReLU', 960, 0, {}),
                   ('c2', 'conv2d', 'Conv2d', 1280, 0, {'out_channels': 64}),
                   ('b2', 'batchnorm', 'BatchNorm2d', 1600, 0, {}),
                   ('add', 'add', 'Add', 1920, 160, {}),
                   ('r2', 'relu', 'ReLU', 2040, 0, {})],
                  [('in', 'c1'), ('c1', 'b1'), ('b1', 'r1'), ('r1', 'c2'), ('c2', 'b2'), ('b2', 'add'),
                   ('in', 'add'), ('add', 'r2')])


TEMPLATES = {
    'GPT (decoder-only)': _chain([('text', 'Text', {}), ('tokens', 'Tokenizer', {}),
                                  ('embedding', 'Token embedding', {}),
                                  ('positional', 'Positional encoding', {}),
                                  ('transformer', 'Transformer block', {}), ('layernorm', 'LayerNorm', {}),
                                  ('lm_head', 'LM head', {}), ('cross_entropy', 'Loss', {})]),
    'Vision Transformer (ViT)': _chain([('image', 'Image', {}), ('patch_embed', 'Patch embedding', {}),
                                        ('cls_token', 'CLS token', {}), ('positional', 'Positional encoding', {}),
                                        ('transformer', 'Transformer block', {}), ('layernorm', 'LayerNorm', {}),
                                        ('take_cls', 'Take CLS token', {}), ('classifier', 'Classifier head', {})]),
    'Small CNN classifier': _chain([('image', 'Image', {'height': 32, 'width': 32}),
                                    ('conv2d', 'Conv2d', {'out_channels': 32}), ('relu', 'ReLU', {}),
                                    ('maxpool', 'MaxPool2d', {}), ('conv2d', 'Conv2d', {'out_channels': 64}),
                                    ('relu', 'ReLU', {}), ('global_pool', 'Global avg pool', {}),
                                    ('classifier', 'Classifier head', {'classes': 10})]),
    'CNN stage': _chain([('conv2d', 'Conv2d', {}), ('batchnorm', 'BatchNorm2d', {}), ('relu', 'ReLU', {}),
                         ('maxpool', 'MaxPool2d', {})]),
    'Transformer block (inside)': _transformer_inside(),
    'ResNet block (inside)': _resnet_block(),
}


def library(presets: list[dict]) -> list[dict]:
    """Everything the board's library panel shows: your saved parts, layers, and ready-made pieces."""
    items = []
    for preset in presets:
        caption = preset.get('caption', '')
        template = preset.get('template')
        layer = LAYERS.get(preset.get('kind', ''))
        if isinstance(template, dict):
            blocks = sum(1 for node in template.get('nodes', []) if node.get('type') == 'layer')
            items.append({'id': f'mine:{caption}', 'caption': caption, 'icon': 'dashboard_customize', 'color': 'blue',
                          'category': 'My parts', 'template': template, 'hint': f'A group of {blocks} blocks'})
        elif layer:
            items.append({'id': f'mine:{caption}', 'kind': preset['kind'], 'caption': caption, 'icon': layer.icon,
                          'color': layer.color, 'category': 'My parts', 'inputs': layer.inputs,
                          'params': {**layer.params, **preset.get('params', {})}, 'hint': layer.caption})
    items += [{'id': f'layer:{kind}', 'kind': kind, 'caption': layer.caption, 'icon': layer.icon,
               'color': layer.color, 'category': layer.category, 'params': layer.params, 'hint': layer.hint,
               'inputs': layer.inputs}
              for kind, layer in LAYERS.items()]
    items += [{'id': f'template:{name}', 'caption': name, 'icon': 'dashboard_customize', 'color': 'gray',
               'category': 'Ready-made', 'template': template, 'hint': f'{len(template["nodes"])} blocks, connected'}
              for name, template in TEMPLATES.items()]
    return items


def board_from_names(names: list[str]) -> dict:
    """A first board for a new topic: one block per name, in a row, each connected to the next."""
    return _chain([(guess_kind(name), name.strip(), {}) for name in names if name.strip()], y=80)
