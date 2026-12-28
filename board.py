"""The board: a big zoomable canvas for each part, drawn in the browser by static/board.js.

Python gives it the library of ML parts and the results of the shape checks (layers.py),
saves what changes, and reacts when something on it is tapped (see PartPage in main.py).
The functions below change a board (a dict of nodes and edges); the AI assistant uses them too.
"""
import json
import re
import secrets
from html import escape

from nicegui.element import Element

import layers
import notes
import storage

NODE_TYPES = {'layer', 'note', 'image', 'html', 'file', 'frame'}
NODE_KEYS = ('id', 'type', 'position', 'data', 'parentNode', 'style', 'zIndex')
EDGE_KEYS = ('id', 'source', 'target', 'sourceHandle', 'targetHandle')
TINTS = {'gray': '#f2f2f7', 'pink': '#ffe9ef', 'teal': '#ddf3f6', 'orange': '#ffeedd', 'blue': '#e2efff',
         'indigo': '#ebebff', 'yellow': '#fff6d1', 'green': '#e3f7e8', 'red': '#ffe5e3', 'purple': '#f2e9ff'}
SIZES = {'layer': (220, 120), 'note': (280, 160), 'image': (340, 240), 'html': (560, 400), 'file': (250, 72),
         'frame': (620, 320)}
OPERATORS = {'add', 'concat', 'identity'}
NOTE_COLORS = ('yellow', 'green', 'blue', 'pink', 'purple', 'gray')
STEP = 320  # from one block to the next, left to right
GAP = 80  # space kept between things placed below each other


class Board(Element, component='static/board.js', esm={'studymap-flow': 'flow'}):
    """props: board (nodes and edges), status (shape checks), library (parts), media (this part's files),
    path (the part, to remember the view) and back (the part above: {'title', 'url'})."""

    def __init__(self, board: dict, status: dict, library: list[dict], media: list[dict], path: str,
                 back: dict | None = None) -> None:
        super().__init__()
        self._props.update(board=board, status=status, library=library, media=media, path=path, back=back or {},
                           uploadUrl='')

    def set_status(self, status: dict) -> None:
        self.run_method('setStatus', status)

    def set_board(self, board: dict, rev: int, status: dict) -> None:
        """Replace everything on the board (after the AI changed it). Older changes from the browser are ignored."""
        self.run_method('setBoard', board, rev, status)

    def set_library(self, library: list[dict]) -> None:
        self.run_method('setLibrary', library)

    def set_media(self, media: list[dict]) -> None:
        self.run_method('setMedia', media)

    def update_node(self, node_id: str, data: dict) -> None:
        """Change some of a node's data, like its name or parameters."""
        self.run_method('updateNode', node_id, data)

    def remove_node(self, node_id: str) -> None:
        self.run_method('removeNode', node_id)

    def remove_edge(self, edge_id: str) -> None:
        self.run_method('removeEdge', edge_id)

    def focus_node(self, node_id: str) -> None:
        self.run_method('focusNode', node_id)

    def highlight(self, node_ids: list[str]) -> None:
        """Show new things: zoom to them and make them glow for a moment."""
        self.run_method('highlight', node_ids)

    def remember(self, node_id: str) -> None:
        """Before opening a block's part: come back to this block later."""
        self.run_method('remember', node_id)

    def unselect(self) -> None:
        self.run_method('unselect')

    def place_files(self, items: list[dict]) -> None:
        """Put just-uploaded files on the board, where they were dropped."""
        self.run_method('placeFiles', items)


def clean_board(raw) -> dict | None:
    """The board as sent by the browser, keeping only what belongs in board.json (None if it isn't a board)."""
    if not isinstance(raw, dict) or not isinstance(raw.get('nodes'), list) or not isinstance(raw.get('edges'), list):
        return None
    nodes = []
    for node in raw['nodes']:
        if not isinstance(node, dict) or node.get('type') not in NODE_TYPES or not isinstance(node.get('id'), str):
            continue
        if not isinstance(node.get('data'), dict) or not isinstance(node.get('position'), dict):
            continue
        if node['type'] in {'image', 'html', 'file'} and not str(node['data'].get('url', '')).startswith('/files/'):
            continue  # files on a board always come from a part's files/ folder
        nodes.append({key: node[key] for key in NODE_KEYS if node.get(key) is not None})
    ids, every = set(), {node['id'] for node in nodes}
    for node in nodes:  # two items with one id would act as one: the later one gets its own
        if node['id'] in ids:
            base, number = node['id'], 2
            while f'{base}-{number}' in every:
                number += 1
            node['id'] = f'{base}-{number}'
            every.add(node['id'])
        ids.add(node['id'])
    for node in nodes:
        if node.get('parentNode') not in ids:
            node.pop('parentNode', None)
    edges = [{key: edge[key] for key in EDGE_KEYS if edge.get(key) is not None}
             for edge in raw['edges']
             if isinstance(edge, dict) and isinstance(edge.get('id'), str)
             and edge.get('source') in ids and edge.get('target') in ids]
    return {'nodes': nodes, 'edges': edges}


def logic(board: dict) -> str:
    """What the shape checks depend on (not where things are), to skip checking after a block was only moved."""
    return json.dumps([[[node['id'], node['type'], node['data']] for node in board.get('nodes', [])],
                       [[edge['source'], edge['target']] for edge in board.get('edges', [])]], sort_keys=True)


def typed(text) -> int | float | str:
    """A parameter as typed: '12' -> 12, '0.1' -> 0.1, 'auto' stays 'auto'."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return text
    text = str(text).strip()
    if re.fullmatch(r'-?\d+', text):
        return int(text)
    if re.fullmatch(r'-?\d*\.\d+', text):
        return float(text)
    return text


# ---------- finding things ----------

def new_id(prefix: str = 'n') -> str:
    return prefix + secrets.token_hex(4)


def find(board: dict, node_id: str | None) -> dict | None:
    return next((node for node in board['nodes'] if node['id'] == node_id), None)


def name_of(node: dict | None) -> str:
    """A node's name. For blocks and frames it is also the name of the part they open."""
    if node is None:
        return '?'
    data = node.get('data', {})
    name = ' '.join(str(data.get('name', '')).split())
    if name:
        return name
    if node.get('type') == 'frame':
        return 'Frame'
    if node.get('type') == 'layer':
        return layers.LAYERS.get(data.get('kind'), layers.LAYERS['custom']).caption
    return str(node.get('type', ''))


def child_path(path: str, name: str) -> str:
    """The part a block or frame named `name` opens."""
    return f'{path}/{storage.slugify(name)}'


def _px(value, default: float) -> float:
    """'340px' -> 340"""
    return float(re.sub(r'[^\d.]', '', str(value or '')) or default)


def _size(node: dict) -> tuple[float, float]:
    style = node.get('style') or {}
    width, height = SIZES.get(node.get('type', ''), SIZES['layer'])
    if node.get('type') == 'layer' and node.get('data', {}).get('kind') in OPERATORS:
        width, height = 36, 36
    return _px(style.get('width'), width), _px(style.get('height'), height)


def absolute(board: dict, node: dict | None) -> tuple[float, float]:
    """Where a node is on the board. Positions of things inside a frame or image count from its corner."""
    nodes = {item['id']: item for item in board['nodes']}
    x = y = 0.0
    seen = set()
    while node is not None and node['id'] not in seen:
        seen.add(node['id'])
        x += node.get('position', {}).get('x', 0)
        y += node.get('position', {}).get('y', 0)
        node = nodes.get(node.get('parentNode'))
    return x, y


def _depth(board: dict, node: dict) -> int:
    nodes = {item['id']: item for item in board['nodes']}
    depth, parent = 0, nodes.get(node.get('parentNode'))
    while parent is not None and depth < 20:
        depth, parent = depth + 1, nodes.get(parent.get('parentNode'))
    return depth


def _edge(source: str, target: str) -> dict:
    return {'id': new_id('e'), 'source': source, 'target': target}


# ---------- making room ----------

def _shift(board: dict, after_x: float, top: float, bottom: float, dx: float) -> None:
    """Move what starts right of after_x, in the rows between top and bottom, by dx. Things inside move with it."""
    moved: set[str] = set()
    for node in sorted(board['nodes'], key=lambda item: _depth(board, item)):
        if node.get('parentNode') in moved:
            moved.add(node['id'])
            continue
        x, y = absolute(board, node)
        _, height = _size(node)
        if x > after_x and y < bottom and y + height > top:
            node['position'] = {**node['position'], 'x': round(node['position'].get('x', 0) + dx)}
            moved.add(node['id'])


def _fit_frames(board: dict) -> None:
    """Make frames big enough for the blocks inside them."""
    for frame in [node for node in board['nodes'] if node['type'] == 'frame']:
        inside = [node for node in board['nodes'] if node.get('parentNode') == frame['id']]
        if not inside:
            continue
        right = max(node['position']['x'] + _size(node)[0] for node in inside) + 40
        bottom = max(node['position']['y'] + _size(node)[1] for node in inside) + 40
        width, height = _size(frame)
        style = dict(frame.get('style') or {})
        if right > width:
            style['width'] = f'{round(right)}px'
        if bottom > height:
            style['height'] = f'{round(bottom)}px'
        frame['style'] = style


def _overlaps(board: dict, x: float, y: float, width: float, height: float) -> bool:
    for node in board['nodes']:
        if node.get('parentNode'):
            continue
        nx, ny = absolute(board, node)
        nw, nh = _size(node)
        if x < nx + nw and nx < x + width and y < ny + nh and ny < y + height:
            return True
    return False


def free_spot(board: dict, width: float, height: float, near: str | None = None) -> tuple[float, float]:
    """A place with nothing on it: under the node `near`, or under everything."""
    node = find(board, near) if near else None
    if node is not None:
        x, y = absolute(board, node)
        y += _size(node)[1] + GAP
    elif board['nodes']:
        x = min(absolute(board, item)[0] for item in board['nodes'])
        y = max(absolute(board, item)[1] + _size(item)[1] for item in board['nodes']) + GAP
    else:
        x = y = 0
    while _overlaps(board, x, y, width, height):
        y += 40
    return round(x), round(y)


# ---------- changing a board ----------

def add_chain(board: dict, blocks: list[dict], after: str | None = None, before: str | None = None,
              branch: bool = False) -> list[str]:
    """Add layers in flow order, each connected to the next, and put them into the flow:
    after the block `after`, before the block `before`, or between both. Blocks to the right move over.
    `blocks` holds {'kind', 'name', 'params'}. Returns the new ids."""
    anchor_after = find(board, after) if after else None
    anchor_before = find(board, before) if before else None
    if after and anchor_after is None:
        raise ValueError(f'There is no block with id “{after}”.')
    if before and anchor_before is None:
        raise ValueError(f'There is no block with id “{before}”.')
    if not blocks:
        return []
    room = len(blocks) * STEP
    block_height = SIZES['layer'][1]
    if anchor_after is not None:
        x, y = absolute(board, anchor_after)
        width, height = _size(anchor_after)
        parent = anchor_after.get('parentNode')
        start_x, start_y = x + max(STEP, width + 100), y + height / 2 - block_height / 2
        if height < 60:  # after a round operator, line up with the row of blocks
            start_y = y + height / 2 - 50
        if branch and anchor_before is None:  # a side branch gets a row of its own, below
            start_y = y + max(height, block_height) + GAP
            while _overlaps(board, start_x, start_y, room, block_height):
                start_y += 40
        else:
            _shift(board, x + 1, y - 40, y + height + 40, room)
    elif anchor_before is not None:
        x, y = absolute(board, anchor_before)
        width, height = _size(anchor_before)
        parent = anchor_before.get('parentNode')
        start_x, start_y = x, y + height / 2 - block_height / 2 if height < 60 else y
        _shift(board, x - 1, y - 40, y + height + 40, room)
    else:
        parent = None
        start_x, start_y = free_spot(board, room, block_height)
    parent_x, parent_y = absolute(board, find(board, parent)) if parent else (0, 0)
    new_nodes = []
    for n, spec in enumerate(blocks):
        kind = spec.get('kind') if spec.get('kind') in layers.LAYERS else 'custom'
        node = {'id': new_id(), 'type': 'layer',
                'position': {'x': round(start_x + n * STEP - parent_x), 'y': round(start_y - parent_y)},
                'data': {'kind': kind, 'name': ' '.join(str(spec.get('name') or '').split())
                         or layers.LAYERS[kind].caption,
                         'params': {key: typed(value) for key, value in (spec.get('params') or {}).items()}}}
        if parent:
            node['parentNode'] = parent
        new_nodes.append(node)
    board['nodes'].extend(new_nodes)
    ids = [node['id'] for node in new_nodes]
    board['edges'].extend(_edge(source, target) for source, target in zip(ids, ids[1:]))
    if anchor_after is not None and anchor_before is not None:
        disconnect(board, after, before)
        board['edges'] += [_edge(after, ids[0]), _edge(ids[-1], before)]
    elif anchor_after is not None:
        if not branch:  # what came after `after` now comes after the new blocks
            for edge in board['edges']:
                if edge['source'] == after and edge['target'] not in ids:
                    edge['source'] = ids[-1]
        board['edges'].append(_edge(after, ids[0]))
    elif anchor_before is not None:
        for edge in board['edges']:
            if edge['target'] == before and edge['source'] not in ids:
                edge['target'] = ids[0]
        board['edges'].append(_edge(ids[-1], before))
    _fit_frames(board)
    return ids


def remove(board: dict, ids: list[str], bridge: bool = True) -> list[str]:
    """Remove nodes. A block taken out of a chain leaves no hole: its input is connected to what came after it,
    and the blocks to its right move left. Things inside a removed frame or image stay where they are."""
    removed = []
    for node_id in ids:
        node = find(board, node_id)
        if node is None:
            continue
        x, y = absolute(board, node)
        _, height = _size(node)
        parent = node.get('parentNode')
        parent_x, parent_y = absolute(board, find(board, parent)) if parent else (0, 0)
        for child in [item for item in board['nodes'] if item.get('parentNode') == node_id]:
            child_x, child_y = absolute(board, child)
            child['position'] = {'x': round(child_x - parent_x), 'y': round(child_y - parent_y)}
            if parent:
                child['parentNode'] = parent
            else:
                child.pop('parentNode', None)
        sources = [edge['source'] for edge in board['edges'] if edge['target'] == node_id]
        targets = [edge['target'] for edge in board['edges'] if edge['source'] == node_id]
        board['nodes'] = [item for item in board['nodes'] if item['id'] != node_id]
        board['edges'] = [edge for edge in board['edges'] if node_id not in (edge['source'], edge['target'])]
        if bridge and node['type'] == 'layer' and len(sources) == 1 and targets:
            for target in targets:
                if target != sources[0]:
                    connect(board, sources[0], target)
            _shift(board, x + 1, y - 40, y + height + 40, -STEP)
        removed.append(node_id)
    return removed


def connect(board: dict, source: str, target: str) -> bool:
    """Connect two blocks. Returns False if they already were."""
    for node_id in (source, target):
        node = find(board, node_id)
        if node is None:
            raise ValueError(f'There is no block with id “{node_id}”.')
        if node['type'] != 'layer':
            raise ValueError(f'Only blocks can be connected; “{node_id}” is a {node["type"]}.')
    if source == target:
        raise ValueError('A block can’t be connected to itself.')
    if any(edge['source'] == source and edge['target'] == target for edge in board['edges']):
        return False
    board['edges'].append(_edge(source, target))
    return True


def disconnect(board: dict, source: str, target: str) -> int:
    """Remove the connections from source to target. Returns how many there were."""
    before = len(board['edges'])
    board['edges'] = [edge for edge in board['edges'] if not (edge['source'] == source and edge['target'] == target)]
    return before - len(board['edges'])


def update_block(board: dict, node_id: str, kind: str | None = None, params: dict | None = None) -> dict:
    """Change a block's layer type (its settings start fresh) and/or some of its settings."""
    node = find(board, node_id)
    if node is None or node['type'] != 'layer':
        raise ValueError(f'There is no block with id “{node_id}”.')
    if kind and kind != node['data'].get('kind'):
        if kind not in layers.LAYERS:
            raise ValueError(f'Unknown layer type “{kind}”.')
        node['data'] = {**node['data'], 'kind': kind, 'params': {}}
    if params:
        node['data']['params'] = {**node['data'].get('params', {}),
                                  **{key: typed(value) for key, value in params.items()}}
    return node


def rename(board: dict, path: str, node_id: str, new_name: str) -> bool:
    """Rename a block or frame on the board of part `path`. Its own part (notes, files, board) is renamed along,
    unless another block shares it."""
    node = find(board, node_id)
    new_name = ' '.join(str(new_name).split())
    if node is None or node['type'] not in {'layer', 'frame'} or not new_name \
            or new_name == node['data'].get('name'):
        return False
    old_path, new_path = child_path(path, name_of(node)), child_path(path, new_name)
    shared = any(other is not node and other.get('type') in {'layer', 'frame'}
                 and child_path(path, name_of(other)) == old_path for other in board['nodes'])
    if old_path != new_path and not shared and storage.exists(old_path) and not storage.exists(new_path):
        storage.move_part(old_path, new_path)
        storage.set_title(new_path, new_name)
    node['data'] = {**node['data'], 'name': new_name}
    return True


def add_note(board: dict, text: str, near: str | None = None, color: str = 'yellow') -> str:
    """A sticky note (Markdown and math), under the node `near` or under everything."""
    width = SIZES['note'][0]
    x, y = free_spot(board, width, 60 + 22 * text.count('\n') + len(text) // 2, near)
    node = {'id': new_id(), 'type': 'note', 'position': {'x': x, 'y': y}, 'style': {'width': f'{width}px'},
            'data': {'text': text, 'html': notes.to_html(text), 'color': color if color in NOTE_COLORS else 'yellow'}}
    board['nodes'].append(node)
    return node['id']


def add_media(board: dict, item: dict, near: str | None = None) -> str:
    """Put a file on the board: an image, an HTML figure or another file. `item` holds media, url, name, kind."""
    media = item['media'] if item.get('media') in {'image', 'html'} else 'file'
    width, height = SIZES[media]
    x, y = free_spot(board, width, height, near)
    node = {'id': new_id(), 'type': media, 'position': {'x': x, 'y': y},
            'style': {'width': f'{width}px', 'height': f'{height}px'},
            'data': {'url': item['url'], 'name': item['name'], 'kind': item.get('kind', '')}}
    if media == 'image':
        node['zIndex'] = -2  # frames drawn on an image stay on top of it
    board['nodes'].append(node)
    return node['id']


# ---------- describing a board in words (for the AI) ----------

def _reading_order(board: dict) -> list[dict]:
    """Top to bottom in rows, left to right within a row."""
    def key(node: dict) -> tuple:
        x, y = absolute(board, node)
        return round(y / 200), x
    return sorted(board['nodes'], key=key)


def summary(board: dict, status: dict | None = None) -> str:
    status = status or layers.check(board)
    ordered = _reading_order(board)
    nodes = {node['id']: node for node in board['nodes']}
    lines = ['Blocks, in reading order (id "name" [type settings] inputs -> output):']
    blocks = [node for node in ordered if node['type'] == 'layer']
    for node in blocks:
        kind = node['data'].get('kind', 'custom')
        layer = layers.LAYERS.get(kind, layers.LAYERS['custom'])
        params = {**layer.params, **node['data'].get('params', {})}
        settings = ' '.join(f'{key}={value}' for key, value in params.items())
        info = status['nodes'].get(node['id'], {})
        inputs = ', '.join(info.get('inputs', [])) or ('no input' if layer.inputs != 'none' else 'starts the flow')
        line = f'- {node["id"]} "{name_of(node)}" [{kind}{" " + settings if settings else ""}] {inputs} -> ' \
               f'{info.get("shape") or "?"}'
        if info.get('error'):
            line += f'  PROBLEM: {info["error"]}'
        elif info.get('warning'):
            line += f'  warning: {info["warning"]}'
        parent = nodes.get(node.get('parentNode'))
        if parent is not None:
            line += f'  (inside {parent["type"]} {parent["id"]})'
        lines.append(line)
    if not blocks:
        lines.append('- none yet')
    lines.append('Connections: ' + (', '.join(f'{edge["source"]}->{edge["target"]}' for edge in board['edges'])
                                    or 'none'))
    for kind, title in (('frame', 'Frames'), ('note', 'Sticky notes'), ('image', 'Images'),
                        ('html', 'HTML figures'), ('file', 'Other files')):
        items = [node for node in ordered if node['type'] == kind]
        if not items:
            continue
        lines.append(f'{title}:')
        for node in items:
            if kind == 'note':
                text = notes.excerpt(node['data'].get('text', ''), 100) or '(empty)'
                lines.append(f'- {node["id"]}: “{text}”')
                continue
            line = f'- {node["id"]} "{name_of(node) if kind == "frame" else node["data"].get("name", "")}"'
            if kind == 'frame':
                if node['data'].get('repeat'):
                    line += f' ×{node["data"]["repeat"]}'
                parent = nodes.get(node.get('parentNode'))
                inside = [item['id'] for item in board['nodes'] if item.get('parentNode') == node['id']]
                if parent is not None and parent['type'] == 'image':
                    line += f' (marks a part of image {parent["id"]})'
                if inside:
                    line += ' contains ' + ', '.join(inside)
            lines.append(line)
    return '\n'.join(lines)


def preview_svg(board: dict) -> str:
    """A small picture of a board, for the topic cards and for blocks seen up close."""
    nodes = {node['id']: node for node in board.get('nodes', [])}
    if not nodes:
        return ''
    boxes = {}
    for node_id, node in nodes.items():
        x, y = node.get('position', {}).get('x', 0), node.get('position', {}).get('y', 0)
        parent = nodes.get(node.get('parentNode', ''))
        if parent:
            x, y = x + parent.get('position', {}).get('x', 0), y + parent.get('position', {}).get('y', 0)
        boxes[node_id] = (x, y, *_size(node))
    left = min(box[0] for box in boxes.values()) - 24
    top = min(box[1] for box in boxes.values()) - 40
    width = max(box[0] + box[2] for box in boxes.values()) - left + 24
    height = max(box[1] + box[3] for box in boxes.values()) - top + 24
    lines, shapes = [], []
    for edge in board.get('edges', []):
        if edge.get('source') in boxes and edge.get('target') in boxes:
            sx, sy, sw, sh = boxes[edge['source']]
            tx, ty, _, th = boxes[edge['target']]
            lines.append(f'<path d="M{sx + sw:.0f},{sy + sh / 2:.0f} C{sx + sw + 60:.0f},{sy + sh / 2:.0f} '
                         f'{tx - 60:.0f},{ty + th / 2:.0f} {tx:.0f},{ty + th / 2:.0f}" fill="none" stroke="#b0b0b8" '
                         'stroke-width="3"/>')
    for node_id, node in sorted(nodes.items(), key=lambda item: {'image': 0, 'frame': 1}.get(item[1].get('type'), 2)):
        x, y, w, h = boxes[node_id]
        kind, data = node.get('type'), node.get('data', {})
        if kind == 'frame':
            shapes.append(f'<rect x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" rx="22" '
                          'fill="rgba(0,113,227,0.04)" stroke="#9fc5f8" stroke-width="3"/>'
                          f'<text x="{x + 8:.0f}" y="{y - 12:.0f}" font-size="24" font-weight="600" fill="#0071e3">'
                          f'{escape(str(data.get("name", ""))[:30])}</text>')
        elif kind == 'layer':
            layer = layers.LAYERS.get(data.get('kind', ''), layers.LAYERS['custom'])
            radius = w / 2 if w < 40 else 16
            shapes.append(f'<rect x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" rx="{radius:.0f}" '
                          f'fill="{TINTS.get(layer.color, TINTS["gray"])}" stroke="#d1d1d6" stroke-width="2"/>')
            if w > 40:
                shapes.append(f'<text x="{x + 14:.0f}" y="{y + 58:.0f}" font-size="22" font-weight="600" '
                              f'fill="#1d1d1f">{escape(str(data.get("name", ""))[:16])}</text>')
        else:
            fill = '#fff3bf' if kind == 'note' else '#e5e5ea'
            shapes.append(f'<rect x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" rx="12" fill="{fill}"/>')
    return (f'<svg viewBox="{left:.0f} {top:.0f} {width:.0f} {height:.0f}" preserveAspectRatio="xMidYMid meet" '
            f'xmlns="http://www.w3.org/2000/svg" font-family="-apple-system, Inter, Segoe UI, sans-serif">'
            f'{"".join(lines)}{"".join(shapes)}</svg>')
