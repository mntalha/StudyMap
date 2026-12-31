import numpy as np
import pytest

import lab
import layers

torch = pytest.importorskip('torch')
import runner  # noqa: E402  (needs torch)


def job(board: dict, text: str | None = None, codes: dict | None = None) -> dict:
    nodes, edges, _ = lab.graph(board)
    return {'weights': 'random', 'sample': {'text': text} if text else {}, 'edges': edges,
            'nodes': [{'id': node_id, 'kind': node['data']['kind'], 'name': node['data']['name'],
                       'params': lab.params(node), 'code': (codes or {}).get(node_id)}
                      for node_id, node in nodes.items()]}


def numbers_chain() -> dict:
    return layers._chain([('tensor', 'In', {'shape': '(B, 4, 8)'}), ('positional', 'Positions', {}),
                          ('linear', 'Linear', {'out_features': 6}), ('softmax', 'Softmax', {})])


def test_every_line_shows_its_value_and_branches_not_taken_are_left_out():
    result = runner.run(job(numbers_chain()), lambda text: None)
    blocks = result['nodes']
    assert [blocks[node_id]['output']['shape'] for node_id in result['order']] == \
        [[1, 4, 8], [1, 4, 8], [1, 4, 6], [1, 4, 6]]  # the shape checks' (B, 4, 8) …, with B = 1
    lines = blocks['n1']['layers'][0]
    source = blocks['n1']['source'].splitlines()
    by_name = {name: (number, value) for number, record in lines.items() for name, value in record['values']}
    assert source[by_name['pos'][0] - 1].strip().startswith('pos = torch.arange(T)')
    assert by_name['pos'][1]['numbers'].split() == ['[[0]', '[1]', '[2]', '[3]]']  # whole numbers stay whole
    learned = next(n for n, text in enumerate(source, 1) if "pe = w['table']" in text)
    assert learned not in lines  # the learned branch didn't run (type is sine)


def test_random_weights_are_the_same_every_run_so_runs_compare():
    first = runner.run(job(numbers_chain()), lambda text: None)
    again = runner.run(job(numbers_chain()), lambda text: None)
    assert lab.change(first['nodes']['n2']['output'], again['nodes']['n2']['output']) == 0
    changed = job(numbers_chain(), codes={'n1': lab.default_code('positional').replace('10000 **', '100 **')})
    other = runner.run(changed, lambda text: None)
    assert lab.change(first['nodes']['n1']['output'], other['nodes']['n1']['output']) > 0


def test_a_mistake_in_your_code_says_which_line_and_stops_what_comes_after():
    broken = 'def linear(x, w):\n    y = x @ w["W"]\n    out = y + w["nope"]\n    return out\n'
    result = runner.run(job(numbers_chain(), codes={'n2': broken}), lambda text: None)
    assert result['nodes']['n2']['line'] == 3 and 'nope' in result['nodes']['n2']['error']
    assert result['nodes']['n3']['error'] == 'its input did not run'


def test_blocks_with_two_inputs_get_both():
    board = layers._graph([('a', 'tensor', 'A', 0, 0, {'shape': '(1, 3)'}), ('b', 'tensor', 'B', 0, 200, {'shape': '(1, 3)'}),
                           ('sum', 'add', 'Add', 300, 100, {})], [('a', 'sum'), ('b', 'sum')])
    result = runner.run(job(board), lambda text: None)
    assert result['nodes']['sum']['error'] is None and len(result['nodes']['sum']['inputs']) == 2


def test_boards_that_match_a_trained_model_can_use_its_weights():
    assert lab.trained_fit(layers.TEMPLATES['GPT (decoder-only)'])['ok']
    assert lab.trained_fit(layers.TEMPLATES['Vision Transformer (ViT)'])['ok']
    without_norm = layers._chain([('image', 'Image', {}), ('patch_embed', 'Patches', {}), ('cls_token', 'CLS', {}),
                                  ('positional', 'Positions', {}), ('transformer', 'Block', {}),
                                  ('take_cls', 'Take CLS', {}), ('classifier', 'Head', {})])
    fit = lab.trained_fit(without_norm)
    assert not fit['ok'] and fit['after'] == 'n4'  # add a LayerNorm after the Transformer block
    eight_heads = layers._chain([('tokens', 'Text', {}), ('embedding', 'Embed', {}), ('positional', 'Pos', {}),
                                 ('transformer', 'Block', {'heads': 8}), ('layernorm', 'Norm', {}),
                                 ('lm_head', 'Head', {})])
    assert 'heads 12' in lab.trained_fit(eight_heads)['why']
    assert lab.trained_fit(numbers_chain()) is None


def test_a_block_left_out_of_a_run_of_selected_blocks_shows_its_latest_run():
    a = {'name': 'A', 'result': {'nodes': {'text': {}, 'tokens': {}, 'head': {}}}}
    b = {'name': 'B', 'result': {'nodes': {'text': {}, 'tokens': {}}}}  # only the Tokenizer was selected
    assert lab.latest_run([a, b], b, 'tokens') is b
    assert lab.latest_run([a, b], b, 'head') is a
    assert lab.latest_run([a, b], a, 'tokens') is a  # showing Run A: nothing newer
    assert lab.latest_run([a, b], b, 'new') is None and lab.latest_run([], None, 'head') is None


def test_numbers_become_colors_blue_below_zero_orange_above():
    pixels = lab.colors(np.array([[-1.0, 0.0, 1.0, -np.inf]]))[0]
    assert tuple(pixels[0]) == (10, 132, 255) and tuple(pixels[1]) == (255, 255, 255)
    assert tuple(pixels[2]) == (255, 149, 0) and tuple(pixels[3]) == (229, 229, 234)  # -inf: masked


def test_step_by_step_splits_a_transformer_block_at_its_numbered_comments_with_each_steps_values():
    found = lab.steps(lab.default_code('transformer'))
    assert [step['number'] for step in found] == list(range(10))  # its sizes, then 1 … 9
    assert found[1]['title'] == 'normalize each token' and found[9]['title'].startswith('narrow back and add')
    plain = lab.steps(lab.default_code('layernorm'))  # no numbers: a step per line, named by its comment
    assert [step['title'] for step in plain[:2]] == ["each token's average feature", 'and how spread out its features are']
    board = layers._chain([('tensor', 'In', {'shape': '(B, 4, 8)'}),
                           ('transformer', 'Block', {'heads': 2, 'mlp_ratio': 4, 'repeat': 2})])
    block = runner.run(job(board), lambda text: None)['nodes']['n1']
    assert block['error'] is None and len(block['layers']) == 2
    sizes = {name: value['text'] for name, value in lab.step_values(block, 0, found[0])}
    assert sizes == {'B': '1', 'T': '4', 'd': '8', 'h': '2'}
    heads = dict(lab.step_values(block, 1, found[2]))  # 2. queries, keys and values, in the second layer
    assert list(heads) == ['q', 'k', 'v'] and heads['q']['shape'] == [1, 2, 4, 4]  # (B, h, T, d/h), after the split


def test_the_walk_goes_through_each_block_then_its_steps_and_the_drawings_point_at_them():
    board = layers._chain([('tensor', 'In', {'shape': '(B, 4, 8)'}),
                           ('transformer', 'Block', {'heads': 2, 'mlp_ratio': 4, 'repeat': 2, 'causal': 'yes'})])
    record = {'result': runner.run(job(board), lambda text: None)}
    stops = lab.tour_stops(board, record)
    assert stops[0] == ('n0', None) and stops[stops.index(('n1', None)) + 1:] == [('n1', n) for n in range(10)]
    node, block = lab.graph(board)[0]['n1'], record['result']['nodes']['n1']
    found = lab.block_steps(node, record)
    at = lab.inside_steps(node, found, lab.INSIDE_ATTENTION)
    assert found[at['softmax']]['title'].startswith('where each token looks')
    assert found[lab.inside_steps(node, found, lab.INSIDE_FFN)['widen']]['title'].startswith('feed-forward')
    looked = next(value for _, value in lab.step_values(block, 0, found[at['softmax']]) if value['kind'] == 'grid')
    assert len(lab.head_pictures(looked)) == 2  # where each head looked
    assert lab.facts(node, '(B, 4, 8)') == ['×2 layers', '2 heads', 'width 8', 'MLP 32', 'masked']
    linear = {'id': 'l', 'data': {'kind': 'linear', 'name': 'Projector', 'params': {'out_features': 512}}}
    assert lab.facts(linear) == ['→ 512']
    assert lab.facts({**linear, 'data': {**linear['data'], 'name': 'Linear 512'}}) == []  # its name says it
    assert lab.inside_steps({**node, 'data': {**node['data'], 'code': 'def f(x): ...'}}, found, lab.INSIDE_FFN) == {}


def vision_language_board() -> dict:
    return layers._graph([('img', 'image', 'Image', 0, 0, {'height': 32, 'width': 32}),
                          ('patch', 'patch_embed', 'Patches', 300, 0, {'patch': 16, 'dim': 16}),
                          ('text', 'text', 'Text', 0, 300, {}), ('tok', 'tokens', 'Tokenizer', 300, 300, {}),
                          ('emb', 'embedding', 'Embedding', 600, 300, {'dim': 16}),
                          ('join', 'concat', 'Join', 900, 150, {'dim': 1}),
                          ('dec', 'transformer', 'Decoder', 1200, 150, {'heads': 2, 'repeat': 1, 'causal': 'yes'}),
                          ('head', 'lm_head', 'Head', 1500, 150, {}), ('loss', 'cross_entropy', 'Loss', 1800, 150, {})],
                         [('img', 'patch'), ('patch', 'join'), ('text', 'tok'), ('tok', 'emb'), ('emb', 'join'),
                          ('join', 'dec'), ('dec', 'head'), ('head', 'loss')])


def test_image_tokens_are_left_out_of_the_loss_and_backward_gives_every_block_its_gradient(tmp_path):
    from PIL import Image
    photo = tmp_path / 'photo.png'
    Image.new('RGB', (32, 32), 'red').save(photo)
    board = vision_language_board()
    job_ = job(board, 'pick the red cup')
    job_['sample']['image'] = str(photo)
    result = runner.run(job_, lambda text: None)
    assert result['backward']['error'] is None and result['backward']['loss'] > 0
    loss = result['nodes']['loss']
    labels = [value for line in loss['layers'][0].values() for name, value in line['values'] if name == 'labels'][-1]
    assert labels['ids'][:4] == [-100] * 4  # the 4 image tokens (32×32, 16×16 patches) have no answer
    assert labels['pieces'][4:7] == [' the', ' red', ' cup'] and labels['ids'][-1] == -100
    assert all('grad' in result['nodes'][node_id] for node_id in ('patch', 'emb', 'join', 'dec', 'head'))
    assert set(result['nodes']['dec']['weight_grads'][0]) >= {'qkv', 'fc'}
    inside = [name for line in result['nodes']['dec']['layers'][0].values() for name, _ in line.get('grads', [])]
    assert {'att', 'y'} <= set(inside)  # each line's value has its gradient too


def test_detection_matches_queries_to_objects_and_goes_backward(tmp_path):
    from PIL import Image
    photo = tmp_path / 'photo.png'
    Image.new('RGB', (64, 64), 'white').save(photo)
    board = layers._graph([('img', 'image', 'Image', 0, 0, {'height': 64, 'width': 64}),
                           ('patch', 'patch_embed', 'Patches', 300, 0, {'patch': 16, 'dim': 16}),
                           ('q', 'det_tokens', 'Queries', 600, 0, {'count': 3}),
                           ('enc', 'transformer', 'Encoder', 900, 0, {'heads': 2, 'repeat': 1, 'causal': 'no'}),
                           ('take', 'take_last', 'Take', 1200, 0, {'count': 3}),
                           ('cls', 'linear', 'Classes', 1500, -100, {'out_features': 3}),
                           ('box', 'linear', 'Boxes', 1500, 100, {'out_features': 4}),
                           ('sig', 'sigmoid', 'Sigmoid', 1800, 100, {}),
                           ('loss', 'detection_loss', 'Loss', 2100, 0, {'targets': '0: 0.3 0.3 0.2 0.2; 1: 0.7 0.7 0.3 0.3'})],
                          [('img', 'patch'), ('patch', 'q'), ('q', 'enc'), ('enc', 'take'), ('take', 'cls'),
                           ('take', 'box'), ('box', 'sig'), ('cls', 'loss'), ('sig', 'loss')])
    assert not any(node['error'] for node in layers.check(board)['nodes'].values())
    job_ = job(board)
    job_['sample']['image'] = str(photo)
    result = runner.run(job_, lambda text: None)
    loss = result['nodes']['loss']
    assert loss['error'] is None and result['backward']['loss'] > 0
    matched = [value for line in loss['layers'][0].values() for name, value in line['values'] if name == 'matched'][0]
    assert len(set(matched['numbers'].strip('[]').split())) == 2  # two objects, two different queries
    assert 'grad' in result['nodes']['q']


def test_a_blocks_own_page_knows_its_block_on_the_board_above(tmp_path, monkeypatch):
    import storage
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    topic = storage.create_topic('Transformer', [])
    storage.write_board(topic, layers._chain([('text', 'Text', {}), ('tokens', 'Tokenizer', {})]))
    storage.ensure_part(f'{topic}/tokenizer', 'Tokenizer')
    assert lab.block_of(f'{topic}/tokenizer') == 'n1'
    assert lab.block_of(topic) is None and lab.block_of(f'{topic}/notes') is None


def test_block_code_from_another_computer_runs_only_once_trusted(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, 'TRUSTED', tmp_path / 'trusted_code.json')
    board = layers._chain([('tensor', 'In', {'shape': '(B, 4)'}), ('custom', 'Mine', {}), ('custom', 'Synced', {}),
                           ('linear', 'Linear', {})])
    nodes = lab.graph(board)[0]
    nodes['n1']['data']['code'] = 'def custom(x):\n    return x * 2\n'
    nodes['n2']['data']['code'] = 'def custom(x):\n    import os\n    return x\n'  # came with the topics
    nodes['n3']['data']['code'] = ''  # the built-in code of its kind: part of StudyMap
    lab.trust([nodes['n1']['data']['code']])  # written on this computer
    assert lab.untrusted(nodes) == {'n2': nodes['n2']['data']['code']}
    assert lab.untrusted(nodes, only={'n0', 'n1'}) == {}  # running only the blocks before it
    lab.trust(['def custom(x):\r\n    import os\r\n    return x'])  # the same code, with Windows line ends
    assert lab.untrusted(nodes) == {}
    nodes['n2']['data']['code'] += '    # changed on the other computer\n'
    assert list(lab.untrusted(nodes)) == ['n2']  # changed code asks again
