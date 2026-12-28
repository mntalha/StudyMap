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


def test_numbers_become_colors_blue_below_zero_orange_above():
    pixels = lab.colors(np.array([[-1.0, 0.0, 1.0, -np.inf]]))[0]
    assert tuple(pixels[0]) == (10, 132, 255) and tuple(pixels[1]) == (255, 255, 255)
    assert tuple(pixels[2]) == (255, 149, 0) and tuple(pixels[3]) == (229, 229, 234)  # -inf: masked
