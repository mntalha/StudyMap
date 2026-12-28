import pytest

import layers
from board import (SIZES, STEP, add_chain, add_note, clean_board, connect, find, logic, preview_svg, remove,
                   summary)


def layer(node_id: str, name: str, x: int = 0, **extra) -> dict:
    return {'id': node_id, 'type': 'layer', 'position': {'x': x, 'y': 0},
            'data': {'kind': 'linear', 'name': name, 'params': {}}, **extra}


def gpt() -> dict:
    """n0 Tokens -> n1 Embedding -> n2 LM head, one row."""
    return layers._chain([('tokens', 'Tokens', {}), ('embedding', 'Embedding', {}), ('lm_head', 'LM head', {})])


def links(board: dict) -> list[tuple[str, str]]:
    return sorted((edge['source'], edge['target']) for edge in board['edges'])


def x_of(board: dict, node_id: str) -> float:
    return find(board, node_id)['position']['x']


def test_only_board_things_are_saved():
    raw = {
        'nodes': [
            layer('a', 'Linear', selected=True, dimensions={'width': 200}),
            layer('b', 'Inside', parentNode='gone'),
            {'id': 'x', 'type': 'script', 'position': {}, 'data': {}},
            {'id': 'img', 'type': 'image', 'position': {'x': 0, 'y': 0}, 'data': {'url': 'javascript:alert(1)'}},
            {'id': 'ok', 'type': 'image', 'position': {'x': 0, 'y': 0}, 'data': {'url': '/files/t/fig.png'}},
        ],
        'edges': [{'id': 'e1', 'source': 'a', 'target': 'b', 'animated': True},
                  {'id': 'e2', 'source': 'a', 'target': 'img'}],
        'viewport': {'x': 0, 'y': 0, 'zoom': 1},
    }
    board = clean_board(raw)
    assert [node['id'] for node in board['nodes']] == ['a', 'b', 'ok']
    assert set(board['nodes'][0]) == {'id', 'type', 'position', 'data'}
    assert 'parentNode' not in board['nodes'][1]  # its frame is gone
    assert board['edges'] == [{'id': 'e1', 'source': 'a', 'target': 'b'}]
    assert set(board) == {'nodes', 'edges'}
    assert clean_board({'nodes': 'nope'}) is None
    assert clean_board(None) is None


def test_two_items_with_one_id_get_their_own():
    raw = {'nodes': [layer('ppo', 'PPO loss'), {'id': 'ppo', 'type': 'note', 'position': {'x': 0, 'y': 0},
                                                 'data': {'text': 'PPO in one line'}}, layer('ppo-2', 'Other')],
           'edges': [{'id': 'e1', 'source': 'ppo-2', 'target': 'ppo'}]}
    board = clean_board(raw)
    assert [node['id'] for node in board['nodes']] == ['ppo', 'ppo-3', 'ppo-2']
    assert board['edges'][0]['target'] == 'ppo'  # the connection stays on the first


def test_moving_a_block_needs_no_new_check_but_renaming_does():
    board = {'nodes': [layer('a', 'Linear')], 'edges': []}
    moved = {'nodes': [layer('a', 'Linear', x=500)], 'edges': []}
    renamed = {'nodes': [layer('a', 'Projection')], 'edges': []}
    assert logic(board) == logic(moved)
    assert logic(board) != logic(renamed)


def test_preview_draws_blocks_and_keeps_names_as_text():
    board = {'nodes': [layer('a', '<script>x</script>'), layer('b', 'Next', x=300)],
             'edges': [{'id': 'e', 'source': 'a', 'target': 'b'}]}
    svg = preview_svg(board)
    assert svg.startswith('<svg') and svg.count('<rect') == 2 and '<path' in svg
    assert '<script>' not in svg and '&lt;script&gt;' in svg
    assert preview_svg({'nodes': [], 'edges': []}) == ''


def test_blocks_added_between_two_blocks_are_wired_in_and_get_room():
    board = gpt()
    first, second = add_chain(board, [{'kind': 'layernorm', 'name': 'Norm'}, {'kind': 'dropout', 'params': {'p': '0.2'}}],
                              after='n1', before='n2')
    assert links(board) == sorted([('n0', 'n1'), ('n1', first), (first, second), (second, 'n2')])
    assert x_of(board, 'n1') < x_of(board, first) < x_of(board, second) < x_of(board, 'n2')
    assert x_of(board, 'n2') == 2 * STEP + 2 * STEP  # moved right by two blocks
    assert x_of(board, 'n0') == 0  # what comes before stays
    assert find(board, second)['data'] == {'kind': 'dropout', 'name': 'Dropout', 'params': {'p': 0.2}}
    assert not any(info['error'] for info in layers.check(board)['nodes'].values())


def test_blocks_added_after_a_block_continue_its_flow_or_branch_off_below():
    board = gpt()
    [new] = add_chain(board, [{'kind': 'gelu'}], after='n1')
    assert links(board) == sorted([('n0', 'n1'), ('n1', new), (new, 'n2')])
    board = gpt()
    [new] = add_chain(board, [{'kind': 'gelu'}], after='n1', branch=True)
    assert links(board) == sorted([('n0', 'n1'), ('n1', 'n2'), ('n1', new)])
    assert find(board, new)['position']['y'] >= SIZES['layer'][1]  # a row of its own
    assert x_of(board, 'n2') == 2 * STEP  # nothing had to move
    with pytest.raises(ValueError):
        add_chain(board, [{'kind': 'gelu'}], after='missing')


def test_a_removed_block_leaves_no_gap():
    board = gpt()
    assert remove(board, ['n1', 'missing']) == ['n1']
    assert links(board) == [('n0', 'n2')]
    assert x_of(board, 'n2') == STEP


def test_only_blocks_can_be_connected():
    board = gpt()
    note = add_note(board, '**Why** $QK^T$?', near='n1')
    with pytest.raises(ValueError):
        connect(board, 'n0', note)
    with pytest.raises(ValueError):
        connect(board, 'n0', 'n0')
    assert connect(board, 'n0', 'n1') is False  # already connected
    assert connect(board, 'n0', 'n2') is True


def test_a_new_note_goes_under_its_block_and_grows_with_its_text():
    board = gpt()
    node = find(board, add_note(board, '**Why** it works', near='n1'))
    assert node['position']['x'] == STEP and node['position']['y'] >= SIZES['layer'][1]
    assert 'height' not in node['style']
    assert '<strong>Why</strong>' in node['data']['html']


def test_the_summary_tells_the_ai_ids_shapes_and_problems():
    board = gpt()
    board['nodes'][2]['data']['params'] = {'dim': 512}  # the LM head expects 512, but gets 768
    text = summary(board)
    assert 'n1 "Embedding" [embedding vocab=50257 dim=768] (B, T) -> (B, T, 768)' in text
    assert 'n2 "LM head"' in text and 'PROBLEM:' in text
    assert 'Connections: n0->n1, n1->n2' in text
