import layers


def chain(*steps: tuple[str, dict]) -> dict:
    """Layers in a row, each connected to the next: chain(('image', {}), ('conv2d', {'out_channels': 8}))"""
    return layers._chain([(kind, kind, params) for kind, params in steps])


def shapes(board: dict) -> list[str]:
    status = layers.check(board)
    return [status['nodes'][node['id']]['shape'] for node in board['nodes']]


def test_shapes_flow_through_a_small_cnn():
    board = chain(('image', {'height': 32, 'width': 32}), ('conv2d', {'out_channels': 16}), ('maxpool', {}),
                  ('global_pool', {}), ('classifier', {'classes': 10}))
    assert shapes(board) == ['(B, 3, 32, 32)', '(B, 16, 32, 32)', '(B, 16, 16, 16)', '(B, 16)', '(B, 10)']
    assert {edge['state'] for edge in layers.check(board)['edges'].values()} == {'ok'}


def test_text_goes_into_the_tokenizer_and_only_text_does():
    assert shapes(chain(('text', {}), ('tokens', {}), ('embedding', {'dim': 8}))) == ['text', '(B, T)', '(B, T, 8)']
    assert shapes(chain(('tokens', {}),)) == ['(B, T)']  # a tokenizer alone still takes the sample's sentence
    wrong = layers.check(chain(('image', {}), ('tokens', {})))['nodes']['n1']
    assert 'connect a Text block' in wrong['error']


def test_the_detection_loss_needs_class_scores_then_boxes():
    def board(first: str, second: str) -> dict:
        return layers._graph([('a', 'tensor', 'A', 0, 0, {'shape': first}), ('b', 'tensor', 'B', 0, 200, {'shape': second}),
                              ('loss', 'detection_loss', 'Loss', 300, 100, {})], [('a', 'loss'), ('b', 'loss')])
    assert layers.check(board('(B, 3, 3)', '(B, 3, 4)'))['nodes']['loss']['shape'] == 'scalar'
    assert 'connect the class scores first' in layers.check(board('(B, 3, 4)', '(B, 3, 3)'))['nodes']['loss']['error']
    assert '3 queries have scores but 2 have boxes' in layers.check(board('(B, 3, 3)', '(B, 2, 4)'))['nodes']['loss']['error']


def test_a_mismatch_is_a_red_connection_with_the_reason():
    cases = [
        (chain(('image', {}), ('patch_embed', {'patch': 15})), 'can’t be cut into 15×15 patches'),
        (chain(('tensor', {'shape': '(B, T, 768)'}), ('mha', {'heads': 10})), 'split evenly into 10 heads'),
        (chain(('tensor', {'shape': '(B, 512)'}), ('linear', {'in_features': 768})), 'in_features is 768, but the input has 512'),
        (chain(('tensor', {'shape': '(B, 197, 768)'}), ('classifier', {})), 'Mean over tokens'),
        (chain(('tensor', {'shape': '(B, 768)'}), ('conv2d', {})), 'expects an image shaped (B, C, H, W)'),
    ]
    for board, reason in cases:
        status = layers.check(board)
        assert reason in status['nodes']['n1']['error']
        assert status['edges']['e0']['state'] == 'bad'


def test_add_needs_equal_shapes():
    def joined(second_shape: str) -> dict:
        return layers._graph([('a', 'tensor', 'A', 0, 0, {'shape': '(B, T, 768)'}),
                              ('b', 'tensor', 'B', 0, 200, {'shape': second_shape}),
                              ('add', 'add', 'Add', 300, 100, {})], [('a', 'add'), ('b', 'add')])
    assert layers.check(joined('(B, T, 768)'))['nodes']['add'] == {'shape': '(B, T, 768)', 'error': '', 'warning': '',
                                                                   'inputs': ['(B, T, 768)', '(B, T, 768)']}
    assert 'can only add equal shapes' in layers.check(joined('(B, T, 512)'))['nodes']['add']['error']


def test_missing_inputs_loops_and_softmax_before_the_loss_are_flagged():
    lonely = chain(('linear', {}))
    assert layers.check(lonely)['nodes']['n0']['warning'] == 'connect an input on the left'
    loop = layers._graph([('a', 'relu', 'A', 0, 0, {}), ('b', 'relu', 'B', 200, 0, {})], [('a', 'b'), ('b', 'a')])
    assert layers.check(loop)['nodes']['a']['error'] == 'is part of a loop'
    assert {edge['state'] for edge in layers.check(loop)['edges'].values()} == {'unknown'}
    softmax_first = chain(('tensor', {'shape': '(B, 10)'}), ('softmax', {}), ('cross_entropy', {}))
    status = layers.check(softmax_first)
    assert status['edges']['e1']['state'] == 'warn'
    assert 'raw scores' in status['nodes']['n2']['warning']


def test_ready_made_models_fit():
    for name, board in layers.TEMPLATES.items():
        status = layers.check(board)
        assert not any(info['error'] for info in status['nodes'].values()), name
        if name != 'CNN stage':  # a piece to connect after something else
            assert {edge['state'] for edge in status['edges'].values()} == {'ok'}, name
    assert shapes(layers.TEMPLATES['Vision Transformer (ViT)'])[-3:] == ['(B, 197, 768)', '(B, 768)', '(B, 1000)']


def test_block_types_are_guessed_from_names():
    guesses = {name: layers.guess_kind(name) for name in
               ['Tokenization', 'Patch embedding', 'Multi-head attention', 'Feed-forward', 'LM head', 'Something new']}
    assert guesses == {'Tokenization': 'tokens', 'Patch embedding': 'patch_embed', 'Multi-head attention': 'mha',
                       'Feed-forward': 'ffn', 'LM head': 'lm_head', 'Something new': 'custom'}


def test_saved_parts_come_first_in_the_library():
    group = {'nodes': [{'id': 'f', 'type': 'frame'}, {'id': 'a', 'type': 'layer'}], 'edges': []}
    items = layers.library([{'caption': 'My attention', 'kind': 'mha', 'params': {'heads': 8}},
                            {'caption': 'Encoder', 'template': group},
                            {'caption': 'Unknown kind', 'kind': 'nope'}])
    assert [item['id'] for item in items[:2]] == ['mine:My attention', 'mine:Encoder']
    assert items[0]['params'] == {'dim': 'auto', 'heads': 8, 'causal': 'auto'}
    assert items[1]['template'] == group
    assert not any(item['id'] == 'mine:Unknown kind' for item in items)
