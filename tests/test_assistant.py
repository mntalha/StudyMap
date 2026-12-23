import pytest

import ai
import layers
import storage
from assistant import PartAccess, ToolError, clean_svg
from board import find


def test_the_sign_in_code_is_read_from_copilot_cli():
    line = 'To authenticate, visit https://github.com/login/device and enter code 5396-18ED\n'
    assert ai.device_code(line) == ('https://github.com/login/device', '5396-18ED')
    assert ai.device_code('Waiting for authorization...') is None


@pytest.fixture
def access(tmp_path, monkeypatch):
    """The AI's access to a topic “Transformer” with the board Tokens -> Embedding -> LM head."""
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    storage.create_topic('Transformer', [])
    storage.write_board('transformer', layers._chain([('tokens', 'Tokens', {}), ('embedding', 'Embedding', {}),
                                                      ('lm_head', 'LM head', {})]))
    changes, lines = [], []
    part = PartAccess('transformer', lambda path, what, ids: changes.append((path, what)),
                      lambda icon, text: lines.append(text))
    part.seen_changes, part.seen_lines = changes, lines
    return part


def test_blocks_are_found_by_name_or_id_and_deeper_with_slashes(access):
    assert access.resolve('') == ('transformer', 'Transformer')
    assert access.resolve('embedding') == ('transformer/embedding', 'Embedding')
    assert access.resolve('n1') == ('transformer/embedding', 'Embedding')
    with pytest.raises(ToolError):
        access.resolve('Decoder')
    access.add_blocks([{'kind': 'linear', 'name': 'Up'}], part='Embedding')  # builds the block's own board
    assert access.resolve('Embedding/Up') == ('transformer/embedding/up', 'Up')


def test_everything_from_one_request_is_undone_together(access):
    board_before = storage.read_board('transformer')
    added = access.add_blocks([{'kind': 'layernorm'}], after='n1', before='n2')
    assert 'Problems on this board: none' in added
    access.write_notes('# Embedding\nTurns token ids into vectors.')
    access.write_notes('A note for the inside.', part='Embedding')
    access.visual('Attention map', '<div id="map">hi</div>')
    board = storage.read_board('transformer')
    assert len(board['nodes']) == 5 and storage.read_notes('transformer').startswith('# Embedding')
    [figure] = storage.files('transformer')
    assert figure.name == 'attention-map.html' and figure.read_text().startswith('<!doctype html>')
    assert ('transformer', 'board') in access.seen_changes and ('transformer', 'files') in access.seen_changes

    access.undo()
    assert storage.read_board('transformer') == board_before
    assert storage.read_notes('transformer') == ''
    assert storage.files('transformer') == []
    assert not storage.exists('transformer/embedding')  # the part made for the notes is gone again
    assert not access.changed


def test_a_figure_can_be_improved_in_place_and_undo_brings_the_old_one_back(access):
    access.visual('Attention map', '<p>first</p>')
    access.begin()
    access.visual('Attention map', '<p>second</p>', replace_file='attention-map.html')
    [figure] = storage.files('transformer')
    assert 'second' in figure.read_text()
    figures = [node for node in storage.read_board('transformer')['nodes'] if node['type'] == 'html']
    assert len(figures) == 1 and '?v=' in figures[0]['data']['url']  # the board shows the new version
    access.undo()
    assert 'first' in figure.read_text()


def test_a_figure_is_changed_by_its_exact_text_and_undo_puts_it_back(access):
    access.visual('Attention map', '<p>Query</p><p>Key</p><p>Key</p>')
    access.begin()
    with pytest.raises(ToolError):
        access.edit_file('attention-map.html', '<p>Key</p>', '<p>K</p>')  # it is there twice: which one?
    assert access.find_in_file('attention-map.html', 'query').startswith('1 place(s)')
    access.edit_file('attention-map.html', '<p>Query</p>', '<p>Q</p>')
    access.edit_file('attention-map.html', '<p>Q</p>', '<p>Queries</p>')
    [figure] = storage.files('transformer')
    assert '<p>Queries</p>' in figure.read_text()
    access.undo()
    assert '<p>Query</p><p>Key</p>' in figure.read_text()


def test_drawings_keep_only_what_is_safe_to_show(access):
    reply = access.drawing('Attention flow', (
        '<svg viewBox="0 0 400 200" onload="alert(1)"><script>alert(1)</script>'
        '<style>@import url(http://evil.example/x.css)</style><defs><linearGradient id="g"/></defs>'
        '<rect fill="url(#g)" width="10" height="10"/><circle fill="url(http://evil.example/x)" r="5"/>'
        '<use href="#g"/><use href="http://evil.example/x.svg#a"/><image href="http://evil.example/x.png"/>'
        '<a href="javascript:alert(1)"><text>hi</text></a></svg>'))
    assert '![Attention flow](files/attention-flow.svg)' in reply
    [drawing] = storage.files('transformer')
    svg = drawing.read_text()
    for bad in ('onload', 'script', '@import', 'evil', '<image', '<a '):
        assert bad not in svg
    assert 'fill="url(#g)"' in svg and 'href="#g"' in svg
    assert 'xmlns="http://www.w3.org/2000/svg"' in svg and 'width="400" height="200"' in svg  # shown full size
    with pytest.raises(ToolError):
        clean_svg('<div>not a drawing</div>')
    access.undo()
    assert storage.files('transformer') == []


def test_renaming_a_block_renames_its_part_and_undo_renames_it_back(access):
    storage.ensure_part('transformer/embedding', 'Embedding')
    storage.write_notes('transformer/embedding', 'My notes')
    access.change('n1', name='Token embedding', params={'dim': '512'})
    node = find(storage.read_board('transformer'), 'n1')
    assert node['data']['name'] == 'Token embedding' and node['data']['params']['dim'] == 512
    assert storage.read_notes('transformer/token-embedding') == 'My notes'
    access.undo()
    assert find(storage.read_board('transformer'), 'n1')['data']['name'] == 'Embedding'
    assert storage.read_notes('transformer/embedding') == 'My notes'
    assert storage.title('transformer/embedding') == 'Embedding'


def test_mistakes_are_explained_and_change_nothing(access):
    board_before = storage.read_board('transformer')
    with pytest.raises(ToolError):
        access.remove(['missing'])
    with pytest.raises(ValueError):
        access.link('n0', 'n0')
    with pytest.raises(ToolError):
        access.visual('Plain', 'no html here')
    with pytest.raises(ToolError):
        access.read_file('nothing.py')
    assert storage.read_board('transformer') == board_before
