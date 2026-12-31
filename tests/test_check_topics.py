"""The topics check (check_topics.py), on a good topic and on broken ones."""
import json

from check_topics import own_code, problems


def test_good_topics_pass_and_broken_ones_are_named(tmp_path):
    topic = tmp_path / 'vit'
    topic.mkdir()
    (topic / 'part.json').write_text('{"title": "ViT"}', encoding='utf-8')
    board = {'nodes': [{'id': 'a'}, {'id': 'b'}], 'edges': [{'id': 'e1', 'source': 'a', 'target': 'b'}]}
    (topic / 'board.json').write_text(json.dumps(board), encoding='utf-8')
    (tmp_path / '.history').mkdir()
    (tmp_path / '.history' / 'board.json').write_text('{ half a file')  # stays on this computer: not checked
    assert problems(tmp_path) == []
    board['nodes'].append({'id': 'a'})
    board['edges'].append({'id': 'e2', 'source': 'a', 'target': 'gone'})
    (topic / 'board.json').write_text(json.dumps(board), encoding='utf-8')
    (topic / 'notes.md').write_bytes(b'\xff\xfe broken')
    (tmp_path / 'detr').mkdir()
    found = problems(tmp_path)
    assert 'vit/board.json: items share an id: a' in found
    assert 'vit/board.json: connections to items that are not there: e2' in found
    assert 'vit/notes.md: not UTF-8 text' in found and 'detr: a topic folder without part.json' in found


def test_boards_with_their_own_code_are_pointed_out(tmp_path):
    (tmp_path / 'vla').mkdir()
    board = {'nodes': [{'id': 'a', 'data': {'name': 'Flow-matching loss', 'code': 'def custom(x): ...'}},
                       {'id': 'b', 'data': {'name': 'Linear', 'code': ''}}], 'edges': []}
    (tmp_path / 'vla' / 'board.json').write_text(json.dumps(board), encoding='utf-8')
    assert own_code(tmp_path) == ['vla/board.json: own code in Flow-matching loss']
