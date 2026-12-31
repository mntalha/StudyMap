import json

import pytest
from rmscene import scene_items as si

import remarkable
import storage


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A folder laid out like the tablet's (and the reMarkable app's copy), next to an empty notes folder."""
    monkeypatch.setattr(storage, 'DATA', tmp_path / 'notes')
    storage.DATA.mkdir()
    (tmp_path / 'xochitl').mkdir()
    return tmp_path / 'xochitl'


def add(root, item, name, kind='CollectionType', parent='', pages=None, file_type='notebook', modified=0):
    (root / f'{item}.metadata').write_text(json.dumps({'visibleName': name, 'type': kind, 'parent': parent,
                                                       'lastModified': str(modified)}))
    if pages is not None:
        (root / f'{item}.content').write_text(json.dumps({'fileType': file_type, 'cPages': {'pages': [
            {'id': page, 'idx': {'value': f'b{n:02}'}} for n, page in enumerate(pages)]}}))


def test_pages_come_in_the_tablets_order_without_deleted_ones(root):
    (root / 'doc.content').write_text(json.dumps({'cPages': {'pages': [
        {'id': 'third', 'idx': {'value': 'bc'}},
        {'id': 'first', 'idx': {'value': 'ba'}},
        {'id': 'torn-out', 'idx': {'value': 'bb'}, 'deleted': {'value': 1}},
        {'id': 'second', 'idx': {'value': 'bbn'}}]}}))
    assert remarkable.page_ids(root, 'doc') == ['first', 'second', 'third']
    (root / 'old.content').write_text(json.dumps({'pages': ['a', 'b']}))  # older tablet software
    assert remarkable.page_ids(root, 'old') == ['a', 'b']


def test_notebooks_are_listed_newest_first_with_their_folders(root):
    add(root, 'study', 'Study')
    add(root, 'ml', 'ML', parent='study')
    add(root, 'violin', 'Violin', 'DocumentType', pages=['p1'], modified=1_000)
    add(root, 'vit', 'ViT notes', 'DocumentType', parent='ml', pages=['p1', 'p2'], modified=2_000)
    add(root, 'paper', 'A paper', 'DocumentType', pages=['p1'], file_type='pdf')
    add(root, 'old', 'Thrown away', 'DocumentType', parent='trash', pages=['p1'])
    assert [(book['name'], book['folder'], book['pages']) for book in remarkable.notebooks(root)] == [
        ('ViT notes', 'Study › ML', 2), ('Violin', '', 1)]


def test_a_kept_notebook_follows_the_tablet(root):
    path = storage.create_topic('Violin', [])
    add(root, 'violin', 'Violin', 'DocumentType', pages=['p1', 'p2'])
    (root / 'violin').mkdir()
    remarkable.link(path, {'id': 'violin', 'name': 'Violin'})
    assert remarkable.sync_all(root) == [path]
    assert [page['id'] for page in remarkable.pages(path)] == ['p1', 'p2']
    assert remarkable.page_file(path, 'p1').read_text().startswith('<svg')
    assert remarkable.page_file(path, 'p1', '.png').exists()
    assert remarkable.sync_all(root) == []  # nothing new

    (root / 'violin' / 'p1.rm').write_bytes(b'half saved')  # the tablet is saving it right now
    assert not remarkable.sync(path, root)
    assert remarkable.page_file(path, 'p1').exists()  # the last good picture stays

    add(root, 'violin', 'Violin', 'DocumentType', pages=['p1'])  # page 2 was deleted on the tablet
    assert remarkable.sync(path, root)
    assert [page['id'] for page in remarkable.pages(path)] == ['p1']
    assert not remarkable.page_file(path, 'p2').exists()

    remarkable.unlink(path)
    assert storage.parts_with('handwriting') == [] and remarkable.pages(path) == []


def test_crafted_pages_that_came_with_synced_topics_are_ignored(root):
    path = storage.create_topic('Violin', [])
    folder = storage.part_dir(path) / 'handwriting'
    folder.mkdir()
    (folder / 'pages.json').write_text(json.dumps({'doc': 'violin', 'pages': [
        {'id': 'p1', 'n': 1, 'stamp': 1.0, 'updated': 1.0},
        {'id': 'x" onerror="alert(1)//', 'n': 2, 'stamp': 1.0, 'updated': 1.0},  # would be pasted into the page
        {'id': 'p3', 'n': 3, 'stamp': '1" onload="x', 'updated': 1.0}]}))
    assert [page['id'] for page in remarkable.pages(path)] == ['p1']
    storage.set_info(path, handwriting={'doc': '../../elsewhere', 'name': 'Violin'})  # would name files outside
    assert remarkable.linked(path) is None and remarkable.sync(path, root) is False


def test_the_page_written_on_last_is_shown_live(root):
    add(root, 'old', 'Old notes', 'DocumentType', pages=['p1'], modified=1_000)
    add(root, 'violin', 'Violin', 'DocumentType', pages=['p1', 'p2', 'p3'], modified=2_000)
    add(root, 'paper', 'A paper', 'DocumentType', pages=['p1'], file_type='pdf', modified=9_000)  # not handwriting
    content = json.loads((root / 'violin.content').read_text())
    content['cPages']['pages'][0]['modifed'] = '1200'  # the tablet's spelling
    content['cPages']['pages'][1]['modifed'] = '1500'
    (root / 'violin.content').write_text(json.dumps(content))
    page = remarkable.latest(root)
    assert (page['name'], page['page'], page['n'], page['pages'], page['changed']) == ('Violin', 'p2', 2, 3, 1.5)
    assert page['empty']  # nothing written on it yet
    assert remarkable.latest(root / 'nothing here') == {}


def test_a_page_is_drawn_as_on_the_tablet():
    def line(tool, color, *points):
        return si.Line(color=si.PenColor[color], tool=si.Pen[tool], thickness_scale=1.0, starting_length=0.0,
                       points=[si.Point(x=x, y=y, speed=0, direction=0, width=16, pressure=100) for x, y in points])

    pen = line('FINELINER_2', 'BLUE', (0, 100), (50, 120))
    marker = line('HIGHLIGHTER_2', 'YELLOW', (-100, 2500), (100, 2500))  # written below the paper
    svg = remarkable.page_svg([pen, marker], (1620, 2160))
    assert 'viewBox="0 0 1620 2560"' in svg  # the page grew to fit it
    assert 'M810.0 100.0L860.0 120.0' in svg  # x = 0 is the middle of the page
    assert 'stroke="#1f6fe5"' in svg and 'stroke-opacity="0.35"' in svg  # blue ink; the highlighter is see-through
