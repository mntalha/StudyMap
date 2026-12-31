import pytest

import storage


@pytest.fixture(autouse=True)
def data_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    monkeypatch.setattr(storage, 'TOPICS', tmp_path / 'no-topics')  # never the real topics folder


def test_part_paths_cannot_leave_the_data_folder():
    for bad in ['', '../x', 'a/../../b', 'A', 'a/b\\c', 'a/.hidden']:
        with pytest.raises(ValueError):
            storage.part_dir(bad)
    assert storage.part_dir('transformer/tokens') == storage.DATA / 'transformer' / 'parts' / 'tokens'


def test_uploads_get_safe_unique_names():
    storage.create_topic('Transformer', [])
    first = storage.new_file_path('transformer', '../../evil.py')
    first.write_text('x')
    second = storage.new_file_path('transformer', 'C:\\Users\\me\\evil.py')
    assert (first.name, second.name) == ('evil.py', 'evil-2.py')
    assert first.parent == storage.part_dir('transformer') / 'files'
    assert storage.safe_filename('con.txt') == 'file.txt'


def test_files_are_only_served_from_inside_the_part():
    storage.create_topic('Transformer', [])
    (storage.DATA / 'secret.txt').write_text('x')
    assert storage.file_path('transformer', '../../secret.txt') is None


def test_numbered_topics_come_in_their_order_then_the_others():
    for name in ('10 · DeepSeek', 'Scratch', '2 · Transformer', '1 · How AI Models Work'):
        storage.create_topic(name, [])
    assert [topic['title'] for topic in storage.topics()] == \
        ['1 · How AI Models Work', '2 · Transformer', '10 · DeepSeek', 'Scratch']


def test_dragging_a_topic_numbers_them_in_the_new_order_and_keeps_their_dates():
    for name in ('1 · How AI Models Work', '2 · Transformer', '3 · DeepSeek', 'Scratch'):
        storage.create_topic(name, [])
    changed = {topic['path']: topic['changed'] for topic in storage.topics()}
    path = {topic['title']: topic['path'] for topic in storage.topics()}
    storage.order_topics([path['3 · DeepSeek'], path['1 · How AI Models Work'], 'gone'])  # DeepSeek to the front
    topics = storage.topics()
    assert [topic['title'] for topic in topics] == \
        ['1 · DeepSeek', '2 · How AI Models Work', '3 · Transformer', '4 · Scratch']
    assert all(topic['changed'] == changed[topic['path']] for topic in topics)


def test_old_versions_and_removed_things_are_kept():
    slug = storage.create_topic('Transformer', ['Tokenization'])
    for version in ('v1', 'v2', 'v3'):  # quick saves in the same second must not overwrite each other
        storage.write_notes(slug, version)
    assert sorted(file.read_text() for file in (storage.DATA / '.history').rglob('notes-*.md')) == ['v1', 'v2']
    for content in ('photo 1', 'photo 2'):  # phones name every photo image.jpg
        file = storage.new_file_path(slug, 'image.jpg')
        file.write_text(content)
        storage.trash(file)
    assert sorted(file.read_text() for file in (storage.DATA / '.trash').rglob('image*.jpg')) == ['photo 1', 'photo 2']
    storage.ensure_part(f'{slug}/tokenization', 'Tokenization')
    storage.trash(storage.part_dir(f'{slug}/tokenization'))
    assert not storage.exists(f'{slug}/tokenization')


def test_children_are_board_names_then_parts_no_longer_on_it():
    slug = storage.create_topic('Transformer', ['Tokenization', 'Embedding'])
    board = storage.read_board(slug)
    board['nodes'].append({'id': 'f', 'type': 'frame', 'position': {'x': 900, 'y': 0}, 'data': {'name': 'Encoder'}})
    board['nodes'].append({'id': 'n', 'type': 'note', 'position': {'x': 0, 'y': 300}, 'data': {'text': 'not a part'}})
    storage.write_board(slug, board)
    storage.ensure_part(f'{slug}/old', 'Old part')
    kids = [(kid['title'], kid['on_map']) for kid in storage.children(slug)]
    assert kids == [('Tokenization', True), ('Embedding', True), ('Encoder', True), ('Old part', False)]
    assert storage.title(f'{slug}/encoder') == 'Encoder'


def test_contents_tells_what_a_part_holds():
    slug = storage.create_topic('Transformer', ['Tokenization'])
    part = f'{slug}/tokenization'
    assert storage.contents(part) == set()
    storage.ensure_part(part, 'Tokenization')
    storage.write_notes(part, 'BPE merges frequent pairs.')
    storage.new_file_path(part, 'bpe.py').write_text('merges = {}')
    storage.write_board(part, {'nodes': [{'id': 'a', 'type': 'note'}], 'edges': []})
    assert storage.contents(part) == {'notes', 'code', 'board'}


def test_a_board_keeps_at_most_one_old_version_every_few_minutes():
    slug = storage.create_topic('Transformer', ['Tokenization'])
    for x in (10, 20, 30):  # every drag saves the board
        storage.write_board(slug, {'nodes': [{'id': 'a', 'position': {'x': x, 'y': 0}}], 'edges': []})
    assert len(list((storage.DATA / '.history').rglob('board-*.json'))) == 1


def test_saved_parts_can_be_replaced_and_removed():
    storage.save_preset({'caption': 'My attention', 'kind': 'mha', 'params': {'heads': 8}})
    storage.save_preset({'caption': 'Encoder', 'template': {'nodes': [], 'edges': []}})
    storage.save_preset({'caption': 'My attention', 'kind': 'mha', 'params': {'heads': 4}})
    assert [(preset['caption'], preset.get('params')) for preset in storage.read_presets()] == \
        [('Encoder', None), ('My attention', {'heads': 4})]
    storage.remove_preset('Encoder')
    assert [preset['caption'] for preset in storage.read_presets()] == ['My attention']


def test_a_renamed_block_takes_its_part_along():
    slug = storage.create_topic('Transformer', ['Attention'])
    storage.ensure_part(f'{slug}/attention', 'Attention')
    storage.write_notes(f'{slug}/attention', 'Q, K and V.')
    storage.ensure_part(f'{slug}/taken', 'Taken')
    storage.move_part(f'{slug}/attention', f'{slug}/self-attention')
    assert storage.read_notes(f'{slug}/self-attention') == 'Q, K and V.'
    assert not storage.exists(f'{slug}/attention')
    with pytest.raises(ValueError):
        storage.move_part(f'{slug}/self-attention', f'{slug}/taken')


def test_text_files_get_free_names_unless_replaced_and_keep_the_old_version():
    slug = storage.create_topic('Transformer', [])
    first = storage.write_text_file(slug, 'figure.html', 'one')
    second = storage.write_text_file(slug, 'figure.html', 'two')
    assert (first.name, second.name) == ('figure.html', 'figure-2.html')
    storage.write_text_file(slug, 'figure.html', 'three', replace=True)
    assert first.read_text() == 'three'
    assert [old.read_text() for old in (storage.DATA / '.history').rglob('figure-*.html')] == ['one']


def test_the_parts_above_and_the_settings():
    assert storage.ancestors('transformer/block/attention') == ['transformer', 'transformer/block']
    assert storage.ancestors('transformer') == []
    assert storage.read_settings() == {}
    storage.write_settings({'model': 'auto'})
    assert storage.read_settings() == {'model': 'auto'}


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """Notes in tmp/notes; the app remembers the chosen folder in tmp/app/config.json."""
    monkeypatch.setattr(storage, 'DATA', tmp_path / 'notes')
    monkeypatch.setattr(storage, 'APP_FOLDER', tmp_path / 'app')
    monkeypatch.setattr(storage, 'CONFIG', tmp_path / 'app' / 'config.json')
    monkeypatch.delenv('STUDYMAP_DATA', raising=False)
    storage.create_topic('Transformer', [])
    return tmp_path


def test_notes_are_copied_to_the_folder_you_choose_and_the_old_ones_stay(folders):
    assert not storage.folder_chosen()
    assert storage.use_folder(folders / 'OneDrive' / 'Notes') == 'copied'
    assert storage.DATA == (folders / 'OneDrive' / 'Notes').resolve()
    assert [topic['title'] for topic in storage.topics()] == ['Transformer']
    assert (folders / 'notes' / 'transformer' / 'part.json').exists()  # the old folder, as a backup
    assert storage.folder_chosen() and storage.read_config()['data'] == str(storage.DATA)


def test_the_topics_that_come_with_studymap_need_no_choosing(folders, monkeypatch):
    monkeypatch.setattr(storage, 'TOPICS', folders / 'notes')  # a clone of StudyMap, with its topics folder
    assert storage.folder_chosen()


def test_notes_where_studymap_used_to_keep_them_stay_in_use(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'documents', lambda: tmp_path / 'Documents')
    monkeypatch.setattr(storage, 'TOPICS', tmp_path / 'StudyMap' / 'topics')
    old = tmp_path / 'Documents' / 'StudyMap'
    (old / 'vit').mkdir(parents=True)
    (old / 'vit' / 'part.json').write_text('{"title": "ViT"}')
    assert storage._default_folder() == old  # before 1.0.0 they were here: they don't seem gone
    (storage.TOPICS / 'detr').mkdir(parents=True)
    (storage.TOPICS / 'detr' / 'part.json').write_text('{"title": "DETR"}')
    assert storage._default_folder() == storage.TOPICS


def test_a_folder_with_notes_is_opened_and_a_busy_folder_gets_a_studymap_folder(folders):
    other = folders / 'other'
    (other / 'vit').mkdir(parents=True)
    (other / 'vit' / 'part.json').write_text('{"title": "ViT"}')
    assert storage.use_folder(other) == 'opened'
    assert [topic['title'] for topic in storage.topics()] == ['ViT']
    documents = folders / 'Documents'
    documents.mkdir()
    (documents / 'cv.pdf').write_text('x')
    assert storage.use_folder(documents) == 'copied'
    assert storage.DATA == (documents / 'StudyMap').resolve()
    assert storage.use_folder(documents / 'StudyMap') == 'kept'
    with pytest.raises(ValueError):
        storage.use_folder(storage.DATA / 'vit' / 'inside')
