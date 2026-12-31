"""Check the topics folder: what Sync sends must open on every computer. Uses nothing but Python itself.

    python tests/check_topics.py [topics]

Every JSON file must read; every part has a part.json with a title; every board's items have their own ids and its
connections join items that are on it; notes are UTF-8. Prints what is wrong, and exits with 1 if anything is. It
also lists the boards with blocks that run their own code, so code that came in with topics is seen.
"""
import json
import os
import sys
from pathlib import Path


def problems(folder: Path) -> list[str]:
    found = []
    if not folder.is_dir():
        return [f'{folder} is not a folder']
    for file in sorted(folder.rglob('*')):
        if not file.is_file() or any(part in {'.history', '.trash'} for part in file.relative_to(folder).parts):
            continue
        where = file.relative_to(folder).as_posix()
        if file.suffix == '.md':
            try:
                file.read_text(encoding='utf-8')
            except UnicodeDecodeError:
                found.append(f'{where}: not UTF-8 text')
        if file.suffix != '.json':
            continue
        try:
            data = json.loads(file.read_text(encoding='utf-8'))
        except (UnicodeDecodeError, ValueError) as error:
            found.append(f'{where}: not valid JSON ({error})')
            continue
        if file.name == 'part.json' and not str(data.get('title', '')).strip():
            found.append(f'{where}: no title')
        if file.name == 'board.json':
            nodes, edges = data.get('nodes', []), data.get('edges', [])
            ids = [node.get('id') for node in nodes]
            twice = sorted({node_id for node_id in ids if ids.count(node_id) > 1})
            if twice:
                found.append(f'{where}: items share an id: {", ".join(map(str, twice))}')
            loose = [edge.get('id') for edge in edges if edge.get('source') not in ids or edge.get('target') not in ids]
            if loose:
                found.append(f'{where}: connections to items that are not there: {", ".join(map(str, loose))}')
    for topic in sorted(path for path in folder.iterdir() if path.is_dir() and not path.name.startswith('.')):
        if not (topic / 'part.json').exists():
            found.append(f'{topic.name}: a topic folder without part.json')
    return found


def own_code(folder: Path) -> list[str]:
    """Boards with blocks that run their own code (not StudyMap's built-in code): worth a look when they come in."""
    found = []
    for file in sorted(folder.rglob('board.json')):
        if any(part in {'.history', '.trash'} for part in file.relative_to(folder).parts):
            continue
        try:
            nodes = json.loads(file.read_text(encoding='utf-8')).get('nodes', [])
        except (UnicodeDecodeError, ValueError):
            continue  # problems() says so
        names = [str(node.get('data', {}).get('name') or node.get('id')) for node in nodes
                 if str(node.get('data', {}).get('code') or '').strip()]
        if names:
            found.append(f'{file.relative_to(folder).as_posix()}: own code in {", ".join(names)}')
    return found


def main(arguments: list[str]) -> int:
    folder = Path(arguments[0] if arguments else Path(__file__).resolve().parent.parent / 'topics')
    found = problems(folder)
    for problem in found:
        print(f'✗ {problem}')
    for note in own_code(folder) if folder.is_dir() else []:  # on GitHub: shown with the run
        print(f'::notice title=Blocks with their own code::{note}' if os.environ.get('GITHUB_ACTIONS') else f'• {note}')
    count = sum(1 for path in folder.iterdir() if path.is_dir() and not path.name.startswith('.')) if folder.is_dir() else 0
    print(f'{count} topics checked: ' + ('all good.' if not found else f'{len(found)} problems.'))
    return 1 if found else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
