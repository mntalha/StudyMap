"""Notes are Markdown files with math ($...$) and hidden "explain more" boxes.

An explanation is a normal Markdown footnote. The app hides it behind a [+] after its sentence:

    Attention lets each token look at every other token.[^1]

    [^1]: Example: in "The cat sat because it was tired", "it" looks most at "cat".
"""
import re
import uuid

import markdown2

EXTRAS = {'fenced-code-blocks': None, 'tables': None, 'latex': None, 'strike': None, 'cuddled-lists': None,
          'code-friendly': None, 'task_list': None, 'breaks': {'on_newline': True}}
DEF_RE = re.compile(r'^\[\^([\w-]+)\]:[ \t]?(.*)$')  # [^1]: the explanation
REF_RE = re.compile(r'\[\^([\w-]+)\](?!:)')  # [^1] at the end of a sentence
SLOT_RE = re.compile(r'XQXP(\d+)XQX|</p>|</h[1-6]>|</li>|<ul\b|<ol\b|</td>|</th>')
SENTENCE_END_RE = re.compile(r'''[.!?]['")\]*_`]*(?=\s|$)|\n''')
FILES_RE = re.compile(r'''(<img\b[^>]*?\ssrc=["'])files/''')  # a picture from the part's own files
INDENT = '    '


def to_html(text: str, files: str = '') -> str:
    """Markdown -> HTML. Pictures linked as files/name point at `files` (the part's files, like /files/topic/)."""
    page = markdown2.markdown(text, extras=EXTRAS)
    return FILES_RE.sub(lambda match: match[1] + files, page) if files else page


def inline(text: str) -> str:
    """One line of Markdown or math, without the surrounding paragraph (for small labels)."""
    page = to_html(text).strip()
    return page[3:-4] if page.startswith('<p>') and page.endswith('</p>') else page


def excerpt(text: str, size: int = 160) -> str:
    """The start of some notes as plain text, without markup or hidden explanations (for blocks seen up close)."""
    lines = text.split('\n')
    hidden = {n for start, end in _blocks(lines).values() for n in range(start, end)}
    text = ' '.join(line for n, line in enumerate(lines) if n not in hidden)
    text = REF_RE.sub('', text)
    text = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', text)  # pictures
    text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', text)  # links: keep their text
    text = re.sub(r'[*`~]+|(?<!\w)_+|_+(?!\w)', '', text)  # emphasis and code marks
    text = re.sub(r'[#>|$\\]+|(?<!\S)[-+](?=\s)', ' ', text)  # headings, quotes, tables, math, list marks
    text = ' '.join(text.split())
    return text if len(text) <= size else text[:size - 1].rstrip() + '…'


def _is_fence(line: str) -> bool:
    return line.lstrip().startswith(('```', '~~~'))


def _indented(line: str) -> bool:
    return line.startswith((INDENT, '\t'))


def _blocks(lines: list[str]) -> dict[str, tuple[int, int]]:
    """Where each explanation is written: {key: (first line, line after the last)}."""
    blocks: dict[str, tuple[int, int]] = {}
    in_code, i = False, 0
    while i < len(lines):
        if _is_fence(lines[i]):
            in_code = not in_code
        match = None if in_code else DEF_RE.match(lines[i])
        if not match:
            i += 1
            continue
        end = i + 1
        while end < len(lines) and (_indented(lines[end]) or
                                    (not lines[end].strip() and end + 1 < len(lines) and _indented(lines[end + 1]))):
            end += 1
        blocks[match[1]] = (i, end)
        i = end
    return blocks


def _outside_code(text: str, change) -> str:
    """Apply `change` to every line that is not inside a ``` code block."""
    out, in_code = [], False
    for line in text.split('\n'):
        if _is_fence(line):
            in_code = not in_code
        out.append(line if in_code or _is_fence(line) else change(line))
    return '\n'.join(out)


def explanations(text: str) -> dict[str, str]:
    """{key: explanation text} for every explanation in the notes."""
    lines = text.split('\n')
    result = {}
    for key, (start, end) in _blocks(lines).items():
        rest = [line.removeprefix(INDENT) if line.startswith(INDENT) else line.removeprefix('\t')
                for line in lines[start + 1:end]]
        result[key] = '\n'.join([DEF_RE.match(lines[start])[2], *rest]).strip()
    return result


def _box(box_id: str, explanation: str, is_open: bool = False, files: str = '') -> str:
    return f'<div class="xp-box{" open" if is_open else ""}" id="{box_id}">{to_html(explanation, files)}</div>'


def render(text: str, files: str = '') -> str:
    """Notes -> HTML. Each explained sentence gets a [+] button that shows its explanation below it.
    `files` is the web address of the part's files, for pictures linked as files/name."""
    lines = text.split('\n')
    hidden = {n for start, end in _blocks(lines).values() for n in range(start, end)}
    defs = explanations(text)
    used: list[str] = []

    def to_slot(match: re.Match) -> str:
        if match[1] not in defs:
            return match[0]
        used.append(match[1])
        return f'XQXP{len(used) - 1}XQX'

    main = '\n'.join(line for n, line in enumerate(lines) if n not in hidden)
    page = to_html(_outside_code(main, lambda line: REF_RE.sub(to_slot, line)), files)

    # Put each button where its sentence is, and its explanation box right after that paragraph or list item.
    render_id = uuid.uuid4().hex[:8]
    out, waiting, last = [], [], 0
    for match in SLOT_RE.finditer(page):
        out.append(page[last:match.start()])
        last = match.end()
        if match[1] is not None:
            n = int(match[1])
            box_id = f'xp-{render_id}-{n}'
            out.append(f'<button type="button" class="xp-chip" data-target="{box_id}" title="Explain more">+</button>')
            waiting.append(_box(box_id, defs[used[n]], files=files))
        elif match[0].startswith(('</p', '</h')):
            out += [match[0], *waiting]
            waiting.clear()
        else:  # end of a list item or table cell, or a nested list: keep the box inside the item
            out += [*waiting, match[0]]
            waiting.clear()
    out += [page[last:], *waiting]

    unlinked = [key for key in defs if key not in used]
    if unlinked:
        out.append('<p class="xp-unlinked">Explanations whose sentence was removed:</p>')
        out += [_box(f'xp-{render_id}-u{key}', defs[key], is_open=True, files=files) for key in unlinked]
    return ''.join(out)


def _blocked_spans(text: str) -> list[tuple[int, int]]:
    """Character ranges where a [+] must not go: code blocks and the explanations themselves."""
    lines = text.split('\n')
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line) + 1)
    spans = [(starts[start], starts[end]) for start, end in _blocks(lines).values()]
    code_start = None
    for n, line in enumerate(lines):
        if _is_fence(line):
            if code_start is None:
                code_start = starts[n]
            else:
                spans.append((code_start, starts[n + 1]))
                code_start = None
    if code_start is not None:  # a code block that is never closed runs to the end
        spans.append((code_start, len(text)))
    return spans


def _find_sentence_end(text: str, selected: str) -> int | None:
    """Where the sentence holding the selected text ends in the notes (None if it can't be found).

    The selection comes from the page, where **bold**, links and math look different than in the file,
    so this matches the last few words of the selection, allowing any markup between them.
    """
    words = re.findall(r'\w+', selected)
    spans = _blocked_spans(text)
    separator = r'(?:\W|\]\([^)]*\))+'  # spaces, punctuation, markup, or a link's (url)
    for size in (6, 3, 2, 1):
        for stop in range(len(words), size - 1, -1):
            window = words[stop - size:stop]
            if size == 1 and len(window[0]) < 3:
                continue
            pattern = r'(?<!\w)' + separator.join(map(re.escape, window)) + r'(?!\w)'
            for match in re.finditer(pattern, text):
                if not any(start <= match.start() < end for start, end in spans):
                    found = SENTENCE_END_RE.search(text, match.end())
                    if not found:
                        return len(text)
                    return found.start() if found[0] == '\n' else found.end()
    return None


def _definition(key: str, explanation: str) -> str:
    lines = explanation.strip().split('\n')
    return '\n'.join([f'[^{key}]: {lines[0]}', *(INDENT + line if line.strip() else '' for line in lines[1:])])


def add_explanation(text: str, selected: str, explanation: str) -> str:
    """Add a hidden explanation to the sentence that holds the selected text."""
    end = _find_sentence_end(text, selected)
    if end is None:
        raise ValueError('The selected text was not found in the notes.')
    numbers = [int(key) for key in re.findall(r'\[\^(\d+)\]', text)]
    key = str(max(numbers, default=0) + 1)
    text = text[:end] + f'[^{key}]' + text[end:]
    return text.rstrip('\n') + '\n\n' + _definition(key, explanation) + '\n'


def set_explanation(text: str, key: str, explanation: str) -> str:
    lines = text.split('\n')
    start, end = _blocks(lines)[key]
    lines[start:end] = _definition(key, explanation).split('\n')
    return '\n'.join(lines)


def remove_explanation(text: str, key: str) -> str:
    lines = text.split('\n')
    start, end = _blocks(lines)[key]
    del lines[start:end]
    return _outside_code('\n'.join(lines), lambda line: line.replace(f'[^{key}]', ''))


def _section_span(lines: list[str], heading: str) -> tuple[int, int] | None:
    """Where a '### heading' section is: from its heading up to the next heading of its level or higher."""
    start = next((n for n, line in enumerate(lines) if line.strip() == f'### {heading}'), None)
    if start is None:
        return None
    end = next((n for n in range(start + 1, len(lines)) if re.match(r'#{1,3} ', lines[n])), len(lines))
    return start, end


def section(text: str, heading: str) -> str:
    """The text under '### heading' in some notes (a step's notes in its block's notes), or ''."""
    lines = text.split('\n')
    span = _section_span(lines, heading)
    return '\n'.join(lines[span[0] + 1:span[1]]).strip() if span else ''


def with_section(text: str, heading: str, body: str) -> str:
    """The notes with '### heading' holding body: replaced, added at the end, or removed when body is empty."""
    lines = text.rstrip('\n').split('\n') if text.strip() else []
    span = _section_span(lines, heading)
    new = [f'### {heading}', *body.strip().split('\n'), ''] if body.strip() else []
    if span:
        lines[span[0]:span[1]] = new
    elif new:
        lines += ([''] if lines and lines[-1].strip() else []) + new
    return '\n'.join(lines).rstrip('\n') + '\n' if lines else ''

def above_steps(text: str) -> tuple[str, str]:
    """A block's notes split where its step notes start ('### Step …'): its own notes, and the steps' notes."""
    match = re.search(r'^### Step ', text, re.M)
    return (text[:match.start()].strip(), text[match.start():].strip()) if match else (text.strip(), '')
