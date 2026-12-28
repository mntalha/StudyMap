import pytest

import notes

NOTE = 'Attention lets each token look at every other token. It is fast.\n'


def test_explanation_is_hidden_behind_a_button_after_its_paragraph():
    html = notes.render('Attention mixes tokens.[^1] More text.\n\n[^1]: Example: "it" looks at "cat".\n')
    assert html.index('class="xp-chip"') < html.index('</p>') < html.index('class="xp-box"')
    assert 'Example' in html and '[^1]' not in html


def test_explanation_in_a_list_item_stays_inside_the_item():
    html = notes.render('- first[^1]\n- second\n\n[^1]: why\n')
    assert html.index('class="xp-box"') < html.index('</li>') < html.index('second')


def test_code_and_missing_explanations_are_left_alone():
    html = notes.render('```\nx[^1]\n```\n\nsee[^9]\n\n[^1]: one\n')
    assert 'x[^1]' in html and 'see[^9]' in html
    assert 'sentence was removed' in html  # [^1] has no sentence left, so it is still shown at the end


def test_add_explanation_goes_to_the_end_of_the_sentence():
    text = notes.add_explanation(NOTE, 'look at every other', 'Like "it" looking at "cat".\n\nSecond paragraph.')
    assert text.startswith('Attention lets each token look at every other token.[^1] It is fast.')
    assert notes.explanations(text) == {'1': 'Like "it" looking at "cat".\n\nSecond paragraph.'}


def test_add_explanation_finds_selected_text_through_markdown():
    text = 'Use **scaled** [dot product](https://x.org/a) attention here. Next.\n'
    result = notes.add_explanation(text, 'scaled dot product attention', 'why')
    assert result.startswith('Use **scaled** [dot product](https://x.org/a) attention here.[^1] Next.')


def test_add_explanation_never_goes_into_code_or_other_explanations():
    text = notes.add_explanation('```\nsoftmax here\n```\nWe use softmax here.\n', 'softmax here', 'first')
    assert text.startswith('```\nsoftmax here\n```\nWe use softmax here.[^1]')
    with pytest.raises(ValueError):
        notes.add_explanation(text, 'first', 'second')


def test_edit_and_remove_explanation():
    text = notes.add_explanation(NOTE, 'It is fast', 'old')
    text = notes.set_explanation(text, '1', 'new\nline two')
    assert notes.explanations(text) == {'1': 'new\nline two'}
    assert notes.remove_explanation(text, '1').strip() == NOTE.strip()


def test_excerpt_is_plain_text_without_hidden_explanations():
    text = '# Attention\n\n**Each** token [looks](https://x.org) at the others.[^1]\n\n- uses `softmax`\n\n[^1]: secret\n'
    assert notes.excerpt(text) == 'Attention Each token looks at the others. uses softmax'
    assert notes.excerpt('**Pre-norm**: first') == 'Pre-norm: first'
    assert notes.excerpt('word ' * 100, size=20) == 'word word word word…'


def test_a_step_section_is_added_replaced_and_removed():
    text = 'Adds where each token sits.\n\n- **Code:** `x + pe`\n'
    text = notes.with_section(text, 'Step 2 · the sine', 'pos 0 is all zeros')
    assert text.endswith('### Step 2 · the sine\npos 0 is all zeros\n')
    text = notes.with_section(text, 'Step 3 · add', 'same shape')
    text = notes.with_section(text, 'Step 2 · the sine', 'even dims: sin\nodd dims: cos')
    assert notes.section(text, 'Step 2 · the sine') == 'even dims: sin\nodd dims: cos'
    assert notes.section(text, 'Step 3 · add') == 'same shape'
    text = notes.with_section(text, 'Step 2 · the sine', '')
    assert notes.section(text, 'Step 2 · the sine') == '' and text.startswith('Adds where each token sits.')
    assert notes.with_section('', 'Step 1 · x', '') == ''
    top, steps = notes.above_steps(text)
    assert top.startswith('Adds where') and top.endswith('`x + pe`') and steps.startswith('### Step 3 · add')
    assert notes.above_steps('### Step 1 · x\nhi\n') == ('', '### Step 1 · x\nhi')
