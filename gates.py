"""Data gates: what a sample must pass before it goes into a model, as in a production ML pipeline.

Big AI companies don't feed a model whatever arrives. Each input is checked against a contract (the right type, size
and range of values) and against what the model learned from (is this very different?). A sample that breaks the
contract is stopped, with the reason; one that is only unusual goes through with a warning. After the run, the outputs
are checked too (no NaN or infinity anywhere). The same checks run in CI on real-like good and bad samples
(tests/test_gates.py), so a change that lets bad data through fails the pipeline.
"""
import math
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

STOP, WARN = 'stop', 'warn'
MAX_PIXELS = 40_000_000  # a bigger image is almost always a mistake (and slow)
MIN_SIDE = 16
# What natural photos (like ImageNet's) look like, as numbers between 0 and 1: their average brightness, contrast and
# how much of the picture is fine detail. Very far from these means very different from what vision models learned.
PHOTOS = {'brightness': (0.45, 0.13), 'contrast': (0.22, 0.08)}
NOISE = 0.5  # neighbouring pixels of a photo are alike (correlation near 1); in random noise they are not (near 0)


@dataclass
class Finding:
    level: str  # STOP: the sample does not go in; WARN: it goes in, with a warning
    check: str  # a short name, like 'blank'
    message: str  # what is wrong, in plain words

    def __str__(self) -> str:
        return f'{"✋" if self.level == STOP else "⚠"} {self.message}'


def stopped(findings: list[Finding]) -> list[Finding]:
    return [finding for finding in findings if finding.level == STOP]


# ---------- text ----------

def check_text(text: str, max_tokens: int = 1024, tokens: int | None = None) -> list[Finding]:
    """A sentence for a language model. tokens: how many tokens it becomes (else about one per 4 characters)."""
    found = []
    if not isinstance(text, str) or not text.strip():
        return [Finding(STOP, 'empty', 'The text is empty: there is nothing to read.')]
    control = sum(1 for c in text if unicodedata.category(c) in {'Cc', 'Cs', 'Co', 'Cn'} and c not in '\n\t\r')
    if control / len(text) > 0.02:
        found.append(Finding(STOP, 'not text', f'{control} control or unknown characters: this looks like binary '
                                               'data, not text.'))
    count = tokens if tokens is not None else math.ceil(len(text) / 4)
    if count > max_tokens:
        found.append(Finding(STOP, 'too long', f'{count:,} tokens, but the model reads at most {max_tokens:,}.'))
    letters = sum(1 for c in text if c.isalpha())
    if letters / len(text) < 0.4:
        found.append(Finding(WARN, 'few letters', 'Mostly not letters (numbers, symbols): very different from the '
                                                  'sentences the model learned from.'))
    latin = sum(1 for c in text if c.isalpha() and 'LATIN' in unicodedata.name(c, ''))
    if letters and latin / letters < 0.5:
        found.append(Finding(WARN, 'not English', 'Mostly not Latin letters: GPT-2 learned from English text, so it '
                                                  'will cut this into many small pieces and understand it poorly.'))
    longest = max((len(run) for run in _runs(text)), default=0)
    if longest >= 30:
        found.append(Finding(WARN, 'repeated', f'One character repeats {longest} times in a row.'))
    return found


def _runs(text: str):
    start = 0
    for n in range(1, len(text) + 1):
        if n == len(text) or text[n] != text[start]:
            yield text[start:n]
            start = n


# ---------- images ----------

def image_numbers(picture: Image.Image) -> dict:
    """Brightness and contrast of a picture (0…1), and how alike neighbouring pixels are (1: smooth, 0: noise)."""
    grey = picture.convert('L')
    grey.thumbnail((256, 256), Image.Resampling.NEAREST)  # no smoothing: it would hide noise
    values = np.asarray(grey, np.float32) / 255
    left, right = values[:, :-1].ravel(), values[:, 1:].ravel()
    alike = float(np.corrcoef(left, right)[0, 1]) if left.std() > 1e-6 and right.std() > 1e-6 else 1.0
    return {'brightness': float(values.mean()), 'contrast': float(values.std()), 'neighbours': alike}


def check_image(path: str | Path, channels: int = 3) -> list[Finding]:
    """A photo for a vision model that takes `channels` channels (3: colour, 1: grey)."""
    try:
        with Image.open(path) as picture:
            picture.load()
            width, height, mode = picture.width, picture.height, picture.mode
            numbers = image_numbers(picture) if width * height <= MAX_PIXELS else None
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
        return [Finding(STOP, 'not an image', f'{Path(path).name} can’t be opened as a picture.')]
    found = []
    if min(width, height) < MIN_SIDE:
        found.append(Finding(STOP, 'too small', f'{width}×{height} pixels: too small to see anything.'))
    if width * height > MAX_PIXELS:
        return found + [Finding(STOP, 'too big', f'{width}×{height} pixels: far bigger than any model takes.')]
    if max(width, height) / min(width, height) > 4:
        found.append(Finding(WARN, 'odd shape', f'{width}×{height}: resizing to a square will squash it a lot.'))
    if channels == 3 and mode in {'L', 'LA', '1', 'I', 'F'}:
        found.append(Finding(WARN, 'grey', 'A grey picture, but the model expects colour: its 3 channels will be '
                                           'the same.'))
    if numbers['contrast'] < 0.005:  # less than about one step of 255: one flat colour
        found.append(Finding(STOP, 'blank', 'The picture is (almost) one flat colour: there is nothing to see.'))
        return found
    if numbers['neighbours'] < NOISE:
        found.append(Finding(WARN, 'noise', 'It looks like random noise, not a photo: very different from what the '
                                            'model learned.'))
    for name, (mean, spread) in PHOTOS.items():
        away = (numbers[name] - mean) / spread
        if abs(away) > 3:
            word = {'brightness': ('dark', 'bright'), 'contrast': ('flat', 'harsh')}[name][away > 0]
            found.append(Finding(WARN, name, f'Very {word} for a photo ({name} {numbers[name]:.2f}, photos are '
                                             f'around {mean:.2f}): the model saw few pictures like it.'))
    return found


# ---------- numbers, and what came out ----------

def check_numbers(values) -> list[Finding]:
    """An array of numbers going into a model."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return [Finding(STOP, 'empty', 'There are no numbers.')]
    bad = int((~np.isfinite(array)).sum())
    if bad:
        return [Finding(STOP, 'not finite', f'{bad} numbers are NaN or infinite: one would spread to everything.')]
    if np.abs(array).max() > 1e6:
        return [Finding(WARN, 'huge', f'Numbers as big as {np.abs(array).max():.3g}: models expect values near 0.')]
    return []


def check_outputs(result: dict) -> list[Finding]:
    """After a run: every block's output must be finite numbers; an unsure answer gets a warning."""
    found = []
    for node_id in result.get('order', []):
        stats = ((result['nodes'].get(node_id) or {}).get('output') or {}).get('stats') or {}
        if any(isinstance(value, float) and not math.isfinite(value) for value in stats.values()):
            found.append(Finding(STOP, 'not finite', f'Block {node_id} gave NaN or infinite numbers: everything after '
                                                     'it is meaningless.'))
    summary = result.get('summary')
    if summary and summary.get('top') and summary['top'][0][1] < 0.05 and result.get('weights') != 'random':
        found.append(Finding(WARN, 'unsure', f'The model is unsure (its best guess has {summary["top"][0][1]:.0%}): '
                                             'maybe the sample is unlike what it learned.'))
    return found
