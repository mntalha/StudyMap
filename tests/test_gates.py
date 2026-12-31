"""The data gates on real-like samples: good data goes through, wrong or very different data is stopped or flagged.
These run in CI (.github/workflows/ci.yml), so a change that lets bad data into a model fails the pipeline."""
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

import gates


def photo_like(size=(320, 240)) -> Image.Image:
    """Something like a photo: a sky, a ground, a few soft-edged objects and a little sensor noise."""
    width, height = size
    rows = np.linspace(0, 1, height)[:, None, None]
    sky, ground = np.array([110, 160, 210]), np.array([90, 110, 60])
    pixels = np.where(rows < 0.55, sky * (1 - rows * 0.4), ground * (1.3 - rows * 0.5))
    picture = Image.fromarray(np.broadcast_to(pixels, (height, width, 3)).astype(np.uint8))
    draw = ImageDraw.Draw(picture)
    draw.ellipse((40, 90, 130, 180), fill=(200, 90, 60))
    draw.rectangle((180, 110, 280, 200), fill=(60, 60, 70))
    picture = picture.filter(ImageFilter.GaussianBlur(2))
    noise = np.random.default_rng(0).normal(0, 4, (height, width, 3))
    return Image.fromarray(np.clip(np.asarray(picture, np.float32) + noise, 0, 255).astype(np.uint8))


def save(picture: Image.Image, tmp_path, name='sample.png') -> str:
    path = tmp_path / name
    picture.save(path)
    return str(path)


def levels(findings) -> dict[str, str]:
    return {finding.check: finding.level for finding in findings}


def test_a_photo_and_a_sentence_go_through(tmp_path):
    assert gates.check_image(save(photo_like(), tmp_path)) == []
    assert gates.check_text('The cat sat on the') == []


def test_a_real_photo_goes_through(tmp_path):
    huggingface = pytest.importorskip('huggingface_hub')
    try:
        path = huggingface.hf_hub_download('huggingface/cats-image', 'cats_image.jpeg', repo_type='dataset',
                                           revision='4613f5f1d3642cc2d56ffdf1b58c9d0f912cdc1f')
    except Exception:
        pytest.skip('offline')
    assert gates.stopped(gates.check_image(path)) == []


@pytest.mark.parametrize('picture, check', [
    (Image.new('RGB', (224, 224), (128, 128, 128)), 'blank'),
    (Image.new('RGB', (8, 8), (10, 200, 30)), 'too small'),
])
def test_images_with_nothing_to_see_are_stopped(tmp_path, picture, check):
    assert levels(gates.check_image(save(picture, tmp_path)))[check] == gates.STOP


def test_a_file_that_is_not_an_image_and_a_huge_image_are_stopped(tmp_path):
    broken = tmp_path / 'photo.jpg'
    broken.write_bytes(b'%PDF-1.4 not a picture')
    assert levels(gates.check_image(broken)) == {'not an image': gates.STOP}
    huge = save(Image.new('L', (8000, 6000)), tmp_path, 'huge.png')
    assert levels(gates.check_image(huge))['too big'] == gates.STOP


def test_very_different_pictures_go_through_with_a_warning(tmp_path):
    noise = Image.fromarray(np.random.default_rng(1).integers(0, 256, (224, 224, 3), dtype=np.uint8))
    assert levels(gates.check_image(save(noise, tmp_path, 'noise.png')))['noise'] == gates.WARN
    dark = Image.fromarray((np.asarray(photo_like(), np.float32) * 0.08).astype(np.uint8))
    assert levels(gates.check_image(save(dark, tmp_path, 'dark.png')))['brightness'] == gates.WARN
    grey = photo_like().convert('L')
    assert levels(gates.check_image(save(grey, tmp_path, 'grey.png'))) == {'grey': gates.WARN}


@pytest.mark.parametrize('text, check, level', [
    ('', 'empty', gates.STOP),
    ('   \n ', 'empty', gates.STOP),
    (bytes(range(0, 40)).decode('latin-1') * 3, 'not text', gates.STOP),
    ('word ' * 3000, 'too long', gates.STOP),
    ('3.14159 2.71828 1.41421 = ++ -- //', 'few letters', gates.WARN),
    ('猫が座った', 'not English', gates.WARN),
    ('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'repeated', gates.WARN),
])
def test_wrong_or_unusual_text(text, check, level):
    assert levels(gates.check_text(text))[check] == level


def test_numbers_must_be_finite_and_outputs_too():
    assert gates.check_numbers([0.1, -0.2]) == []
    assert levels(gates.check_numbers([1.0, float('nan')])) == {'not finite': gates.STOP}
    result = {'order': ['n0', 'n1'], 'weights': 'random', 'summary': None,
              'nodes': {'n0': {'output': {'stats': {'min': 0.0, 'max': 1.0, 'mean': 0.5}}},
                        'n1': {'output': {'stats': {'min': float('nan'), 'max': float('inf'), 'mean': 0.0}}}}}
    assert [finding.check for finding in gates.check_outputs(result)] == ['not finite']
