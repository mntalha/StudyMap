import asyncio
import sys

import pytest

import envs


def test_libraries_to_add_are_names_only_and_pytorch_comes_built_for_this_computer(monkeypatch):
    names = envs.requirements('einops, timm  torch>=2 --index-url')
    assert names == ['einops', 'timm', 'torch>=2']  # pip options are dropped: only names reach pip
    env = {'python': 'py'}
    monkeypatch.setattr(envs.install, 'torch_index', lambda: envs.install.CUDA_INDEX)  # a PC with an NVIDIA GPU
    torch_command, others = envs.add_commands(env, ['einops', 'torch>=2', 'torchvision'])
    assert torch_command[-4:] == ['torch>=2', 'torchvision', '--index-url', envs.install.CUDA_INDEX]
    assert others[-1] == 'einops' and '--index-url' not in others
    monkeypatch.setattr(envs.install, 'torch_index', lambda: None)  # a Mac: PyTorch from PyPI uses its GPU
    assert envs.add_commands(env, ['torch'])[0][-1] == 'torch'


def test_install_picks_pytorch_for_the_computer(monkeypatch):
    install = envs.install
    monkeypatch.setattr(install.sys, 'platform', 'darwin')
    assert install.torch_index() is None
    monkeypatch.setattr(install.sys, 'platform', 'win32')
    monkeypatch.setattr(install, 'has_nvidia', lambda: True)
    assert install.torch_index() == install.CUDA_INDEX
    monkeypatch.setattr(install, 'has_nvidia', lambda: False)
    assert install.torch_command('py')[-2:] == ['--index-url', install.CPU_INDEX]
    assert install.venv_python().name == 'python.exe'
    monkeypatch.setattr(install.sys, 'platform', 'darwin')
    assert install.venv_python().as_posix().endswith('.venv/bin/python')


def test_a_missing_import_names_the_library_to_add():
    assert envs.missing_module("ModuleNotFoundError: No module named 'einops'") == 'einops'
    assert envs.missing_module("ModuleNotFoundError: No module named 'cv2.data'") == 'opencv-python'
    assert envs.missing_module('ValueError: wrong shape') is None


def test_anaconda_environments_are_found_and_started_as_if_activated(tmp_path, monkeypatch):
    root = tmp_path / 'anaconda3'
    (root / 'conda-meta').mkdir(parents=True)
    (root / 'python.exe').write_text('')
    (root / 'envs' / 'vision').mkdir(parents=True)
    (root / 'envs' / 'vision' / 'python.exe').write_text('')
    (root / 'envs' / 'empty').mkdir()  # no Python in it: left out
    monkeypatch.setattr(envs, 'conda_roots', lambda: [root])
    monkeypatch.setattr(envs.Path, 'home', lambda: tmp_path)
    found = {env['name']: env for env in envs.conda()}
    assert set(found) == {'base', 'vision'} and found['vision']['where'] == 'Anaconda'
    monkeypatch.setenv('__PYVENV_LAUNCHER__', 'C:/StudyMap/.venv/Scripts/python.exe')
    variables = envs.variables(found['vision'])
    assert '__PYVENV_LAUNCHER__' not in variables  # else its Python would think it is StudyMap's venv
    assert variables['PATH'].startswith(found['vision']['folder'])


def test_a_new_environment_starts_with_studymaps_libraries_and_keeps_its_own_apart(tmp_path, monkeypatch):
    pytest.importorskip('numpy')
    monkeypatch.setattr(envs, 'FOLDER', tmp_path / 'envs')
    env = asyncio.run(envs.create('My Vision', linked=True, say=lambda line: None))
    assert env['name'] == 'My Vision' and env['linked'] and env['id'] == 'yours:my-vision'
    info = envs.look(env, fresh=True)
    assert info['python'] == '.'.join(map(str, sys.version_info[:3]))
    numpy = next(lib for lib in info['libs'] if lib['name'] == 'numpy')
    assert not numpy['own']  # linked from StudyMap, not copied
    assert [env['id'] for env in envs.yours()] == ['yours:my-vision']
    envs.delete(env)
    assert envs.yours() == []
