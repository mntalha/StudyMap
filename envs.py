"""Python environments: where a board's blocks run, with the libraries you add.

StudyMap's own Python is always there; its libraries can't be changed here, so the app keeps working. "New
Environment" makes one of yours, a venv in %LOCALAPPDATA%\\StudyMap\\envs (on a Mac: ~/Library/Application Support/
StudyMap/envs). It can start with StudyMap's libraries
(PyTorch on the GPU and the rest, linked by a .pth file: nothing is downloaded or copied), and you add more (einops,
timm…) to `import` in a block's code. Anaconda environments on this computer show up too. The one you pick is kept on
this computer (config.json), and runs start the worker (runner.py) in it.
"""
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from nicegui import run, ui

import desktop
import install
import storage

FOLDER = Path(os.environ.get('STUDYMAP_ENVS') or
              (Path(os.environ['LOCALAPPDATA']) if os.environ.get('LOCALAPPDATA') else
               Path.home() / 'Library' / 'Application Support' if sys.platform == 'darwin' else
               Path.home() / '.local' / 'share') / 'StudyMap' / 'envs')
BUILT_IN = 'studymap'
LINK = 'studymap.pth'  # in a linked environment: the folder of StudyMap's libraries
ABOUT = 'studymap-env.json'  # in yours: {"name": …, "linked": …}
# What runner.py imports (the module, and what pip installs for it)
NEEDED = {'torch': 'torch', 'numpy': 'numpy', 'PIL': 'pillow', 'tokenizers': 'tokenizers<1',
          'safetensors': 'safetensors', 'huggingface_hub': 'huggingface_hub'}
TORCH_FAMILY = {'torch', 'torchvision', 'torchaudio'}  # these come from PyTorch's own site (install.torch_index)
PIP_NAMES = {'PIL': 'pillow', 'cv2': 'opencv-python', 'sklearn': 'scikit-learn', 'skimage': 'scikit-image',
             'yaml': 'pyyaml', 'bs4': 'beautifulsoup4', 'attr': 'attrs'}  # import name → pip name, where they differ
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
PROBE = '''
import importlib.metadata as m, importlib.util as u, json, sys
libs, seen = [], set()
for d in m.distributions():
    name = d.metadata["Name"] or ""
    if name and name.lower().replace("_", "-") not in seen:
        seen.add(name.lower().replace("_", "-"))
        libs.append([name, d.version, str(d.locate_file(""))])
print(json.dumps({"python": sys.version.split()[0], "libs": libs,
                  "missing": [x for x in NEEDED if u.find_spec(x) is None]}))
'''.replace('NEEDED', repr(list(NEEDED)))

_looked: dict[str, dict] = {}  # what each environment has (looking takes a moment)
_before_change: list = []  # called with an environment's python before it changes: the worker lets go of it


# ---------- finding them ----------

def _console(python: Path) -> Path:
    return python.with_name('python.exe') if python.name.lower() == 'pythonw.exe' else python


def _same(a, b) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def python_in(folder: Path) -> Path | None:
    for python in (folder / 'Scripts' / 'python.exe', folder / 'python.exe', folder / 'bin' / 'python'):
        if python.is_file():
            return python
    return None


def built_in() -> dict:
    return {'id': BUILT_IN, 'name': 'StudyMap', 'where': 'built in', 'python': str(_console(Path(sys.executable))),
            'folder': sys.prefix, 'linked': False}


def yours() -> list[dict]:
    found = []
    for folder in sorted(FOLDER.glob('*')) if FOLDER.is_dir() else []:
        python = python_in(folder)
        if python is None:
            continue
        try:
            about = json.loads((folder / ABOUT).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            about = {}
        found.append({'id': f'yours:{folder.name}', 'name': about.get('name') or folder.name, 'where': 'yours',
                      'python': str(python), 'folder': str(folder), 'linked': bool(about.get('linked'))})
    return found


def conda_roots() -> list[Path]:
    home, local = Path.home(), Path(os.environ.get('LOCALAPPDATA') or Path.home())
    program_data = Path(os.environ.get('PROGRAMDATA') or 'C:/ProgramData')
    names = ('anaconda3', 'miniconda3', 'miniforge3', 'mambaforge')
    return [base / name for base in (home, local, program_data) for name in names]


def conda() -> list[dict]:
    """Anaconda (or Miniconda) environments on this computer that have a Python."""
    folders = []
    try:
        listed = (Path.home() / '.conda' / 'environments.txt').read_text(encoding='utf-8').splitlines()
        folders += [Path(line.strip()) for line in listed if line.strip()]
    except OSError:
        pass
    for root in conda_roots():
        if (root / 'conda-meta').is_dir():
            folders.append(root)
            folders += sorted(item for item in (root / 'envs').glob('*') if item.is_dir())
    found, seen = [], set()
    for folder in folders:
        key = os.path.normcase(os.path.abspath(folder))
        python = python_in(folder)
        if key in seen or python is None or _same(folder, sys.prefix):
            continue
        seen.add(key)
        maker = 'Anaconda' if 'anaconda' in key else 'Miniconda' if 'miniconda' in key else 'Conda'
        name = folder.name if folder.parent.name.lower() == 'envs' else 'base'
        found.append({'id': f'conda:{key}', 'name': name, 'where': maker, 'python': str(python),
                      'folder': str(folder), 'linked': False})
    return found


def every() -> list[dict]:
    return [built_in(), *yours(), *conda()]


def find(env_id: str | None) -> dict | None:
    return next((env for env in every() if env['id'] == env_id), None)


def chosen() -> dict:
    """The environment runs use (StudyMap's own, if the one you picked is gone)."""
    return find(storage.read_config().get('env')) or built_in()


def choose(env_id: str) -> None:
    config = storage.read_config()
    config['env'] = env_id
    storage.write_config(config)


def variables(env: dict) -> dict:
    """The environment variables to start its Python with: as if it were activated."""
    names = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
    for name in ('__PYVENV_LAUNCHER__', 'PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV', 'CONDA_PREFIX'):
        names.pop(name, None)  # StudyMap's own venv would win over the one asked for
    if env['where'] not in ('built in', 'yours'):
        folder = env['folder']
        extra = [folder, *(os.path.join(folder, *part.split('/')) for part in
                           ('Library/mingw-w64/bin', 'Library/usr/bin', 'Library/bin', 'Scripts', 'bin'))]
        names['PATH'] = os.pathsep.join([*extra, names.get('PATH', '')])
        names['CONDA_PREFIX'] = folder
    return names


def look(env: dict, fresh: bool = False) -> dict:
    """What it has: {'python': '3.12.1', 'libs': [{'name', 'version', 'own'}], 'missing': [pip names], 'error'}."""
    if not fresh and env['id'] in _looked:
        return _looked[env['id']]
    try:
        done = subprocess.run([env['python'], '-c', PROBE], capture_output=True, text=True, encoding='utf-8',
                              errors='replace', timeout=60, env=variables(env), creationflags=NO_WINDOW)
        found = json.loads(done.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as error:
        return {'python': '', 'libs': [], 'missing': [], 'error': f'Its Python did not start ({error}).'}
    folder = os.path.normcase(os.path.abspath(env['folder']))
    libs = [{'name': name, 'version': version, 'own': os.path.normcase(os.path.abspath(where)).startswith(folder)}
            for name, version, where in found['libs']]
    libs.sort(key=lambda lib: lib['name'].lower())
    info = {'python': found['python'], 'libs': libs, 'missing': [NEEDED[name] for name in found['missing']],
            'error': ''}
    _looked[env['id']] = info
    return info


def missing_module(error: str | None) -> str | None:
    """'ModuleNotFoundError: No module named 'einops'' → 'einops' (what pip installs)."""
    found = re.search(r"No module named '([^'.]+)", error or '')
    return PIP_NAMES.get(found.group(1), found.group(1)) if found else None


def requirements(text: str) -> list[str]:
    """'einops, timm torch>=2' → ['einops', 'timm', 'torch>=2'] (no pip options: only names)."""
    return [item for item in re.split(r'[\s,]+', text) if item and not item.startswith('-')]


def _bare(requirement: str) -> str:
    return re.split(r'[<>=!~\[; ]', requirement, maxsplit=1)[0].lower()


def add_commands(env: dict, names: list[str]) -> list[list[str]]:
    """pip commands that add libraries. PyTorch comes built for this computer (install.torch_index)."""
    pip = [env['python'], '-m', 'pip', 'install', '--disable-pip-version-check', '--progress-bar', 'off']
    torches = [name for name in names if _bare(name) in TORCH_FAMILY]
    others = [name for name in names if _bare(name) not in TORCH_FAMILY]
    index = install.torch_index() if torches else None
    return ([pip + torches + (['--index-url', index] if index else [])] if torches else []) + \
        ([pip + others] if others else [])


# ---------- making and changing them ----------

def can_change(env: dict) -> bool:
    return env['where'] != 'built in'


def before_change(listener) -> None:
    _before_change.append(listener)


def _letting_go(env: dict) -> None:
    for listener in _before_change:
        listener(env['python'])
    _looked.pop(env['id'], None)


async def _stream(command: list[str], say, env: dict | None = None) -> int:
    """Run a command; say(line) hears what it prints. Returns its exit code."""
    say('$ ' + ' '.join(Path(command[0]).name if n == 0 else part for n, part in enumerate(command)))
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding='utf-8', errors='replace', creationflags=NO_WINDOW,
                               env=variables(env) if env else {**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    while True:
        line = await asyncio.to_thread(process.stdout.readline)
        if not line:
            break
        if line.strip():
            say(line.rstrip())
    return await asyncio.to_thread(process.wait)


def _slug(name: str) -> str:
    slug = re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')[:40] or 'env'
    free, n = slug, 2
    while (FOLDER / free).exists():
        free, n = f'{slug}-{n}', n + 1
    return free


async def create(name: str, linked: bool, say) -> dict | None:
    """A new venv of yours, with StudyMap's Python. Linked: it also has StudyMap's libraries, without copying them."""
    folder = FOLDER / _slug(name)
    FOLDER.mkdir(parents=True, exist_ok=True)
    base = _console(Path(getattr(sys, '_base_executable', '') or sys.executable))
    code = await _stream([str(base), '-m', 'venv', str(folder), *(['--without-pip'] if linked else [])], say)
    python = python_in(folder)
    if code or python is None:
        say('The environment could not be made.')
        shutil.rmtree(folder, ignore_errors=True)
        return None
    if linked:  # its own libraries come first, then StudyMap's (pip comes from there too)
        site = subprocess.run([str(python), '-c', 'import sysconfig; print(sysconfig.get_paths()["purelib"])'],
                              capture_output=True, text=True, creationflags=NO_WINDOW).stdout.strip()
        Path(site, LINK).write_text(sysconfig.get_paths()['purelib'] + '\n', encoding='utf-8')
    (folder / ABOUT).write_text(json.dumps({'name': name.strip(), 'linked': linked}), encoding='utf-8')
    say('Made it.')
    return next(env for env in yours() if _same(env['folder'], folder))


async def add(env: dict, names: list[str], say) -> bool:
    _letting_go(env)
    for command in add_commands(env, names):
        if await _stream(command, say, env):
            return False
    return True


async def remove(env: dict, names: list[str], say) -> bool:
    _letting_go(env)
    return not await _stream([env['python'], '-m', 'pip', 'uninstall', '-y', '--disable-pip-version-check', *names],
                             say, env)


def delete(env: dict) -> None:
    """Only yours: StudyMap's own and Anaconda's are not StudyMap's to delete."""
    if env['where'] != 'yours':
        return
    _letting_go(env)
    shutil.rmtree(env['folder'], ignore_errors=True)
    if storage.read_config().get('env') == env['id']:
        choose(BUILT_IN)


# ---------- the Environments sheet ----------

def describe(env: dict, info: dict | None) -> str:
    where = {'built in': 'StudyMap’s own', 'yours': 'yours'}.get(env['where'], env['where'])
    parts = [f'Python {info["python"]}' if info and info['python'] else 'Python', where]
    if env['linked']:
        parts.append('with StudyMap’s PyTorch')
    if info is None:
        parts.append('…')
    elif info['error']:
        parts.append('doesn’t start')
    elif info['missing']:
        parts.append('needs ' + ', '.join(_bare(name) for name in info['missing']))
    else:
        own = sum(lib['own'] for lib in info['libs'])
        word = 'library' if own == 1 else 'libraries'
        parts.append(f'{own} {word} added' if env['linked'] else f'{own} {word}')
    return ' · '.join(parts)


async def _sure(question: str, detail: str, action: str) -> bool:
    with ui.dialog() as dialog, ui.card().classes('sm-alert items-center gap-1'):
        ui.label(question).classes('text-[17px] font-semibold text-center')
        ui.label(detail).classes('sm-secondary text-sm text-center')
        with ui.row().classes('w-full no-wrap gap-2 mt-3'):
            ui.button('Cancel', on_click=lambda: dialog.submit(False)).props('flat no-caps').classes('grow')
            ui.button(action, color='negative', on_click=lambda: dialog.submit(True)) \
                .props('flat no-caps').classes('grow font-semibold')
    answer = await dialog
    dialog.delete()
    return bool(answer)


async def manager(show: str | None = None, adding: str = '') -> None:
    """The Environments sheet: pick one, see and change its libraries, make a new one.
    show: an environment's id, to open at its libraries; adding: libraries to fill in, ready to add."""
    state = {'view': show or 'list', 'busy': False, 'log': [], 'failed': False, 'filter': '', 'adding': adding}
    with ui.dialog() as dialog, ui.card().classes('sm-settings sm-envs w-full max-w-2xl p-0 gap-0'):
        bar = ui.row().classes('sm-sheet-bar w-full items-center no-wrap px-2 gap-1')
        body = ui.column().classes('sm-envs-body w-full gap-3')

    def say(line: str) -> None:
        state['log'].append(line)
        del state['log'][:-300]
        if log is not None and not log.is_deleted:
            log.push(line)

    def log_box() -> None:
        nonlocal log
        log = ui.log(max_lines=300).classes('sm-env-log w-full')
        for line in state['log']:
            log.push(line)
        log.set_visibility(state['busy'] or state['failed'])

    log = None

    def go(view: str) -> None:
        state.update(view=view, log=[], failed=False, filter='')
        state.pop('new', None)  # a fresh form
        draw()

    def draw() -> None:
        bar.clear()
        body.clear()
        envs = every()
        env = next((item for item in envs if item['id'] == state['view']), None)
        with bar:
            if state['view'] != 'list':
                ui.button('Environments', icon='sym_r_chevron_left', on_click=lambda: go('list')) \
                    .props('flat no-caps').set_enabled(not state['busy'])
            title = 'Environments' if state['view'] == 'list' else 'New Environment' if state['view'] == 'new' \
                else env['name'] if env else ''
            ui.label(title).classes('grow text-center text-[17px] font-semibold truncate')
            ui.button('Done', on_click=dialog.close).props('flat no-caps').classes('font-semibold') \
                .set_enabled(not state['busy'])
        with body:
            if state['view'] == 'list':
                draw_list(envs)
            elif state['view'] == 'new':
                draw_new()
            elif env:
                draw_env(env)
            else:
                state['view'] = 'list'
                draw_list(envs)

    def draw_list(envs: list[dict]) -> None:
        ui.label('A board’s blocks run in the environment you pick. Add libraries to one, then import them in a '
                 'block’s code (Look Inside › Edit Code).').classes('sm-secondary text-sm')
        current = chosen()['id']
        with ui.column().classes('sm-env-list w-full gap-0'):
            for env in envs:
                with ui.row().classes('sm-env-row w-full items-center no-wrap gap-0'):
                    with ui.row().classes('sm-env-pick grow items-center no-wrap gap-3 min-w-0') \
                            .on('click', lambda env=env: pick(env)):
                        on = env['id'] == current
                        ui.icon('sym_r_check_circle' if on else 'sym_r_radio_button_unchecked') \
                            .classes('sm-env-check' + (' sm-env-on' if on else ''))
                        with ui.column().classes('gap-0 min-w-0'):
                            ui.label(env['name']).classes('text-[16px] font-medium truncate')
                            ui.label(describe(env, _looked.get(env['id']))).classes('sm-secondary text-[13px] truncate')
                    ui.button('Libraries', on_click=lambda env=env: go(env['id'])) \
                        .props('flat dense no-caps icon-right=sym_r_chevron_right').classes('sm-env-more')
        ui.button('New Environment', icon='sym_r_add', on_click=lambda: go('new')) \
            .props('unelevated rounded no-caps').classes('self-start')
        unknown = [env for env in envs if env['id'] not in _looked]
        if unknown:
            asyncio.ensure_future(look_all(unknown))

    async def look_all(envs: list[dict]) -> None:
        await asyncio.gather(*(run.io_bound(look, env) for env in envs))
        if not dialog.is_deleted and state['view'] == 'list' and not state['busy']:
            draw()

    def pick(env: dict) -> None:
        choose(env['id'])
        draw()

    def draw_new() -> None:
        form = state.setdefault('new', {'name': '', 'linked': True, 'extra': state['adding']})
        name = ui.input('Name', placeholder='like “vision” or “my experiments”', value=form['name']) \
            .props('outlined autofocus').classes('w-full')
        name.on_value_change(lambda e: form.update(name=e.value))
        linked = ui.switch('Start with StudyMap’s libraries', value=form['linked'],
                           on_change=lambda e: form.update(linked=e.value))
        ui.label('PyTorch on the GPU and everything a run needs, without downloading it again. Turn it off for an '
                 'empty Python, to fill yourself.').classes('sm-secondary text-[13px] -mt-2 ml-12')
        extra = ui.input('Libraries to add (optional)', placeholder='like einops timm', value=form['extra']) \
            .props('outlined').classes('w-full')
        extra.on_value_change(lambda e: form.update(extra=e.value))
        if state['adding']:
            ui.label('StudyMap’s own Python stays as it is, so the app keeps working: make an environment of yours '
                     'for it.').classes('sm-tertiary text-xs')
        make = ui.button('Create', on_click=lambda: create_it(name.value, linked.value, extra.value)) \
            .props('unelevated rounded no-caps').classes('self-start')
        make.set_enabled(not state['busy'])
        for field in (name, linked, extra):
            field.set_enabled(not state['busy'])
        log_box()

    async def create_it(name: str, linked: bool, extra: str) -> None:
        if not name.strip():
            ui.notify('Give it a name first.')
            return
        state.update(busy=True, failed=False, log=[])
        draw()
        say('Making the environment…')
        env = await create(name, linked, say)
        if env and requirements(extra):
            await add(env, requirements(extra), say)
        state['busy'] = False
        if env is None:
            state['failed'] = True
            draw()
            return
        choose(env['id'])
        await run.io_bound(look, env, True)
        go(env['id'])
        ui.notify(f'“{env["name"]}” is ready, and runs use it now.', type='positive')

    def draw_env(env: dict) -> None:
        info = _looked.get(env['id'])
        if info is None:
            ui.spinner(size='lg').classes('self-center my-6')
            asyncio.ensure_future(look_then_draw(env))
            return
        with ui.row().classes('sm-folder w-full items-center no-wrap gap-3'):
            ui.icon('sym_r_deployed_code').classes('sm-folder-icon')
            with ui.column().classes('gap-0 grow min-w-0'):
                ui.label(describe(env, info)).classes('text-[15px] truncate')
                ui.label(env['folder']).classes('sm-tertiary text-xs break-all')
            ui.button(icon='sym_r_folder_open', on_click=lambda: desktop.show_folder(Path(env['folder']))) \
                .props('flat round dense').tooltip(f'Show in {desktop.FILES_APP}')
        if chosen()['id'] != env['id']:
            ui.button('Use for Running', icon='sym_r_check', on_click=lambda: (choose(env['id']), draw())) \
                .props('unelevated rounded no-caps').classes('self-start').set_enabled(not state['busy'])
        else:
            ui.label('Runs use this one.').classes('sm-tag self-start')
        if info['error']:
            ui.label(info['error']).classes('sm-error-box w-full')
        elif info['missing']:
            with ui.row().classes('sm-env-missing w-full items-center no-wrap gap-3'):
                ui.icon('sym_r_info').classes('text-[20px]')
                ui.label('To run boards it also needs ' + ', '.join(_bare(name) for name in info['missing']) + '.') \
                    .classes('grow text-sm')
                if can_change(env):
                    ui.button('Add Them', on_click=lambda: change(env, 'add', info['missing'])) \
                        .props('unelevated rounded dense no-caps').set_enabled(not state['busy'])
        if can_change(env):
            with ui.row().classes('w-full items-center no-wrap gap-2'):
                wanted = ui.input(placeholder='Libraries to add, like einops timm', value=state['adding']) \
                    .props('outlined dense').classes('grow')
                wanted.on_value_change(lambda e: state.update(adding=e.value))
                wanted.on('keydown.enter', lambda: change(env, 'add', requirements(wanted.value)))
                ui.button('Add', icon='sym_r_download', on_click=lambda: change(env, 'add', requirements(wanted.value))) \
                    .props('unelevated rounded no-caps').set_enabled(not state['busy'])
        else:
            ui.label('StudyMap’s own libraries stay as they are, so the app keeps working. To add your own, make a '
                     'New Environment: it can start with these.').classes('sm-live-hint')
        log_box()
        libs = info['libs']
        own = [lib for lib in libs if lib['own']]
        shared = [lib for lib in libs if not lib['own']]
        if len(libs) > 12:
            ui.input(placeholder='Find a library', value=state['filter'],
                     on_change=lambda e: (state.update(filter=e.value), lib_list.refresh())) \
                .props('outlined dense clearable').classes('w-full').props('debounce=200')

        @ui.refreshable
        def lib_list() -> None:
            needle = (state['filter'] or '').lower()
            shown = [lib for lib in own if needle in lib['name'].lower()]
            ui.label(f'{"Your libraries" if env["linked"] else "Libraries"} ({len(own)})').classes('sm-panel-caption')
            with ui.column().classes('sm-env-list w-full gap-0'):
                if not shown:
                    ui.label('None yet.' if not needle else 'None match.').classes('sm-tertiary text-sm px-4 py-3')
                for lib in shown[:400]:
                    with ui.row().classes('sm-env-lib w-full items-center no-wrap gap-2'):
                        ui.label(lib['name']).classes('grow truncate')
                        ui.label(lib['version']).classes('sm-tertiary text-[13px] font-mono')
                        if can_change(env):
                            ui.button(icon='sym_r_close', on_click=lambda lib=lib: change(env, 'remove', [lib['name']])) \
                                .props('flat round dense size=sm color=grey-6').tooltip('Remove') \
                                .set_enabled(not state['busy'])
            if shared:
                matching = [lib for lib in shared if needle in lib['name'].lower()]
                with ui.expansion(f'From StudyMap ({len(shared)})').classes('sm-env-shared w-full'):
                    ui.label('Linked from StudyMap’s own Python. Adding a newer version here uses yours instead.') \
                        .classes('sm-tertiary text-xs')
                    for lib in matching[:400]:
                        with ui.row().classes('sm-env-lib w-full items-center no-wrap gap-2'):
                            ui.label(lib['name']).classes('grow truncate')
                            ui.label(lib['version']).classes('sm-tertiary text-[13px] font-mono')

        lib_list()
        if env['where'] == 'yours':
            ui.button('Delete Environment', icon='sym_r_delete', on_click=lambda: delete_it(env)) \
                .props('flat rounded no-caps color=negative').classes('self-start mt-2').set_enabled(not state['busy'])

    async def look_then_draw(env: dict) -> None:
        await run.io_bound(look, env)
        if not dialog.is_deleted and state['view'] == env['id']:
            draw()

    async def change(env: dict, how: str, names: list[str]) -> None:
        if state['busy'] or not names:
            return
        if how == 'remove' and not await _sure(f'Remove {", ".join(names)}?',
                                               'Blocks that import it stop working in this environment.', 'Remove'):
            return
        state.update(busy=True, failed=False, log=[])
        draw()
        ok = await (add if how == 'add' else remove)(env, names, say)
        await run.io_bound(look, env, True)
        state['busy'] = False
        if ok:
            state['adding'] = ''
            state['log'] = []
            ui.notify(f'{"Added" if how == "add" else "Removed"} {", ".join(names)}.', type='positive')
        else:
            state['failed'] = True
        if not dialog.is_deleted:
            draw()

    async def delete_it(env: dict) -> None:
        if await _sure(f'Delete “{env["name"]}”?', 'Its libraries go too. Your boards and code stay.', 'Delete'):
            await run.io_bound(delete, env)
            go('list')

    draw()
    dialog.open()
    await dialog
    dialog.delete()
