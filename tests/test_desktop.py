import sys
from pathlib import Path

import desktop


def test_a_mac_gets_studymap_app_that_opens_it_with_its_own_python(tmp_path):
    app = desktop.mac_app(tmp_path, python=Path('/Users/me/StudyMap/.venv/bin/python'))
    script = (app / 'Contents' / 'MacOS' / 'StudyMap').read_text(encoding='utf-8')
    assert script.startswith('#!/bin/sh') and "exec '/Users/me/StudyMap/.venv/bin/python'" in script.replace('\\', '/')
    assert 'main.py' in script and str(desktop.LOG.name) in script
    plist = (app / 'Contents' / 'Info.plist').read_text(encoding='utf-8')
    assert '<string>StudyMap</string>' in plist and 'CFBundleShortVersionString' in plist
    assert (app / 'Contents' / 'Resources' / 'StudyMap.icns').read_bytes()[:4] == b'icns'
    if sys.platform != 'win32':
        assert (app / 'Contents' / 'MacOS' / 'StudyMap').stat().st_mode & 0o111  # it can run
