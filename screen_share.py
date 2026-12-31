"""Your reMarkable's screen, live, through Screen Share in the reMarkable app on this computer (Windows).

On the tablet: open a notebook, Share › Present with Screen Share, then Accept in the reMarkable app. The app shows the
tablet's screen in its "Screen Share" window; StudyMap copies the tablet's screen out of that window a few times a
second: straight from the display while the window can be seen, else from the window itself (when it is behind other
windows; not when it is minimized). No Developer Mode needed.
"""
import ctypes
import hashlib
import io
import os
import sys
import threading
from pathlib import Path

from PIL import Image

TITLE = 'screen share'  # the reMarkable app's window that shows the tablet
PROGRAM = 'remarkable.exe'

state = {'on': False, 'minimized': False, 'covered': False, 'n': 0, 'size': (0, 0)}  # n counts new frames
_lock = threading.Lock()
_latest: dict = {'image': None, 'jpeg': b''}
_box: dict = {'hwnd': None, 'size': None, 'box': None, 'checks': 0}
_last_look = ''

if os.name == 'nt':
    from ctypes import wintypes as w
    _user32, _gdi32, _kernel32 = ctypes.windll.user32, ctypes.windll.gdi32, ctypes.windll.kernel32
    _ENUM = ctypes.WINFUNCTYPE(ctypes.c_bool, w.HWND, w.LPARAM)
    _user32.WindowFromPoint.argtypes = [w.POINT]
    _user32.WindowFromPoint.restype = w.HWND
    _user32.GetAncestor.restype = w.HWND

    class _Bitmap(ctypes.Structure):
        _fields_ = [('biSize', w.DWORD), ('biWidth', w.LONG), ('biHeight', w.LONG), ('biPlanes', w.WORD),
                    ('biBitCount', w.WORD), ('biCompression', w.DWORD), ('biSizeImage', w.DWORD),
                    ('biXPelsPerMeter', w.LONG), ('biYPelsPerMeter', w.LONG), ('biClrUsed', w.DWORD),
                    ('biClrImportant', w.DWORD)]


def _program(hwnd) -> str:
    pid = w.DWORD()
    _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    process = _kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not process:
        return ''
    try:
        name = ctypes.create_unicode_buffer(1024)
        size = w.DWORD(1024)
        return Path(name.value).name.lower() if _kernel32.QueryFullProcessImageNameW(process, 0, name, ctypes.byref(size)) else ''
    finally:
        _kernel32.CloseHandle(process)


def find_window():
    """The reMarkable app's Screen Share window, or None."""
    if os.name != 'nt':
        return None
    found = []
    title = ctypes.create_unicode_buffer(256)

    def look(hwnd, _):
        # InternalGetWindowText never waits for the window's program, so an app that hangs can't stop StudyMap
        if _user32.IsWindowVisible(hwnd) and _user32.InternalGetWindowText(hwnd, title, 256) \
                and TITLE in title.value.lower() and _program(hwnd) == PROGRAM:
            found.append(hwnd)
        return True

    _user32.EnumWindows(_ENUM(look), 0)
    return found[0] if found else None


def _pixels(source, x: int, y: int, width: int, height: int, window=None) -> Image.Image | None:
    """Copy a rectangle of a device context: of the window itself (window given) or of the display."""
    memory = _gdi32.CreateCompatibleDC(source)
    bitmap = _gdi32.CreateCompatibleBitmap(source, width, height)
    _gdi32.SelectObject(memory, bitmap)
    try:
        if window is not None:
            if not _user32.PrintWindow(window, memory, 3):  # client area, including what the GPU draws
                return None
        elif not _gdi32.BitBlt(memory, 0, 0, width, height, source, x, y, 0x00CC0020):  # SRCCOPY
            return None
        header = _Bitmap(ctypes.sizeof(_Bitmap), width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
        pixels = ctypes.create_string_buffer(width * height * 4)
        _gdi32.GetDIBits(memory, bitmap, 0, height, pixels, ctypes.byref(header), 0)
    finally:
        _gdi32.DeleteObject(bitmap)
        _gdi32.DeleteDC(memory)
    return Image.frombuffer('RGBA', (width, height), pixels, 'raw', 'BGRA', 0, 1).convert('RGB')


def _grab(hwnd) -> Image.Image | None:
    """What the window shows, in its real pixels, even when it is behind other windows."""
    rect = w.RECT()
    old = _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))  # per monitor: real pixels, not scaled
    try:
        _user32.GetClientRect(hwnd, ctypes.byref(rect))
        if rect.right < 50 or rect.bottom < 50:
            return None
        window = _user32.GetDC(hwnd)
        try:
            return _pixels(window, 0, 0, rect.right, rect.bottom, hwnd)
        finally:
            _user32.ReleaseDC(hwnd, window)
    finally:
        _user32.SetThreadDpiAwarenessContext(old)


def _from_display(hwnd, box: tuple[int, int, int, int]) -> Image.Image | None:
    """The box of the window, copied from the display, if nothing covers it there (else None)."""
    old = _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    try:
        corner = w.POINT(0, 0)
        _user32.ClientToScreen(hwnd, ctypes.byref(corner))
        left, top, right, bottom = box[0] + corner.x, box[1] + corner.y, box[2] + corner.x, box[3] + corner.y
        middle_x, middle_y = (left + right) // 2, (top + bottom) // 2
        for x, y in ((left + 8, top + 8), (right - 8, top + 8), (left + 8, bottom - 8), (right - 8, bottom - 8),
                     (middle_x, middle_y), (middle_x, top + 8), (middle_x, bottom - 8)):
            if _user32.GetAncestor(_user32.WindowFromPoint(w.POINT(x, y)), 2) != hwnd:  # GA_ROOT
                return None
        display = _user32.GetDC(None)
        try:
            return _pixels(display, left, top, right - left, bottom - top)
        finally:
            _user32.ReleaseDC(None, display)
    finally:
        _user32.SetThreadDpiAwarenessContext(old)


def find_screen(picture: Image.Image) -> tuple[int, int, int, int] | None:
    """Where the tablet's screen is in the Screen Share window (left, top, right, bottom): the big rectangle that
    isn't the window's plain background. None if there is none (the share hasn't started)."""
    step = max(1, picture.width // 240)
    small = picture.resize((picture.width // step, picture.height // step), Image.Resampling.NEAREST)
    width, height = small.size
    pixels = small.load()
    corners = [pixels[1, 1], pixels[width - 2, 1], pixels[1, height - 2], pixels[width - 2, height - 2]]
    background = max(set(corners), key=corners.count)
    differs = [[max(abs(a - b) for a, b in zip(pixels[x, y], background)) > 4 for x in range(width)]
               for y in range(height)]

    def longest(flags: list[bool]) -> tuple[int, int] | None:
        best, start = None, None
        for n, flag in enumerate([*flags, False]):
            if flag and start is None:
                start = n
            elif not flag and start is not None:
                if best is None or n - start > best[1] - best[0]:
                    best = (start, n)
                start = None
        return best

    columns = longest([sum(differs[y][x] for y in range(height)) > height * 0.5 for x in range(width)])
    if not columns:
        return None
    left, right = columns
    rows = longest([sum(differs[y][left:right]) > (right - left) * 0.6 for y in range(height)])
    if not rows:
        return None
    top, bottom = rows
    box_width, box_height = right - left, bottom - top
    if box_height < height * 0.4 or not 0.45 < box_width / box_height < 2.2:  # a tablet screen, portrait or landscape
        return None
    box = [left * step, top * step, min(picture.width, right * step), min(picture.height, bottom * step)]
    full = picture.load()
    middle_x, middle_y = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2

    def dark(x: int, y: int) -> bool:
        return sum(full[x, y]) < 300

    for _ in range(step + 12):  # step inside the dark frame around the tablet's screen
        moved = False
        if box[0] < middle_x and (dark(box[0], middle_y) or not _inside(full[box[0], middle_y], background)):
            box[0] += 1
            moved = True
        if box[2] - 1 > middle_x and (dark(box[2] - 1, middle_y) or not _inside(full[box[2] - 1, middle_y], background)):
            box[2] -= 1
            moved = True
        if box[1] < middle_y and (dark(middle_x, box[1]) or not _inside(full[middle_x, box[1]], background)):
            box[1] += 1
            moved = True
        if box[3] - 1 > middle_y and (dark(middle_x, box[3] - 1) or not _inside(full[middle_x, box[3] - 1], background)):
            box[3] -= 1
            moved = True
        if not moved:
            break
    return tuple(box)


def _inside(pixel, background) -> bool:
    """Not the window's background."""
    return max(abs(a - b) for a, b in zip(pixel, background)) > 4


def _client_size(hwnd) -> tuple[int, int]:
    rect = w.RECT()
    old = _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    try:
        _user32.GetClientRect(hwnd, ctypes.byref(rect))
    finally:
        _user32.SetThreadDpiAwarenessContext(old)
    return rect.right, rect.bottom


def look() -> str:
    """Check the Screen Share window once; keep its newest frame. Returns 'frame' (a new frame), 'same', 'state'
    (it started, stopped, was minimized or covered) or 'off'."""
    global _last_look
    hwnd = find_window()
    on = hwnd is not None
    minimized = bool(on and _user32.IsIconic(hwnd))
    box, screen, covered = None, None, False
    if on and not minimized:
        size = _client_size(hwnd)
        _box['checks'] += 1
        if (_box['hwnd'], _box['size']) != (hwnd, size) or _box['box'] is None or _box['checks'] % 12 == 0:
            whole = _grab(hwnd)  # where the tablet's screen is in the window, found again now and then
            _box.update(hwnd=hwnd, size=size, box=find_screen(whole) if whole is not None else None)
        box = _box['box']
        if box is not None:
            screen = _from_display(hwnd, box)  # what you see on the display is always the newest
            covered = screen is None
            if covered:
                whole = _grab(hwnd)
                screen = whole.crop(box) if whole is not None and whole.size == size else None
    sharing = on and (minimized or box is not None)
    changed_state = (sharing, minimized, covered) != (state['on'], state['minimized'], state['covered'])
    state.update(on=sharing, minimized=minimized, covered=covered)
    if screen is None:
        if not sharing:
            _box.update(hwnd=None, size=None, box=None)
        return 'state' if changed_state else 'off'
    fingerprint = hashlib.md5(screen.resize((150, 200)).tobytes(), usedforsecurity=False).hexdigest()
    if fingerprint == _last_look and not changed_state:
        return 'same'
    _last_look = fingerprint
    output = io.BytesIO()
    screen.save(output, 'JPEG', quality=88)
    with _lock:
        _latest.update(image=screen, jpeg=output.getvalue())
        state.update(n=state['n'] + 1, size=screen.size)
    return 'state' if changed_state else 'frame'


def jpeg() -> bytes:
    with _lock:
        return _latest['jpeg']


def picture() -> Image.Image | None:
    """The newest frame (for the AI)."""
    with _lock:
        return _latest['image']


def restore() -> None:
    """Un-minimize the Screen Share window, without bringing it to the front."""
    hwnd = find_window()
    if hwnd:
        _user32.ShowWindow(hwnd, 4)  # SW_SHOWNOACTIVATE


def supported() -> bool:
    return os.name == 'nt' and sys.getwindowsversion().build >= 9600  # PrintWindow with GPU content: Windows 8.1+
