from PIL import Image, ImageDraw

import screen_share

BACKGROUND = (249, 246, 241)  # the reMarkable app's window


def test_the_tablets_screen_is_found_inside_the_screen_share_window():
    window = Image.new('RGB', (1800, 1340), BACKGROUND)
    draw = ImageDraw.Draw(window)
    draw.rectangle((45, 45, 340, 85), fill=(40, 35, 30))  # the reMarkable logo
    draw.rectangle((396, 0, 1400, 1339), fill='white', outline='black', width=4)  # the tablet's screen, framed
    draw.line((600, 300, 900, 500), fill='black', width=6)  # handwriting
    draw.rectangle((1330, 70, 1400, 140), fill='black')  # the tablet's toolbar, at its edge
    left, top, right, bottom = screen_share.find_screen(window)
    assert 398 <= left <= 404 and 0 <= top <= 6 and 1392 <= right <= 1398 and 1333 <= bottom <= 1340


def test_nothing_is_found_while_the_share_waits_to_be_accepted():
    window = Image.new('RGB', (1800, 1340), BACKGROUND)
    draw = ImageDraw.Draw(window)
    draw.text((700, 540), 'Screen Share', fill='black')
    draw.rectangle((780, 660, 990, 715), outline='black', width=2)  # Cancel
    draw.rectangle((1010, 660, 1220, 715), fill=(50, 45, 40))  # Accept
    assert screen_share.find_screen(window) is None
