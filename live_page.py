"""The page open on the reMarkable tablet, shown live (static/live.js)."""
from nicegui.element import Element


class LivePage(Element, component='static/live.js'):

    def __init__(self) -> None:
        super().__init__()
        self._props.update(url='', width=1620, height=2160)

    def show(self, url: str, width: int, height: int) -> None:
        """The page as the tablet saved it. Quick strokes drawn before are now part of it."""
        self._props.update(url=url, width=width, height=height)
        self.update()
        self.run_method('clear')

    def ink(self, batch: list[list]) -> None:
        self.run_method('ink', batch)
