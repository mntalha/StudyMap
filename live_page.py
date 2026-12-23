"""The page you are writing on, on the reMarkable (static/live.js)."""
from nicegui.element import Element


class LivePage(Element, component='static/live.js'):

    def __init__(self) -> None:
        super().__init__()
        self._props.update(url='', blank='')

    def show(self, url: str, blank: str = '') -> None:
        """The page as saved (its picture), or an empty sheet that says `blank`."""
        if (url, blank) != (self._props['url'], self._props['blank']):
            self._props.update(url=url, blank=blank)
            self.update()

    def ink(self, batch: list[list]) -> None:
        self.run_method('ink', batch)
