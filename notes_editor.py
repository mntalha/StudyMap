"""The notes editor (static/notes.js): notes you write in directly, saved as Markdown."""
from nicegui.element import Element


class NotesEditor(Element, component='static/notes.js', esm={'studymap-crepe': 'crepe'}):
    """Events: 'change' (the Markdown, a moment after typing stops) and 'uploaded' (a picture's file name)."""

    def __init__(self, markdown: str, path: str, upload_url: str, token: str, placeholder: str = '') -> None:
        super().__init__()
        self._props.update(markdown=markdown, path=path, uploadUrl=upload_url, token=token, placeholder=placeholder)

    def set_markdown(self, markdown: str) -> None:
        """Show notes that changed elsewhere (the AI, Undo). They are not saved back."""
        self.run_method('setMarkdown', markdown)

    async def flush(self) -> None:
        """Save what is being typed right now."""
        await self.run_method('flush')

    async def selection(self) -> str:
        return await self.run_method('selection') or ''
