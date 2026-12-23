import asyncio
import json
import re
import struct

import asyncssh
import pytest

import storage
import tablet

EVENT = struct.Struct('<qqHHi')


class FakeTablet(asyncssh.SSHServer):
    """A reMarkable with Developer Mode on: root's password is 'secret' until StudyMap's key is added."""
    keys: set[str] = set()

    def begin_auth(self, username: str) -> bool:
        return True

    def password_auth_supported(self) -> bool:
        return True

    def validate_password(self, username: str, password: str) -> bool:
        return username == 'root' and password == 'secret'

    def public_key_auth_supported(self) -> bool:
        return True

    def validate_public_key(self, username: str, key: asyncssh.SSHKey) -> bool:
        return key.export_public_key().decode().split()[1] in self.keys


async def shell(process) -> None:
    command = process.command
    if 'authorized_keys' in command:
        FakeTablet.keys.add(re.search(r"echo '\S+ (\S+)", command)[1])
    elif command == 'cat /proc/bus/input/devices':
        process.stdout.write(b'N: Name="Elan touch"\nH: Handlers=event3\n\n'
                             b'N: Name="Elan marker input"\nH: Handlers=kbd event2\n\n')
    elif command == 'cat /dev/input/event2':  # a stroke from the top left corner to the middle of the page
        pen = [(1, 330, 1), (3, 0, 0), (3, 1, 0), (3, 24, 2000), (0, 0, 0), (3, 0, 5590), (3, 1, 7670), (0, 0, 0),
               (1, 330, 0), (3, 24, 0), (0, 0, 0)]
        process.stdout.write(b''.join(EVENT.pack(0, 0, *event) for event in pen))
        await asyncio.sleep(30)  # the pen stays open
    process.exit(0)


@pytest.fixture
def device(tmp_path, monkeypatch):
    """The tablet's files: a notebook open on its 2nd page. StudyMap's own files go to tmp_path/app."""
    monkeypatch.setattr(storage, 'DATA', tmp_path / 'notes')
    monkeypatch.setattr(storage, 'APP_FOLDER', tmp_path / 'app')
    monkeypatch.setattr(storage, 'CONFIG', tmp_path / 'app' / 'config.json')
    for name, place in {'KEY': 'tablet_key', 'HOSTS': 'tablet_known_hosts', 'MIRROR': 'tablet'}.items():
        monkeypatch.setattr(tablet, name, tmp_path / 'app' / place)
    monkeypatch.setattr(tablet, 'state', {**tablet.state, 'doc': '', 'ready': False})
    monkeypatch.setattr(tablet, 'listeners', {'status': set(), 'page': set(), 'ink': set()})
    notebooks = tmp_path / 'device' / tablet.XOCHITL.lstrip('/')
    (notebooks / 'violin').mkdir(parents=True)
    (notebooks / 'violin.metadata').write_text(json.dumps({'visibleName': 'Violin', 'type': 'DocumentType',
                                                           'lastOpened': '1700000000000'}))
    (notebooks / 'violin.content').write_text(json.dumps({'fileType': 'notebook', 'cPages': {
        'lastOpened': {'value': 'p2'}, 'pages': [{'id': 'p1', 'idx': {'value': 'ba'}},
                                                  {'id': 'p2', 'idx': {'value': 'bb'}}]}}))
    for page in ('p1', 'p2'):
        (notebooks / 'violin' / f'{page}.rm').write_bytes(b'strokes')
    return tmp_path / 'device'


def test_the_tablet_is_set_up_once_then_its_pages_and_pen_come_through(device):
    ink = []

    async def use_the_tablet() -> None:
        server = await asyncssh.create_server(
            FakeTablet, '127.0.0.1', 0, server_host_keys=[asyncssh.generate_private_key('ssh-ed25519')],
            process_factory=shell, encoding=None,
            sftp_factory=lambda channel: asyncssh.SFTPServer(channel, chroot=str(device).encode()))
        address = f'127.0.0.1:{server.sockets[0].getsockname()[1]}'
        assert 'said no' in await tablet.set_up(address, 'wrong')
        assert await tablet.set_up(address, 'secret') == ''
        assert tablet.addresses() == [address] and tablet.configured()
        tablet.listeners['ink'].add(ink.extend)
        async with await tablet._connect(address) as connection:  # with the key; the tablet's key is checked
            staying = asyncio.create_task(tablet._stay(connection))
            for _ in range(200):
                if tablet.state['ready'] and ink:
                    break
                await asyncio.sleep(0.05)
            staying.cancel()
        server.close()

    asyncio.run(use_the_tablet())
    assert (tablet.state['name'], tablet.state['n']) == ('Violin', 2)  # what is open on the tablet
    assert (tablet.MIRROR / 'violin' / 'p2.rm').read_bytes() == b'strokes'
    assert ink == [[1, 0.0, 0.0, 2000], [1, 810.0, 1080.0, 2000]]  # on the Paper Pro's 1620 x 2160 screen
