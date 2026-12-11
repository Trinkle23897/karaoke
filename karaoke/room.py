"""One persistent karaoke room, with a playlist independent of preparation jobs."""
import asyncio
import hashlib
import json
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlencode
from uuid import uuid4

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .cache import can_restore_video, playback_state, valid_artifact
from .job_schema import JobRequest, download_backoff, playback_version, thumbnail_url

PRESETS = {
    'instrumental': dict(instrumental=1., backing_vocals=0., lead_vocals=0.),
    'karaoke': dict(instrumental=1., backing_vocals=1., lead_vocals=0.),
    'original': dict(instrumental=1., backing_vocals=1., lead_vocals=1.),
}


def artifact_url(job_id, name, artifact):
    url = f'/v1/jobs/{job_id}/artifacts/{name}'
    return url + ('?' + urlencode({'v': artifact['sha256']}) if artifact.get('sha256') else '')


class StemLevels(BaseModel):
    model_config = ConfigDict(extra='forbid')
    instrumental: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    backing_vocals: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    lead_vocals: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)


class RoomCommand(BaseModel):
    model_config = ConfigDict(extra='forbid')
    room_id: str | None = None
    action: Literal['play', 'pause', 'seek', 'next', 'select', 'remove', 'finish', 'record_played', 'reorder', 'mix', 'levels', 'pitch', 'ready', 'buffering', 'retry', 'reprepare']
    entry_id: str | None = None
    position: float = Field(default=0, ge=0, allow_inf_nan=False)
    order: list[str] | None = None
    revision: int | None = None
    playback_started_at: float | None = Field(default=None, allow_inf_nan=False)
    mix: Literal['karaoke', 'instrumental', 'original'] | None = None
    levels: StemLevels | None = None
    pitch_semitones: int | None = Field(default=None, ge=-6, le=6, strict=True)


REMOTE_ID = r'^[\w.:-]{1,80}$'
# A display's own secret; its public ID is derived from it, so a remote that
# can see the ID can neither report as that display nor take the ID over. The
# key travels only in a registration body. The cookie identifies the browser,
# while the session and registration number distinguish successive owners.
REMOTE_KEY = r'^[\w-]{16,80}$'
REMOTE_COOKIE = 'karaoke_display'
COMMAND_ID = r'^[\w.-]{1,60}:[1-9][0-9]{0,15}$'


def remote_id(key):
    return hashlib.sha256(key.encode()).hexdigest()[:32]


class RemoteCommand(BaseModel):
    """Absolute values only: delivering a command twice must not toggle twice."""
    model_config = ConfigDict(extra='forbid')
    command_id: str = Field(pattern=COMMAND_ID)
    session: str = Field(pattern=REMOTE_ID)
    selection: int = Field(ge=0, strict=True)
    revision: int = Field(ge=0, strict=True)
    action: Literal['play', 'pause', 'restart', 'next', 'remove', 'seek', 'skip_intro', 'lead', 'pitch']
    entry_id: str | None = Field(default=None, max_length=80)
    remove_id: str | None = Field(default=None, min_length=1, max_length=80)
    position: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    level: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    pitch_semitones: int | None = Field(default=None, ge=-6, le=6, strict=True)
    # The song was still preparing when skipped: skip it, do not record it as sung.
    waiting: bool = False

    @model_validator(mode='after')
    def complete(self):
        # Waiting to sing has no song: play keeps waiting, pause stops, and the
        # lead level carries over. The display refuses each once a song arrives.
        if self.entry_id is None and self.action not in ('play', 'pause', 'lead', 'remove'):
            raise ValueError('entry_id is required')
        value = dict(seek='position', lead='level', pitch='pitch_semitones', remove='remove_id').get(self.action)
        if value and getattr(self, value) is None:
            raise ValueError(f'{value} is required')
        return self


class RemoteResult(BaseModel):
    model_config = ConfigDict(extra='forbid')
    command_id: str = Field(pattern=COMMAND_ID)
    status: Literal['applied', 'stale', 'expired', 'locked', 'unavailable', 'passed', 'failed', 'timeout']


class LocalRevisions(BaseModel):
    model_config = ConfigDict(extra='forbid')
    transport: int = Field(ge=0, strict=True)
    lead: int = Field(ge=0, strict=True)
    pitch: int = Field(ge=0, strict=True)


class RemoteState(BaseModel):
    model_config = ConfigDict(extra='forbid')
    session: str = Field(pattern=REMOTE_ID)
    seq: int = Field(ge=0)
    selection: int = Field(ge=0, strict=True)
    revisions: LocalRevisions
    # The display's intent, apart from whether its browser can make sound now.
    playing: bool = False
    phase: Literal['locked', 'idle', 'waiting', 'loading', 'playing', 'paused', 'error']
    entry_id: str | None = Field(default=None, max_length=80)
    job_id: str | None = Field(default=None, max_length=80)
    entry_status: str | None = Field(default=None, max_length=32)
    position: float = Field(ge=0, allow_inf_nan=False)
    started_at: float | None = Field(default=None, allow_inf_nan=False)
    lead: float = Field(ge=0, le=1, allow_inf_nan=False)
    lead_restore: float = Field(ge=0, le=1, allow_inf_nan=False)
    pitch: int = Field(ge=-6, le=6)
    intro_start: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    all_skipped: bool = False
    queue_pending: bool = False
    results: list[RemoteResult] = Field(default=[], max_length=32)


class RemoteRegister(BaseModel):
    model_config = ConfigDict(extra='forbid')
    key: str = Field(pattern=REMOTE_KEY)
    instance: str = Field(pattern=REMOTE_ID)
    generation: int = Field(gt=0, strict=True)
    session: str = Field(pattern=REMOTE_ID)
    name: str = Field(default='播放屏', min_length=1, max_length=40)


class RemoteSession(BaseModel):
    model_config = ConfigDict(extra='forbid')
    session: str = Field(pattern=REMOTE_ID)


class AddSong(BaseModel):
    model_config = ConfigDict(extra='forbid')
    room_id: str | None = None
    url: str | None = Field(default=None, max_length=2048)
    job_id: str | None = None
    title: str | None = Field(default=None, max_length=200)
    source_title: str | None = Field(default=None, max_length=500)
    source_thumbnail: str | None = Field(default=None, max_length=4096)
    force: bool = False
    if_absent: bool = False


class Updates:
    """Subscribers need the latest state, not an unbounded log of old snapshots."""
    def __init__(self):
        self.subscribers = set()
        self.generation = 0

    def publish(self):
        self.generation += 1
        for queue in tuple(self.subscribers):
            if queue.empty():
                queue.put_nowait(True)

    async def events(self, snapshot, queue=None):
        # A caller's own queue lets it wake this one stream without a broadcast.
        queue = asyncio.Queue(maxsize=1) if queue is None else queue
        self.subscribers.add(queue)
        try:
            while True:
                for chunk in snapshot():
                    yield chunk
                while True:
                    try:
                        # Keep the timeout on this stream task. wait_for would
                        # create and wake another task per viewer per update.
                        async with asyncio.timeout(15):
                            await queue.get()
                        break
                    except TimeoutError:
                        yield 'event: ping\ndata: {}\n\n'
        finally:
            self.subscribers.discard(queue)


class RoomFeed:
    """Build and encode shared state once per change, not once per viewer."""
    def __init__(self, room):
        self.room = room
        self.stream = str(uuid4())
        self.generation = None
        self.data = {}

    @staticmethod
    def encode(value):
        return json.dumps(value, ensure_ascii=False, separators=(',', ':'))

    def recheck_media(self, job_id):
        # File damage outside the worker doesn't generate a job update. Wake
        # viewers once if a rejected read invalidates the advertised song.
        if self.generation != self.room.updates.generation:
            return
        if any(row.get('job_id') == job_id and row['status'] == 'completed'
               for key in ('entries', 'library') for row in self.data[key]):
            job = self.room.store.read(job_id)
            if not job or playback_state(self.room.store.root/job_id, job)['status'] != 'completed':
                self.room.updates.publish()

    def frame(self, previous, job_id=None):
        generation = self.room.updates.generation
        if previous == generation:
            return ()  # Woken for something else; this viewer already has the room.
        if generation != self.generation:
            data = self.room.snapshot()
            data.pop('server_time')
            common = {key: data.pop(key) for key in ('stream', 'sequence')}
            changes, collections = {}, {}
            for key, value in data.items():
                old = self.data.get(key)
                if old == value:
                    continue
                if key in ('entries', 'history', 'library') and old is not None:
                    before, after = ({item['id']: item for item in rows} for rows in (old, value))
                    # Legacy history can contain duplicate IDs. Replace that list.
                    if len(before) == len(old) and len(after) == len(value):
                        added = len(value) - len(old)
                        if key == 'history' and added > 0 and value[added:] == old:
                            collections[key] = dict(upsert=value[:added], remove=[], prepend=True)
                            continue
                        delta = dict(upsert=[item for ident, item in after.items() if before.get(ident) != item],
                                     remove=[ident for ident in before if ident not in after])
                        if list(before) != list(after):
                            delta['order'] = list(after)
                        collections[key] = delta
                        continue
                changes[key] = value
            self.base = self.generation
            self.data = data
            self.generation = generation
            self.personal = {}
            self.full = None
            self.delta = ('event: room_patch\ndata: ' + self.encode(dict(common, base=self.base, changes=changes, collections=collections))[:-1]).encode()
        if job_id not in self.personal:
            self.personal[job_id] = self.encode(self.room.describe(dict(id=job_id, job_id=job_id))) if job_id else 'null'
        # A slow/new viewer gets a full snapshot; never apply a delta across a gap.
        if previous is not None and previous == self.base:
            body = self.delta
        else:
            if self.full is None:
                full = dict(self.data, stream=self.stream, sequence=generation)
                self.full = ('event: room\ndata: ' + self.encode(full)[:-1]).encode()
            body = self.full
        # Yield the shared body separately: concatenating it would retain one
        # full-library string for every slow connection until its next write.
        return (body, f',"server_time":{time.time()},"playback_entry":{self.personal[job_id]}}}\n\n'.encode())


@dataclass
class RemoteDisplay:
    session: str
    name: str
    ident: str = ''
    token: str = ''
    streams: set = field(default_factory=set)
    mailbox: list = field(default_factory=list)
    submitted: dict = field(default_factory=dict)
    through: int = 0
    seq: int = -1
    state: dict | None = None
    results: deque = field(default_factory=lambda: deque(maxlen=16))
    timer: Any = None
    expiry: Any = None


class RemoteHub:
    """Relay commands to a display that opted in; the display owns its playback.

    Everything is in memory and nothing here advances a clock or a room
    revision. Losing it costs the remotes their view, never the performance.
    """
    EXPIRES, GRACE, LIMIT = 5, 3, 16

    def __init__(self, instance):
        self.instance = instance
        # Keep the highest registration per screen until this instance exits.
        # A delayed registration can arrive after the screen has left.
        self.generations = {}
        self.encoded = None
        self.displays, self.tokens, self.watchers, self.version = {}, {}, set(), 0

    @staticmethod
    def wake(queues):
        for queue in tuple(queues):
            if queue.empty():
                queue.put_nowait(True)

    def changed(self):
        self.encoded = None
        self.version += 1
        self.wake(self.watchers)

    def register(self, key, session, name, generation, instance):
        if self.instance != instance:
            raise HTTPException(409, '服务已重启，请重新连接')
        display_id = remote_id(key)
        display = self.displays.get(display_id)
        latest = self.generations.get(display_id, 0)
        if display and display.session == session and generation == latest:
            if display.state and name != display.name:
                self.changed()
            display.name = name
        else:
            if generation <= latest or (display and display.session == session):
                raise HTTPException(409, '播放屏注册已过期')
            if display:
                self.forget(display)
            self.generations[display_id] = generation
            # A late Set-Cookie from this browser cannot overwrite a newer grant.
            token = hashlib.sha256(b'karaoke-display\0' + key.encode()).hexdigest()
            display = self.displays[display_id] = self.tokens[token] = RemoteDisplay(session, name, display_id, token)
        if not display.streams:
            self.offline(display)  # A registration that never connects does not linger.
        return display.token

    def connect(self, token, session, queue):
        """The registered display for this cookie and session, or None to register again."""
        display = self.tokens.get(token or '')
        if display is None or display.session != session:
            return None
        if display.timer:
            display.timer.cancel()
            display.timer = None
        display.streams.add(queue)
        return display

    def forget(self, display):
        if self.displays.get(display.ident) is not display:
            return
        if display.timer:
            display.timer.cancel()
        if display.expiry:
            display.expiry.cancel()
        self.tokens.pop(display.token, None)
        del self.displays[display.ident]
        if display.state:
            self.changed()
        self.wake(display.streams)

    def offline(self, display):
        # Changing songs reopens the event stream, which is not going offline.
        # Each reconnection or new countdown cancels the last, so only one runs.
        if display.timer:
            display.timer.cancel()
        display.timer = asyncio.get_running_loop().call_later(self.GRACE, self.forget, display)

    def disconnect(self, display, queue):
        display.streams.discard(queue)
        if not display.streams and self.displays.get(display.ident) is display:
            self.offline(display)

    def leave(self, token, session):
        """Turning remote control off withdraws at once, with every pending command."""
        display = self.tokens.get(token or '')
        if display and display.session == session:
            self.forget(display)

    def find(self, display_id, session):
        display = self.displays.get(display_id)
        if display is None:
            raise HTTPException(404, '播放屏已断开')
        if display.session != session:
            raise HTTPException(409, '播放屏已换到另一个标签页')
        return display

    def owner(self, token, session):
        display = self.tokens.get(token or '')
        if display is None:
            raise HTTPException(404, '播放屏已断开')
        return self.find(display.ident, session)

    def expire(self, display):
        if display.expiry:
            display.expiry.cancel()
            display.expiry = None
        now = time.monotonic()
        while display.mailbox:
            item = display.mailbox[0]
            delay = item['deadline'] - now
            if delay > 0:
                display.expiry = asyncio.get_running_loop().call_later(delay, self.expire, display)
                break
            display.mailbox.pop(0)
            # If it was claimed, a lost reply doesn't tell us whether it ran.
            if not item['claimed']:
                display.results.append(dict(command_id=item['body']['command_id'], status='expired'))
                self.changed()

    def command(self, display_id, command):
        display = self.find(display_id, command.session)
        sender, sequence = command.command_id.split(':')
        if int(sequence) <= display.submitted.get(sender, 0):
            return
        self.expire(display)
        if len(display.mailbox) >= self.LIMIT:
            raise HTTPException(429, '操作太快，请稍后再试')
        display.submitted[sender] = int(sequence)
        display.through += 1
        display.mailbox.append(dict(body=command.model_dump(exclude_none=True), order=display.through,
                                    deadline=time.monotonic()+self.EXPIRES, claimed=False))
        if not display.expiry:
            self.expire(display)
        self.wake(display.streams)

    def claim(self, token, session):
        display = self.owner(token, session)
        self.expire(display)
        commands = []
        for item in display.mailbox:
            remaining = int(1000 * (item['deadline'] - time.monotonic()))
            if remaining > 0:
                item['claimed'] = True
                commands.append(dict(item['body'], order=item['order'], remaining_ms=remaining))
        return commands

    def report(self, token, state):
        display = self.owner(token, state.session)
        if state.seq <= display.seq:
            raise HTTPException(409, '播放状态已过期')
        data = state.model_dump(exclude={'session', 'seq', 'results'})
        known = {result['command_id'] for result in display.results}
        results = {result.command_id: result.model_dump() for result in state.results if result.command_id not in known}
        display.seq = state.seq
        if results:
            display.mailbox = [item for item in display.mailbox if item['body']['command_id'] not in results]
            self.expire(display)
            display.results.extend(results.values())
        if display.state != data or results:
            display.state = data
            self.changed()

    def snapshot(self):
        if self.encoded is None:
            displays = [dict(id=d.ident, name=d.name, session=d.session, state=d.state, results=list(d.results))
                        for d in self.displays.values() if d.state]
            self.encoded = f'event: remote\ndata: {RoomFeed.encode(dict(displays=displays))}\n\n'.encode()
        return self.encoded


class Room:
    def __init__(self, store, worker, version, updates):
        self.store, self.worker, self.version, self.updates = store, worker, version, updates
        self.playing_connections = Counter()
        self.feed = RoomFeed(self)
        self.remote = RemoteHub(self.feed.stream)
        with store.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS room (id INTEGER PRIMARY KEY, state TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS removed_songs (id TEXT PRIMARY KEY, job_id TEXT NOT NULL) WITHOUT ROWID')
            initial = dict(entries=[], history=[], current_id=None, playing=False, position=0,
                           started_at=None, mix='karaoke', revision=0)
            db.execute('INSERT OR IGNORE INTO room VALUES (1, ?)', (json.dumps(initial),))
            # A service restart replaces the event stream, not the playlist.
            db.execute("""UPDATE room SET state=json_set(state, '$.room_id', ?)
                          WHERE id=1 AND json_extract(state, '$.room_id') IS NULL""", (str(uuid4()),))

    def read(self, expected_id=None):
        with self.store.connect() as db:
            state = json.loads(db.execute('SELECT state FROM room WHERE id=1').fetchone()[0])
        if expected_id is not None and expected_id != state['room_id']:
            raise HTTPException(409, '歌单已更换，请重新操作')
        state.setdefault('levels', PRESETS.get(state['mix'], PRESETS['karaoke']).copy())
        state.setdefault('pitch_semitones', 0)
        state.setdefault('history', [])
        return state

    def save(self, state, *, removed=None):
        sang = self.remember_song(state, removed)
        state['revision'] += 1
        with self.store.connect() as db:
            # Another device can still be singing a removed entry. Keep only
            # its identity until a performance is confirmed, outside SSE data.
            if removed:
                if sang:
                    db.execute('DELETE FROM removed_songs WHERE id=?', (removed['id'],))
                else:
                    db.execute('INSERT INTO removed_songs VALUES (?, ?)', (removed['id'], removed['job_id']))
            db.execute('UPDATE room SET state=? WHERE id=1', (json.dumps(state),))
        self.worker.prioritize(self.preparation_order(state))
        self.updates.publish()

    @staticmethod
    def preparation_order(state):
        return [entry['job_id'] for entry in state['entries']]

    @staticmethod
    def position(state):
        return state['position'] + (max(0, time.time()-state['started_at'])
                                    if state['playing'] and state['started_at'] else 0)

    def pause_on_shutdown(self):
        state = self.read()
        if state['playing']:
            self.mark_played(state)
            state.update(position=self.position(state), playing=False, started_at=None)
            self.save(state)

    @staticmethod
    def mark_played(state):
        # Loading and the opening count-in are not an actual performance.
        if state['playing'] and state['started_at'] is not None and time.time() > state['started_at']:
            current = next((e for e in state['entries'] if e['id'] == state['current_id']), None)
            if current:
                current.setdefault('played_at', state['started_at'])

    def remember_song(self, state, entry):
        if not entry or 'played_at' not in entry:
            return False
        song = self.describe(entry)
        state['history'].insert(0, dict(
            {key: song.get(key) for key in ('id', 'job_id', 'url', 'title', 'artist', 'language',
                                            'duration', 'poster', 'played_at')},
            finished_at=time.time()))
        return True

    def record_played(self, entry_id, started_at):
        """Consume the original removal once. A late report has no authority over the queue."""
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT job_id FROM removed_songs WHERE id=?', (entry_id,)).fetchone()
            if not row:
                return
            state = json.loads(db.execute('SELECT state FROM room WHERE id=1').fetchone()[0])
            if any(e['id'] == entry_id for e in state['entries']) or any(e['id'] == entry_id for e in state.setdefault('history', [])):
                return
            self.remember_song(state, dict(id=entry_id, job_id=row[0], played_at=min(time.time(), started_at)))
            state['revision'] += 1
            db.execute('DELETE FROM removed_songs WHERE id=?', (entry_id,))
            db.execute('UPDATE room SET state=? WHERE id=1', (json.dumps(state),))
        self.updates.publish()

    def describe(self, entry, job=None, *, catalog=None):
        if job is None:
            job = self.store.read(entry['job_id'])
        if job is None:
            return dict(**entry, title='歌曲已不可用', artist='', status='failed', artifacts={})
        result, inputs = job.get('result') or {}, job['input']
        folder = self.store.root/job['id']
        availability = playback_state(folder, job)
        if availability['status'] in ('audio_ready', 'source_ready', 'cancelled'):
            availability['status'] = 'unprepared'
        artifacts = {key: artifact_url(job['id'], key, value)
                     for key, value in result.get('artifacts', {}).items()
                     if key != 'poster' or valid_artifact(folder, value)}
        song_info = job.get('song_info') or {}
        featured = (next((s for s in self.featured() if s['url'] == inputs['url']), {})
                    if catalog is None else catalog.get(inputs['url'], {}))
        return dict(**entry,
            title=inputs.get('title') or result.get('title') or song_info.get('title') or featured.get('title') or '新点的歌',
            artist=inputs.get('artist') or result.get('artist') or song_info.get('artist') or featured.get('artist', ''),
            url=inputs['url'], **availability,
            active_stages=job.get('active_stages', []),
            stage_progress=job.get('stage_progress', {}) if job['status'] == 'running' else {},
            preparation_started_at=job.get('started_at') if job['status'] == 'running' else None,
            next_retry_at=(job.get('download_retry') or {}).get('next_retry_at') if job['status'] == 'queued' else None,
            language=result.get('language') or song_info.get('language') or inputs.get('language') or featured.get('language', ''),
            duration=result.get('duration_seconds') or song_info.get('duration_seconds', 0),
            poster=(artifacts['poster']
                    if (job['status'] == 'completed' or job.get('restore_video')) and 'poster' in artifacts
                    else thumbnail_url(song_info.get('thumbnail')) or featured.get('poster')),
            lyrics_need_review=(result.get('validation_scope') == 'playback_with_lyrics_review' or
                                result.get('quality', {}).get('lyrics_provenance', {}).get('needs_review', False)),
            opening_countdown=result.get('quality', {}).get('opening_countdown'),
            artifacts=artifacts, playback_version=playback_version(result))

    def snapshot(self):
        state = self.read()
        jobs = self.store.library_jobs(self.preparation_order(state))
        by_id = {job['id']: job for job in jobs}
        featured = self.featured()
        catalog = {song['url']: song for song in reversed(featured)}
        return {**state, 'stream': self.feed.stream, 'sequence': self.updates.generation,
                'entries': [self.describe(e, by_id.get(e['job_id']), catalog=catalog) for e in state['entries']],
                'playing_entry_ids': [e['id'] for e in state['entries'] if self.playing_connections[e['id']]],
                'server_time': time.time(), 'playback_protocol': 1, 'preparation_job': self.worker.current,
                'preparation_jobs': list(self.worker.processes),
                'storage': self.store.cache.snapshot(), 'library': self.library(jobs=jobs, featured=featured)}

    async def events(self, job_id=None, playing_entry_id=None, *, display=None, watch=False):
        # A second device may finish/remove the shared queue entry while this
        # browser is still singing. Keep its media until the connection closes.
        leased = job_id if job_id and self.store.read(job_id) else None
        if leased:
            self.store.cache.acquire(leased, record_access=False)
        playing = next((e['id'] for e in self.read()['entries'] if e['id'] == playing_entry_id
                        and e['job_id'] == leased and self.describe(e)['status'] == 'completed'), None) if playing_entry_id and leased else None
        if playing:
            self.playing_connections[playing] += 1
            if self.playing_connections[playing] == 1:
                self.updates.publish()

        previous, watched, sent = None, None, 0
        queue = asyncio.Queue(maxsize=1)
        # display is (cookie token, session). The page learns whether the
        # server knows it: ready to report, or asked to prove its key first,
        # and asked again if another registration replaces it later.
        registered = self.remote.connect(*display, queue) if display else None
        announce = bool(display)
        if watch:
            self.remote.watchers.add(queue)

        def snapshot():
            nonlocal previous, watched, sent, announce, registered
            frame = self.feed.frame(previous, leased)
            previous = self.feed.generation
            yield from frame
            if registered and self.remote.displays.get(registered.ident) is not registered:
                # Replaced or withdrawn while connected: ask once, as for an
                # unknown session. The page registers only if it still plays.
                registered.streams.discard(queue)
                registered, announce = None, True
            if announce:
                announce = False
                if registered:
                    yield f'event: remote_ready\ndata: {RoomFeed.encode(dict(id=registered.ident))}\n\n'.encode()
                else:
                    yield b'event: remote_register\ndata: {}\n\n'
            if registered and registered.mailbox and sent < registered.through:
                sent = registered.through
                signal = RoomFeed.encode(dict(session=registered.session, through=sent))
                yield f'event: remote_command\ndata: {signal}\n\n'.encode()
            if watch and watched != self.remote.version:
                watched = self.remote.version
                yield self.remote.snapshot()

        stream = self.updates.events(snapshot, queue)
        try:
            async for event in stream:
                yield event
        finally:
            await stream.aclose()
            self.remote.watchers.discard(queue)
            if registered:
                self.remote.disconnect(registered, queue)
            if leased:
                self.store.cache.release(leased)
            if playing:
                self.playing_connections[playing] -= 1
                if not self.playing_connections[playing]:
                    del self.playing_connections[playing]
                    self.updates.publish()

    @staticmethod
    def featured():
        path = Path(__file__).with_name('web')/'catalog.json'
        return json.loads(path.read_text()) if path.exists() else []

    def library(self, *, jobs=None, featured=None):
        if jobs is None:
            jobs = self.store.library_jobs(self.preparation_order(self.read()))
        featured = self.featured() if featured is None else featured
        catalog = {song['url']: song for song in reversed(featured)}
        songs: list[dict[str, Any]] = [dict(song, status='unprepared') for song in featured]
        by_url = {s['url']: s for s in songs}
        seen = {}
        for job in jobs:
            url = job['input']['url']
            if seen.get(url) == 2:
                continue
            info = self.describe(dict(id=job['id'], job_id=job['id']), job, catalog=catalog)
            if info['status'] == 'completed':
                priority = 2
            elif job.get('restore_video') and can_restore_video(self.store.root/job['id'], job.get('result')):
                priority = 1
            else:
                # Cancelling a replacement must not mask the previous result.
                priority = -1 if job['status'] == 'cancelled' else 0
            if url in seen and priority <= seen[url]:
                continue
            seen[url] = priority
            song = by_url.get(url)
            if song is None:
                song = dict(id=job['id'])
                songs.append(song)
                by_url[url] = song
            song.update({key: info[key] for key in ('title', 'artist', 'url', 'language', 'duration',
                'poster', 'status', 'active_stages', 'stage_progress', 'preparation_started_at', 'next_retry_at', 'error',
                'artifacts', 'playback_version', 'lyrics_unavailable', 'lyrics_need_review', 'video_refresh_error')})
            can_add_by_id = job.get('restore_video') or job['status'] in ('queued', 'running', 'completed')
            song['job_id'] = job['id'] if can_add_by_id else None
        return songs

    def refresh_video(self, job):
        if job['status'] != 'completed' or not self.store.refresh_video(job['id']):
            return False
        self.worker.queue.put_nowait(job['id'])
        return True

    def add(self, request):
        if bool(request.url) == bool(request.job_id):
            raise HTTPException(422, '请提供视频链接或已准备好的歌曲')
        state = self.read(request.room_id)
        if request.if_absent:
            if request.job_id:
                requested = self.store.read(request.job_id)
                url = requested['input']['url'] if requested else None
            else:
                try:
                    url = JobRequest(url=request.url).url
                except ValueError as error:
                    raise HTTPException(422, '请输入有效的 YouTube 单个视频链接') from error
            for entry in state['entries']:
                job = self.store.read(entry['job_id'])
                if job and job['input']['url'] == url:
                    if self.refresh_video(job):
                        self.worker.prioritize(self.preparation_order(state))
                        self.updates.publish()
                    return self.snapshot()
        if request.job_id:
            job = self.store.read(request.job_id)
            if not job or (job['status'] == 'failed' and not job.get('restore_video') and not request.force):
                raise HTTPException(404, '这首歌的任务已不可用，请重新提交链接')
            if request.force or (job['status'] not in ('queued', 'running') and not self.refresh_video(job)
                                 and playback_state(self.store.root/job['id'], job)['status'] != 'completed'):
                try:
                    payload = JobRequest(**{**job['input'], 'force': request.force})
                except ValueError as error:
                    raise HTTPException(422, '这首歌的来源已不支持重新准备，请使用 YouTube 视频链接') from error
                job, cached = self.store.create(payload, self.version)
                if not cached:
                    self.worker.queue.put_nowait(job['id'])
        else:
            try:
                payload = JobRequest(url=request.url, title=request.title, force=request.force)
            except ValueError as error:
                raise HTTPException(422, '请输入有效的 YouTube 单个视频链接') from error
            job, cached = self.store.create(payload, self.version)
            if not cached:
                if request.source_title and not (job.get('song_info') or {}).get('title'):
                    job = self.store.update(job['id'], song_info={'title': request.source_title})
                self.worker.queue.put_nowait(job['id'])
        if thumbnail_url(request.source_thumbnail) and not (job.get('song_info') or {}).get('thumbnail'):
            job = self.store.update(job['id'], song_info={'thumbnail': request.source_thumbnail})
        state['entries'].append(dict(id=str(uuid4()), job_id=job['id']))
        self.store.touch(job['id'])
        self.save(state)
        return self.snapshot()

    def command(self, command):
        state = self.read(command.room_id)
        if command.revision is not None and command.revision != state['revision']:
            raise HTTPException(409, '歌单刚刚更新了，请再试一次')
        current = next((e for e in state['entries'] if e['id'] == state['current_id']), None)
        entry = next((e for e in state['entries'] if e['id'] == command.entry_id), None)
        action = command.action
        if action == 'record_played' or (entry is None and action in ('finish', 'remove') and command.entry_id):
            if command.entry_id and command.playback_started_at is not None and command.playback_started_at > 0:
                self.record_played(command.entry_id, command.playback_started_at)
            elif action == 'record_played':
                raise HTTPException(422, '补记已唱需要待唱编号和开唱时间')
            return self.snapshot()
        if action == 'finish' and entry is None:
            raise HTTPException(422, '切歌需要待唱编号')
        if action == 'finish' and self.describe(entry)['status'] != 'completed':
            return self.snapshot()  # Skipping an unprepared song must not delete it.
        if action in ('pause', 'seek', 'ready', 'buffering', 'next') and command.entry_id != state['current_id']:
            raise HTTPException(409, '已经切换到另一首歌')
        if action in ('select', 'remove', 'retry', 'reprepare') and entry is None:
            raise HTTPException(404, '歌曲已从歌单移除')
        self.mark_played(state)
        removed = None
        if action == 'play':
            if current is None and state['entries']:
                state['current_id'] = state['entries'][0]['id']
            if state['current_id'] is None:
                raise HTTPException(409, '先点一首歌吧')
            if not state['playing']:
                state.update(playing=True, started_at=None)
        elif action == 'pause':
            state.update(position=self.position(state), playing=False, started_at=None)
        elif action == 'seek':
            if not current:
                raise HTTPException(409, '还没有正在播放的歌')
            duration = self.describe(current)['duration']
            state.update(position=min(command.position, max(0, duration-.05)),
                         started_at=time.time() if state['started_at'] and command.position > 0 else None)
        elif action == 'buffering':
            # A delayed request from before a seek/pause must not rewind this
            # song or restart its clock. Mix/volume revisions are independent.
            if (not state['playing'] or state['started_at'] is None
                    or command.playback_started_at != state['started_at']):
                raise HTTPException(409, '播放位置已经改变')
            duration = self.describe(current)['duration']
            state.update(position=min(command.position, duration), started_at=None)
        elif action == 'ready':
            if current and self.describe(current)['status'] == 'completed' and state['playing']:
                if state['started_at'] is None:
                    opening = self.describe(current)['opening_countdown'] or {}
                    delay = max(0., -opening.get('start', 0.)) if state['position'] == 0 else 0.
                    state['started_at'] = time.time()+delay
        elif action in ('next', 'select'):
            if action == 'next':
                if current and self.describe(current)['status'] == 'completed':
                    removed = current
                    state['entries'].remove(current)
                entry = next((e for e in state['entries'] if e != current), None)
            else:
                if current and current != entry and 'played_at' in current and self.describe(current)['status'] == 'completed':
                    removed = current
                    state['entries'].remove(current)
                state['entries'].remove(entry)
                state['entries'].insert(0, entry)
            state.update(current_id=entry['id'] if entry else None, position=0,
                         started_at=None, playing=bool(entry))
        elif action in ('remove', 'finish'):
            assert entry is not None  # Missing entries were handled above.
            if action == 'finish' or self.describe(entry)['status'] == 'completed':
                if command.playback_started_at is not None:
                    entry['played_at'] = min(time.time(), command.playback_started_at)
                removed = entry
            state['entries'].remove(entry)
            if entry == current:
                following = state['entries'][0] if state['entries'] else None
                state.update(current_id=following['id'] if following else None, position=0,
                             started_at=None, playing=state['playing'] and bool(following))
        elif action == 'reorder':
            ids = [e['id'] for e in state['entries']]
            if not command.order or len(command.order) != len(ids) or set(command.order) != set(ids):
                raise HTTPException(422, '排序必须包含歌单中的每一首歌，且不能重复')
            by_id = {e['id']: e for e in state['entries']}
            # Remote clients never control a device's transport. Protect live
            # performances even when a phone submits an older queue snapshot.
            playing = [i for i in ids if self.playing_connections[i]]
            state['entries'] = [by_id[i] for i in playing + [i for i in command.order if i not in playing]]
        elif action == 'mix':
            if command.mix is None:
                raise HTTPException(422, '请选择人声模式')
            state['mix'] = command.mix
            state['levels'] = PRESETS[command.mix].copy()
        elif action == 'levels':
            values = command.levels.model_dump(exclude_none=True) if command.levels else {}
            if not values:
                raise HTTPException(422, '请提供至少一个音轨音量')
            state['levels'].update(values)
            state['mix'] = next((name for name, levels in PRESETS.items() if levels == state['levels']), 'custom')
        elif action == 'pitch':
            if command.pitch_semitones is None:
                raise HTTPException(422, '请提供升降调半音数')
            state['pitch_semitones'] = command.pitch_semitones
        elif action in ('retry', 'reprepare'):
            assert entry is not None  # Missing entries were handled above.
            old = self.store.read(entry['job_id'])
            waiting = old['status'] == 'queued' and (old.get('download_retry') or {}).get('next_retry_at')
            folder = self.store.root/old['id']
            availability = playback_state(folder, old)
            if (action == 'reprepare' and availability['status'] != 'completed') or (
                    action == 'retry' and availability['status'] != 'failed' and old['status'] != 'failed' and not waiting):
                raise HTTPException(409, '歌曲状态已改变，请查看最新进度')
            try:
                payload = JobRequest(**{**old['input'], 'force': action == 'reprepare'})
            except ValueError as error:
                raise HTTPException(422, '这首歌的来源已不支持重新准备，请使用 YouTube 视频链接') from error
            until = download_backoff(old['input']['url'], self.store.root/'stage-locks')
            if until > time.time() and (waiting or (old.get('error') or {}).get('stage') == 'download'
                    or (old.get('error') or {}).get('code') == 'download_failed'):
                raise HTTPException(429, f'视频站点仍在限流，约 {max(1, round(until-time.time()))} 秒后可重试')
            if waiting:
                job = self.store.update(old['id'], error=None,
                    download_retry={**old['download_retry'], 'next_retry_at': None, 'count': 0})
                cached = False
            elif action == 'retry' and self.store.refresh_video(old['id']):
                job, cached = old, False
            elif (action == 'retry' and old['status'] == 'failed'
                    and (not old.get('restore_video') or can_restore_video(folder, old.get('result')))):
                job, cached = self.store.retry(old['id'], self.version), False
            else:
                job, cached = self.store.create(payload, self.version)
            if action == 'reprepare':
                self.store.cache.reuse_download(self.store.root/job['id'], old['input']['url'])
                # A new queue identity lets browsers already singing keep their
                # old media; their later finish event cannot remove this attempt.
                replacement = dict(id=str(uuid4()), job_id=job['id'])
                state['entries'][state['entries'].index(entry)] = replacement
                removed = entry
                if state['current_id'] == entry['id']:
                    state.update(current_id=None, playing=False, position=0, started_at=None)
            else:
                entry['job_id'] = job['id']
            if not cached:
                self.worker.queue.put_nowait(job['id'])
        if action in ('play', 'select', 'ready', 'next'):
            selected = next((e for e in state['entries'] if e['id'] == state['current_id']), None)
            if selected:
                self.store.touch(selected['job_id'])
        self.save(state, removed=removed)
        if action in ('next', 'remove', 'finish', 'select', 'retry', 'reprepare'):
            self.store.cache.enforce()
        return self.snapshot()
