"""Song cache with an optional quota and mandatory disk-space protection."""
import hashlib
import json
import logging
import math
import os
import shutil
import stat
import time
from collections import Counter
from functools import lru_cache
from typing import TypedDict
from uuid import UUID

from .job_schema import playback_stems
from .stage_cache import digest, retained_files

GIB = 1024**3


def file_stamp(path):
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError('Not a regular file')
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=65536)
def _artifact_digest(path, stamp):
    # ctime catches in-place edits even if a tool restores the original mtime.
    value = digest(path)
    if file_stamp(path) != stamp:
        raise ValueError('File changed during verification')
    return value


def valid_artifact(folder, artifact, *, verify_hash=True):
    try:
        path = folder/artifact['path']
        if not path.is_relative_to(folder) or path.resolve() != path:
            return False
        stamp = file_stamp(path)
        return (stamp[2] == artifact['bytes'] > 0 and
                (not verify_hash or _artifact_digest(path, stamp) == artifact.get('sha256')))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError):
        return False


def lyrics_unavailable(result):
    """Recognize older subtitle-free results without opening every timeline."""
    if not result:
        return False
    quality = result.get('quality') or {}
    return (result.get('validation_scope') in ('playback_without_lyrics', 'playback_audio_preview')
            or quality.get('lines') == 0
            or (quality.get('playback_fallback') or {}).get('subtitle_mode') == 'unavailable')


@lru_cache(maxsize=16384)
def _usable_cues(path, sha256, duration):
    # The caller verified these bytes. Recheck the timeline only for a new publication.
    try:
        cues = json.loads(path.read_text())
        return isinstance(cues, list) and bool(cues) and all(
            cue['text'].strip() and 0 <= cue['start'] < cue['end'] <= duration+.001 for cue in cues)
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def playback_problem(folder, result, *, video=True):
    """Return the first unusable part of a publication, including older two/three-track layouts."""
    result = result or {}
    artifacts = result.get('artifacts') or {}
    cues = artifacts.get('subtitles')
    duration, gain = result.get('duration_seconds'), result.get('shared_preview_gain')
    if lyrics_unavailable(result) or not cues or not valid_artifact(folder, cues):
        return 'subtitles'
    if not isinstance(duration, (int, float)) or not 0 < duration < math.inf:
        return 'audio'
    try:
        if not _usable_cues(folder/cues['path'], cues['sha256'], duration):
            return 'subtitles'
    except OSError:
        return 'subtitles'
    if (not isinstance(gain, (int, float)) or not 0 < gain <= 1 or
            any(not valid_artifact(folder, artifacts.get(name)) for name in playback_stems(artifacts))):
        return 'audio'
    if video and not valid_artifact(folder, artifacts.get('mv')):
        return 'mv'
    return None


def playback_state(folder, job):
    """Preparation can fail while a previous publication is still playable."""
    status, error = job['status'], job.get('error')
    missing = lyrics_unavailable(job.get('result'))
    refresh_error = None
    restoring = job.get('restore_video') and status in ('failed', 'cancelled')
    if status in ('completed', 'video_evicted') or restoring:
        problem = playback_problem(folder, job.get('result'), video=status != 'video_evicted')
        missing = problem == 'subtitles'
        if restoring and not problem:
            status, refresh_error, error = 'completed', error, None
        elif problem and not restoring:
            status = 'failed'
            label = {'subtitles':'字幕', 'audio':'音轨', 'mv':'视频'}[problem]
            error = dict(code='prepare_lyrics_failed' if missing else f'invalid_{problem}',
                         message=f'{label}缺失或损坏，请重试')
    return dict(status=status, error=error, lyrics_unavailable=missing, video_refresh_error=refresh_error)


def can_restore_video(folder, result, *, verify_hash=True):
    """Only discard an MV when its expensive inputs and source identity survive."""
    try:
        artifacts = result['artifacts']
        required = {'subtitles', *playback_stems(artifacts)}
        if not result['reconstruction']['source_pcm_sha256'] or not result['language'] or playback_problem(folder, result, video=False):
            return False
        video = folder/artifacts.get('mv', {'path':'mv.mp4'})['path']
        if video.resolve() != video or not video.is_relative_to(folder):
            return False
        for name, artifact in artifacts.items():
            if name in ('mv', 'poster'):
                continue
            path = folder/artifact['path']
            if path == video or (name not in required and not valid_artifact(folder, artifact, verify_hash=verify_hash)):
                return False
        return True
    except (KeyError, TypeError, ValueError, OSError, RuntimeError):
        return False


class CacheFull(RuntimeError):
    pass


def file_sizes(folder):
    """Count a hard-linked inode once per folder, even while a worker cleans up."""
    files = {}
    items = [(folder.parent, [], [folder.name])] if folder.is_file() else os.walk(folder, followlinks=False)
    for parent, _, names in items:
        for name in names:
            try:
                info = os.stat(os.path.join(parent, name), follow_symlinks=False)
            except FileNotFoundError:
                continue
            files[info.st_dev, info.st_ino] = info.st_size
    return files


class CacheUsage:
    """One inventory per sweep. Only rescan a job whose files we changed."""
    def __init__(self):
        self.folders = {}
        self.references = Counter()
        self.sizes = {}
        self.used = 0

    def refresh(self, folder):
        for inode in self.folders.get(folder, {}):
            self.references[inode] -= 1
            if not self.references[inode]:
                self.used -= self.sizes.pop(inode)
                del self.references[inode]
        files = self.folders[folder] = file_sizes(folder)
        for inode, size in files.items():
            self.references[inode] += 1
            self.used += size - self.sizes.get(inode, 0)
            self.sizes[inode] = size
        return sum(files.values())


class CacheStats(TypedDict, total=False):
    used_bytes: int
    limit_bytes: int | None
    evictable_bytes: int
    protected_bytes: int
    free_bytes: int
    can_prepare: bool


class SongCache:
    def __init__(self, store, limit_bytes=None):
        self.store = store
        self.leases = Counter()
        self.minimum_free = GIB
        self.stats: CacheStats = {}
        self.revision = 0
        configured = os.getenv('KARAOKE_CACHE_MAX_GIB', '10').strip().lower()
        default = limit_bytes if limit_bytes is not None else (0 if configured == 'none' else int(float(configured)*GIB))
        if default < 0 or (default == 0 and (limit_bytes is not None or configured != 'none')):
            raise ValueError('KARAOKE_CACHE_MAX_GIB must be positive')
        with store.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS cache_settings (id INTEGER PRIMARY KEY, limit_bytes INTEGER NOT NULL)')
            db.execute('INSERT OR IGNORE INTO cache_settings VALUES (1, ?)', (default,))
            # Zero is the persisted no-quota sentinel; existing databases are NOT NULL.
            self.limit = db.execute('SELECT limit_bytes FROM cache_settings WHERE id=1').fetchone()[0] or None

    @property
    def headroom(self):
        return 256*1024**2 if self.limit is None else min(256*1024**2, self.limit//20)

    def within_limit(self, size):
        return self.limit is None or size <= self.limit

    def folder(self, job_id):
        # Do not follow a replaced job directory into another part of the disk.
        if str(UUID(job_id)) != job_id:
            raise ValueError('Invalid cache job ID')
        path = self.store.root/job_id
        if path.is_symlink():
            raise ValueError('Cache job directory cannot be a symlink')
        return path

    @staticmethod
    def size(folder):
        return sum(file_sizes(folder).values())

    def total_size(self, folders):
        sizes = {}
        for folder in folders:
            sizes.update(file_sizes(folder))
        return sum(sizes.values())

    @staticmethod
    def room_state(db):
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='room'").fetchone():
            return json.loads(db.execute("SELECT json_remove(state, '$.history') FROM room WHERE id=1").fetchone()[0])
        return {}

    def resident_jobs(self):
        # Only registered directories count. Fully evicted jobs remain in SQLite
        # indefinitely; neither their metadata nor unrelated files need scanning.
        with os.scandir(self.store.root) as entries:
            ids = [e.name for e in entries if len(e.name) == 36 and e.is_dir(follow_symlinks=False)]
        with self.store.connect() as db:
            rows = db.execute('SELECT doc FROM jobs WHERE id IN (SELECT value FROM json_each(?))', (json.dumps(ids),))
            return [json.loads(row[0]) for row in rows]

    def protected(self, jobs):
        ids = {j['id'] for j in jobs if j['status'] in ('queued', 'running')}
        ids.update(self.leases)
        with self.store.connect() as db:
            ids.update(e['job_id'] for e in self.room_state(db).get('entries', []))
        return ids

    def source_files(self, job):
        """Retain offline inputs and diagnostics; reuse still verifies the hash."""
        if os.getenv('KARAOKE_REQUIRE_CACHED_SOURCE') != '1':
            return set()
        folder = self.folder(job['id'])
        required = {'source.json', 'download/source.mkv', 'download/source.info.json'}
        try:
            source = json.loads((folder/'source.json').read_text())
            if (not isinstance(source, dict) or
                    source.get('input_url', source.get('url')) != job['input']['url'] or
                    not all((folder/p).is_file() and not (folder/p).is_symlink() for p in required)):
                return set()
            keep = required | {'request.json'}
            for parent, _, names in os.walk(folder, followlinks=False):
                for name in names:
                    is_log = name.endswith('.log')
                    if not is_log and (not name.endswith('.json') or name in ('result.json', 'audio-result.json')):
                        continue
                    path = os.path.join(parent, name)
                    try:
                        info = os.stat(path, follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if stat.S_ISREG(info.st_mode) and (is_log or info.st_size <= 2*1024**2):
                        keep.add(os.path.relpath(path, folder))
            return keep
        except (OSError, ValueError, KeyError):
            return set()

    def compact(self, job, *, source_only=False, deduplicate=True):
        """Keep published outputs and bounded diagnostics; discard working audio."""
        folder = self.folder(job['id'])
        audio = job.get('audio_result')
        audio_complete = job['status'] == 'audio_ready' and can_restore_video(folder, audio, verify_hash=True)
        result = audio if job['status'] == 'audio_ready' and audio else job.get('result') or {}
        keep = {'request.json', 'result.json', 'audio-result.json', 'error.json', 'worker.log', 'lyric-crosscheck.json',
                'lyrics-first-lookup.json', 'playback-warning.json',
                'captioned-picture.render.json', 'lyric-readings.json', 'song-language.json', 'song-language-error.json',
                'song-metadata.json', 'checkpoints/extract_song_metadata.json',
                'lyrics.json', 'prepared-lyrics.json', 'timing-constraints.json', 'timing-checked/report.json', 'timing-recovery.json',
                'timing-context-recovery.json',
                'quality.json', 'alignment/raw.json', 'lyric-coverage-validation.json',
                'source-captions.json', 'checkpoints/fetch_source_captions.json', 'caption-selection.json', 'caption-lyrics-review.json',
                'highlight-validation.json', 'storage-migration.json'}
        keep.update(p.relative_to(folder).as_posix() for p in (folder/'lyric-source-attempts').rglob('*.json')
                    if p.name in ('lyrics.json', 'error.json', 'quality.json', 'playback-warning.json',
                                  'lyric-crosscheck.json', 'localization-validation.json', 'lyric-repeat-validation.json'))
        # Published playback depends only on final artifacts. Keep the compact
        # source for explicit reprocessing, not every intermediate calculation.
        if job['status'] in ('completed', 'video_evicted') or audio_complete:
            keep.update({'source.json', 'download/source.mkv', 'download/source.info.json'})
        if (job['status'] in ('failed', 'cancelled', 'source_ready') or
                (job['status'] == 'audio_ready' and not audio_complete) or
                (job['status'] == 'queued' and job.get('download_retry')) or
                (job.get('result') or {}).get('validation_scope') == 'playback_audio_preview'):
            keep.update(retained_files(folder))
            keep.update(p.relative_to(folder).as_posix() for p in folder.rglob('*.json'))
            if (folder/'source.json').is_file():
                keep.update({'source.json', 'download/source.mkv', 'download/source.info.json', 'poster.jpg'})
        keep.update(a['path'] for name, a in result.get('artifacts', {}).items()
                    if name != 'mv' or not job.get('restore_video') or valid_artifact(folder, a, verify_hash=True))
        if source_only:
            keep = self.source_files(job)
            if not keep:
                raise ValueError('Cannot retain a missing offline source')
        if not folder.exists():
            return
        for path in sorted(folder.rglob('*'), key=lambda p: len(p.parts), reverse=True):
            relative = path.relative_to(folder).as_posix()
            if path.is_symlink():
                path.unlink()
            elif path.is_file():
                if relative not in keep and path.suffix != '.log':
                    path.unlink()
                elif path.suffix == '.log' and path.stat().st_size > 65536:
                    with path.open('rb') as stream:
                        stream.seek(-65536, 2)
                        tail = stream.read()
                    path.write_bytes(tail)
            elif path.is_dir() and not any(path.iterdir()):
                path.rmdir()
        if deduplicate and not source_only and job['status'] == 'completed':
            self.deduplicate(job)

    def deduplicate(self, job):
        """Share immutable media by verified bytes, never by song title."""
        folder = self.folder(job['id'])
        others = [other for other in self.resident_jobs()
                  if other['id'] != job['id'] and other['status'] in ('completed', 'video_evicted')]
        for artifact in (job.get('result') or {}).get('artifacts', {}).values():
            path = folder/artifact['path']
            if (not path.resolve().is_relative_to(folder) or path.suffix not in ('.flac', '.mp4')
                    or not path.is_file() or path.is_symlink()):
                continue
            for other in others:
                match = next((a for a in (other.get('result') or {}).get('artifacts', {}).values()
                              if a.get('sha256') and a.get('sha256') == artifact.get('sha256')
                              and a.get('bytes') == artifact.get('bytes')), None)
                if not match:
                    continue
                source = self.folder(other['id'])/match['path']
                if (not source.resolve().is_relative_to(self.folder(other['id'])) or source.is_symlink()
                        or not source.is_file()):
                    continue
                if os.path.samefile(source, path):
                    break
                if any(digest(p) != artifact['sha256'] for p in (source, path)):
                    continue
                temporary = path.with_suffix(path.suffix+'.shared-tmp')
                try:
                    temporary.unlink(missing_ok=True)
                    os.link(source, temporary)
                    temporary.replace(path)
                except OSError:
                    logging.getLogger(__name__).warning('Could not share media %s', path, exc_info=True)
                finally:
                    temporary.unlink(missing_ok=True)
                break

    def reuse_download(self, folder, url):
        """A retry can reuse a verified local download even if the website is unavailable."""
        with self.store.connect() as db:
            sources = db.execute("""SELECT id FROM jobs WHERE json_extract(doc, '$.input.url')=? AND
                status IN ('failed','cancelled','source_ready','audio_ready','completed','video_evicted')
                ORDER BY created_at DESC""", (url,)).fetchall()
        for (job_id,) in sources:
            source = self.folder(job_id)
            try:
                metadata = json.loads((source/'source.json').read_text())
                info = json.loads((source/'download/source.info.json').read_text())
                video = source/'download/source.mkv'
                if video.is_symlink():
                    continue
                with video.open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != metadata['sha256']:
                        continue
            except (OSError, KeyError, ValueError):
                continue
            (folder/'download').mkdir()
            os.link(video, folder/'download/source.mkv')
            metadata['input_url'] = url
            (folder/'source.json').write_text(json.dumps(metadata))
            (folder/'download/source.info.json').write_text(json.dumps(info))
            from .source_captions import reuse_manual_captions
            for (caption_job_id,) in sources:
                if reuse_manual_captions(self.folder(caption_job_id), folder):
                    break
            return

    def inventory(self):
        """Read-only disk scan. Periodic worker checks can run it off the API loop."""
        jobs = self.resident_jobs()
        usage = CacheUsage()
        retained = set()
        for job in jobs:
            folder = self.folder(job['id'])
            usage.refresh(folder)
            for name in self.source_files(job):
                retained.update(file_sizes(folder/name))
        return jobs, usage, retained, shutil.disk_usage(self.store.root).free

    def reclaim(self, candidates, protected, usage, free, reserve):
        candidates.sort(key=lambda j: (j.get('last_accessed_at', j['created_at']), j['id']))
        # Discard unused working files before evicting any playable media.
        for job in candidates:
            if self.within_limit(usage.used + reserve) and free >= self.minimum_free + reserve:
                break
            self.compact(job, deduplicate=False)
            usage.refresh(self.folder(job['id']))
            free = shutil.disk_usage(self.store.root).free
        retained = {}
        for job in candidates:
            folder = self.folder(job['id'])
            retained[job['id']] = 0
            for name in self.source_files(job):
                try:
                    size = os.stat(os.path.join(folder, name), follow_symlinks=False).st_size
                except FileNotFoundError:
                    continue
                retained[job['id']] += min(size, 65536) if name.endswith('.log') else size
        # Exhaust cheap-to-rebuild video before discarding any computed audio/timings.
        for job in candidates:
            if self.within_limit(usage.used + reserve) and free >= self.minimum_free + reserve:
                break
            folder = self.folder(job['id'])
            published = job['status'] == 'completed' or (job.get('restore_video') and
                job['status'] in ('failed', 'cancelled') and playback_state(folder, job)['status'] == 'completed')
            if not published and job['status'] in ('failed', 'audio_ready', 'source_ready') and (folder/'download/source.mkv').is_file():
                source_info = folder/'source.json'
                try:
                    audio_only = json.loads(source_info.read_text()).get('audio_only')
                except (OSError, ValueError):
                    audio_only = False
                if audio_only or retained[job['id']]:
                    continue  # Keep pure audio and every required offline input.
                video = folder/'download/source.mkv'
            elif published:
                result = job['result'] or {}
                artifacts = result.get('artifacts', {})
                if (not {'mv', 'subtitles', *playback_stems(artifacts)} <= artifacts.keys() or
                        not (result.get('reconstruction') or {}).get('source_pcm_sha256')):
                    continue
                if not can_restore_video(folder, result, verify_hash=True):
                    protected.add(job['id'])  # Its MV may be the only intact playable copy.
                    continue
                video = folder/artifacts['mv']['path']
            else:
                continue
            video.unlink(missing_ok=True)
            usage.refresh(folder)
            free = shutil.disk_usage(self.store.root).free
            if published:
                job.update(status='video_evicted', restore_video=True)
                self.store.update(job['id'], status='video_evicted', restore_video=True, evicted_at=time.time())
        for job in candidates:
            if self.within_limit(usage.used + reserve) and free >= self.minimum_free + reserve:
                break
            folder = self.folder(job['id'])
            size = sum(usage.folders[folder].values())
            if job['id'] in protected or size <= retained[job['id']]:
                continue
            if retained[job['id']]:
                self.compact(job, source_only=True)
                self.store.update(job['id'], status='source_ready', result=None, audio_result=None,
                                  restore_video=False, active_stages=[], evicted_at=time.time())
            else:
                shutil.rmtree(folder)
                self.store.update(job['id'], status='evicted' if job.get('result') or job.get('audio_result') else job['status'],
                                  restore_video=False, active_stages=[], evicted_at=time.time())
            usage.refresh(folder)
            free = shutil.disk_usage(self.store.root).free

    def enforce(self, reserve=0, *, inventory=None):
        jobs, usage, retained, free = inventory or self.inventory()
        protected = self.protected(jobs)
        eligible = ('completed', 'video_evicted', 'failed', 'cancelled', 'evicted', 'audio_ready', 'source_ready')
        if not self.within_limit(usage.used + reserve) or free < self.minimum_free + reserve:
            if inventory is not None:
                # A concurrent scan cannot authorize deletion. Re-read job state,
                # queue membership, leases and LRU on the owning loop first.
                return self.enforce(reserve)
            candidates = [j for j in jobs if j['id'] not in protected and j['status'] in eligible]
            self.reclaim(candidates, protected, usage, free, reserve)
            # Active jobs may have grown during reclamation.
            jobs, usage, retained, free = self.inventory()
        held = set(retained)
        blocked = set()
        for job in jobs:
            files = usage.folders[self.store.root/job['id']]
            if job['id'] in protected:
                held.update(files)
            elif job['status'] not in eligible:
                blocked.update(files)
        used = usage.used
        protected_bytes = sum(usage.sizes.get(inode, 0) for inode in held)
        evictable = used - protected_bytes - sum(usage.sizes[inode] for inode in blocked - held)
        stats: CacheStats = dict(used_bytes=used, limit_bytes=self.limit, evictable_bytes=evictable,
                     protected_bytes=protected_bytes,
                     free_bytes=free, can_prepare=self.within_limit(used-evictable+self.headroom) and
                     free+evictable >= self.minimum_free+self.headroom)
        # Disk free-space changes from unrelated apps need not generate SSE traffic.
        if any(value != self.stats.get(key) for key, value in stats.items() if key != 'free_bytes'):
            self.revision += 1
            self.stats = stats
            self.store.on_change()
        else:
            self.stats = stats
        return self.within_limit(used + reserve) and free >= self.minimum_free + reserve

    def snapshot(self):
        return {**self.stats, 'revision': self.revision}

    def set_limit(self, value):
        if value is not None:
            self.enforce()
            if value < self.stats['protected_bytes']:
                raise CacheFull('上限小于正在处理、下载、待唱或离线源文件的占用')
        with self.store.connect() as db:
            db.execute('UPDATE cache_settings SET limit_bytes=? WHERE id=1', (value or 0,))
        self.limit = value
        self.enforce()

    def acquire(self, job_id, *, record_access=True):
        self.leases[job_id] += 1
        try:
            if record_access:
                self.store.touch(job_id)
        except BaseException:
            self.release(job_id)
            raise

    def release(self, job_id):
        self.leases[job_id] -= 1
        if self.leases[job_id] <= 0:
            del self.leases[job_id]
