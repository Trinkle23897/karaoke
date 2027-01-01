"""Keep one song's model stages in long-lived interpreters.

A separate process per stage spends ten seconds or more importing libraries and
reading weights; the short stages spend longer on that than on computing. When
KARAOKE_RESIDENT_MODELS is 1, the pipeline therefore starts
one host per Python environment while the song is still downloading, and loads
each model there once. Hosts belong to one song: they share its process group,
end with it, and leave nothing in GPU memory between songs. A stage keeps its
own command line, log and exit status, and runs as a separate process whenever
no host is free to take it.
"""
import gc
import importlib
import importlib.util
import json
import os
import selectors
import subprocess
import sys
import threading
import time
import traceback
from functools import cache
from pathlib import Path

try:
    from . import stage_cache
except ImportError:  # The host itself runs as a script beside the stages.
    import stage_cache

ROOT = Path(__file__).resolve().parent
# A control character cannot begin this marker inside lyrics or diagnostics.
EXIT = b'\x1eKARAOKE_STAGE_EXIT '
CONTEXT_STAGE = 'experiments/cjk-onsets-v003/run.py'
STAGES = {str(ROOT/name): kind for kind, names in dict(
    separation=('benchmark_neural.py',),
    alignment=('align_lyrics_whisper.py', 'align_lyric_phonemes.py', 'align_repeated_lyrics.py',
               CONTEXT_STAGE, 'timing_validation.py')).items() for name in names}


def signal_group(process, number):
    """Signal a new session's leader and every descendant that is still running."""
    try:
        os.killpg(process.pid, number)
    except (ProcessLookupError, PermissionError):
        # No process is left to stop. While exited descendants still await reaping,
        # macOS reports this as EPERM instead of ESRCH.
        pass


def read_block(stream, command, timeout, started):
    remaining = timeout-(time.perf_counter()-started)
    with selectors.DefaultSelector() as selector:
        selector.register(stream, selectors.EVENT_READ)
        if remaining <= 0 or not selector.select(remaining):
            raise subprocess.TimeoutExpired(command, timeout)
    return stream.read1(65536)


def run_command(command, timeout, receive):
    """Run a stage as its own process, passing on output as it arrives."""
    started = time.perf_counter()
    with subprocess.Popen(command, cwd=ROOT.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          env={**os.environ, 'PYTHONUNBUFFERED': '1'}) as process:
        try:
            while block := read_block(process.stdout, command, timeout, started):
                receive(block)
            process.wait(timeout=max(.001, timeout-(time.perf_counter()-started)))
        except BaseException:
            process.kill()
            raise
    return process.returncode


class StageHost:
    def __init__(self, python):
        self.python, self.busy, self.writing = str(python), threading.Lock(), threading.Lock()
        self.process = subprocess.Popen([self.python, '-u', str(Path(__file__).resolve())], cwd=ROOT.parent,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env={**os.environ, 'PYTHONUNBUFFERED': '1'})

    def send(self, **request):
        assert self.process.stdin is not None
        with self.writing:
            self.process.stdin.write(json.dumps(request).encode()+b'\n')
            self.process.stdin.flush()

    def preload(self, script, function=None, *arguments):
        """Import a stage, or call its loader, ahead of need. The stage itself reports any failure."""
        try:
            self.send(preload=[str(ROOT/script), function, *arguments])
        except (OSError, ValueError):
            pass

    def run(self, command, timeout, receive):
        started, pending = time.perf_counter(), b''
        try:
            self.send(stage=command)
            while True:
                block = read_block(self.process.stdout, command, timeout, started)
                pending += block
                end = pending.find(EXIT)
                if end >= 0 and b'\n' in pending[end:]:
                    receive(pending[:end])
                    return int(pending[end+len(EXIT):].split(b'\n')[0])
                if not block:
                    receive(pending)
                    self.close()
                    return self.process.returncode or 1
                held = pending.rfind(EXIT[:1])
                ready, pending = (pending, b'') if held < 0 else (pending[:held], pending[held:])
                if ready:
                    receive(ready)
        except BaseException:
            self.close()  # Its unfinished work and output must not reach the next stage.
            raise

    def close(self):
        self.process.kill()
        self.process.wait()
        for stream in (self.process.stdin, self.process.stdout):
            try:
                assert stream is not None
                stream.close()
            except OSError:
                pass


def run_stage(hosts, command, timeout, receive):
    """Use this song's host for the stage if one is free, otherwise a new process."""
    command = [str(argument) for argument in command]
    script = command[2:3] if command[1:2] == ['-u'] else command[1:2]
    host = hosts.get(STAGES.get(script[0])) if script else None
    if (host is None or host.python != command[0] or host.process.poll() is not None
            or not host.busy.acquire(blocking=False)):
        return run_command(command, timeout, receive)
    try:
        return host.run(command[command.index(script[0]):], timeout, receive)
    finally:
        host.busy.release()


@cache
def stage_module(script):
    path = Path(script)
    if path.parent == ROOT:
        return importlib.import_module(path.stem)  # Stages import one another by this name.
    spec = importlib.util.spec_from_file_location('stage_'+path.parent.name.replace('-', '_')+'_'+path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call_stage(script, arguments):
    torch = sys.modules.get('torch')
    if torch is not None:
        torch.set_grad_enabled(True)  # As in a new process; stages choose their own setting.
    sys.argv = [script, *arguments]
    try:
        stage_module(script).main()
    except SystemExit as stop:
        if stop.code is None or isinstance(stop.code, int):
            return stop.code or 0
        print(stop.code, file=sys.stderr)
        return 1
    except Exception:
        traceback.print_exc()
        return 1
    return 0


def release_memory(script):
    """Leave the GPU empty between stages: another stage may be using it at the same time.

    Exceeding the card's memory does not fail on Windows. It can stall both stages.
    """
    if Path(script).name in ('align_lyrics_whisper.py', 'timing_validation.py'):
        stage_cache.kept.pop('read_aligner', None)  # Several times the size of the singing models.
    stage_cache.kept.pop('read_separator', None)  # Each separation stage uses another model.
    torch = sys.modules.get('torch')
    if torch is None:
        return
    for _, value in stage_cache.kept.values():
        for part in value if isinstance(value, tuple) else (value,):
            if isinstance(part, torch.nn.Module):
                part.cpu()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def serve():
    stage_cache.resident = True
    # Programs started by a stage inherit standard input; keep requests out of their reach.
    requests = os.fdopen(os.dup(0), 'rb')
    with open(os.devnull, 'rb') as nothing:
        os.dup2(nothing.fileno(), 0)
    for line in requests:
        request = json.loads(line)
        if 'preload' in request:
            script, function, *arguments = request['preload']
            try:
                module = stage_module(script)
                if function is not None:
                    getattr(module, function)(*arguments)
            except Exception:
                traceback.print_exc()
            continue
        script, *arguments = request['stage']
        status = call_stage(script, arguments)
        release_memory(script)
        sys.stdout.flush()
        sys.stderr.flush()
        os.write(1, EXIT+str(status).encode()+b'\n')


if __name__ == '__main__':
    serve()
