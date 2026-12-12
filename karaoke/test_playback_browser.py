"""Exercise the playback controls against a private room with silent media."""

import hashlib
import socket
import subprocess
import sys
from threading import Thread

import pytest
import uvicorn
from playwright.sync_api import expect, sync_playwright

from karaoke.api import create_app
from karaoke.job_schema import JobRequest


@pytest.fixture(scope='module')
def browser():
    with sync_playwright() as pw:
        # Both browsers can play the H.264 MV.
        engine = pw.webkit.launch() if sys.platform == 'darwin' else pw.chromium.launch(channel='chrome')
        with engine as instance:
            yield instance


@pytest.fixture(scope='module')
def media(tmp_path_factory):
    root = tmp_path_factory.mktemp('silence')
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error',
                    '-f', 'lavfi', '-i', 'color=s=64x64:r=8',
                    '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo',
                    '-t', '60', '-c:v', 'libx264', '-c:a', 'aac', str(root/'mv.mp4'),
                    '-t', '60', str(root/'silence.flac')], check=True)
    (root/'cues.json').write_text('[{"text":"Hi","start":2,"end":3}]')
    return dict(mv=root/'mv.mp4', subtitles=root/'cues.json',
                accompaniment=root/'silence.flac', lead_vocals=root/'silence.flac')


@pytest.fixture
def pages(tmp_path, media, browser, request):
    app = create_app(tmp_path, version='test', worker_command=lambda _: pytest.fail('unexpected preparation'))
    store, room = app.state.store, app.state.room
    state = room.read()
    for title in 'ABC':
        job, _ = store.create(JobRequest(url=f'https://www.youtube.com/watch?v=Test000000{title}', title=title), 'test')
        state['entries'].append(dict(id=title, job_id=job['id']))
        if title == getattr(request, 'param', None):
            (store.root/'preparation.pause').touch()
            continue
        artifacts = {}
        for key, path in media.items():
            data = path.read_bytes()
            (store.root/job['id']/path.name).write_bytes(data)
            artifacts[key] = dict(path=path.name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        result = dict(artifacts=artifacts, duration_seconds=60, shared_preview_gain=1, title=title)
        store.update(job['id'], status='completed', result=result)
    room.save(state)

    with socket.create_server(('127.0.0.1', 0)) as sock:
        url = f'http://127.0.0.1:{sock.getsockname()[1]}'
        server = uvicorn.Server(uvicorn.Config(app, log_level='warning', timeout_graceful_shutdown=2, ws='none'))
        thread = Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
        thread.start()
        try:
            with browser.new_context(base_url=url) as context:
                context.set_default_timeout(8000)
                errors = []
                context.on('weberror', lambda error: errors.append(error.error))
                owner, peer = context.new_page(), context.new_page()
                # Install before the app. Window listeners can run in registration order.
                owner.add_init_script("""
                  addEventListener('storage', e => {
                    if (!window.holdNotice || e.key !== 'karaokeBrowserPlaybackRequest' || !e.newValue) return;
                    e.stopImmediatePropagation();
                    window.holdNotice = false;
                    window.notice = new StorageEvent('storage', e);
                  });
                """)
                for page in (owner, peer):
                    page.goto('/')
                    page.locator('button[data-view="player"]').click()
                    expect(page.locator('#now-title')).to_have_text('A')
                    page.wait_for_function("JSON.parse(localStorage.getItem('karaokeBrowserPlayback'))?.owner")
                yield owner, peer
                assert not errors
        finally:
            server.should_exit = True
            thread.join(timeout=10)


def delay_handoff(owner):
    owner.evaluate('window.holdNotice = true')


def deliver(owner):
    owner.wait_for_function('!!window.notice', polling=20)
    owner.evaluate('dispatchEvent(notice)')


def playlist(page):
    room = page.request.get('/v1/room').json()
    return [song['id'] for song in room['entries']], [song['id'] for song in room['history']]


@pytest.mark.parametrize('button', ['next-song', 'pitch-up', 'play-toggle'])
def test_newer_play_or_pause_prevents_an_old_handoff(pages, button):
    owner, peer = pages
    session = owner.evaluate('JSON.parse(localStorage.karaokeBrowserPlayback).session')
    delay_handoff(owner)
    peer.locator(f'#{button}').click()
    owner.bring_to_front()
    owner.locator('#play-toggle').click()
    if button == 'play-toggle':
        owner.locator('#play-toggle').click()
    deliver(owner)
    peer.wait_for_function('!localStorage.karaokeBrowserPlaybackRequest')
    saved = owner.evaluate('JSON.parse(localStorage.karaokeBrowserPlayback)')
    assert saved['owner'] and saved['session'] == session
    assert saved['playback']['playing'] == (button != 'play-toggle')
    if saved['playback']['playing']:
        owner.wait_for_function('document.querySelector("#video").currentTime > .1')
    assert playlist(owner) == (list('ABC'), [])


def test_phone_tap_can_pause_before_a_late_next(pages, browser):
    owner, peer = pages
    owner.locator('#remote-toggle').click()
    owner.locator('#play-toggle').click()
    with browser.new_context(has_touch=True, is_mobile=True, viewport=dict(width=390, height=844)) as ctx:
        phone = ctx.new_page()
        phone.goto(owner.url + '?remote=1')
        expect(phone.locator('#screen-status')).to_have_text('正在播放')
        session = owner.evaluate('JSON.parse(localStorage.karaokeBrowserPlayback).session')
        delay_handoff(owner)
        peer.locator('#next-song').click()
        phone.bring_to_front()
        phone.locator('#play-toggle').tap()
        expect(phone.locator('#screen-status')).to_have_text('已暂停')
        owner.wait_for_function('!JSON.parse(localStorage.karaokeBrowserPlayback).playback.playing', polling=20)
        deliver(owner)
        expect(peer.locator('#next-song')).to_be_enabled()
        assert owner.evaluate('JSON.parse(localStorage.karaokeBrowserPlayback).session') == session
        assert owner.locator('#video').evaluate('video => video.paused')
        assert playlist(owner) == (list('ABC'), [])


# Delay publication of a real grant while the room can still send updates.
DELAY_GRANT = """(() => {
  const transaction = IDBDatabase.prototype.transaction;
  IDBDatabase.prototype.transaction = function(...args) {
    IDBDatabase.prototype.transaction = transaction;
    const tx = transaction.apply(this, args);
    tx.addEventListener('complete', event => {
      event.stopImmediatePropagation();
      window.finishGrant = () => tx.dispatchEvent(new Event('complete'));
    }, {once:true});
    return tx;
  };
})()"""


def delay_grant(owner, peer, startup):
    if startup:
        owner.goto('about:blank')
        peer.add_init_script(DELAY_GRANT)
        peer.reload()
        peer.wait_for_function('!!window.finishGrant')
    else:
        peer.evaluate(DELAY_GRANT)


def reorder(page, order):
    assert page.request.post('/v1/room/commands', data=dict(action='reorder', order=list(order))).ok
    expect(page.locator('#now-title')).to_have_text(order[0])


@pytest.mark.parametrize('when', ['held', 'handoff', 'startup', 'after_reselection'])
def test_next_only_applies_to_the_selection_at_click_time(pages, when):
    owner, peer = pages
    if when == 'held':
        owner.goto('about:blank')
        peer.locator('#next-song').hover()
        peer.mouse.down()
    else:
        delay_grant(owner, peer, startup=when != 'handoff')
        if when != 'after_reselection':
            peer.locator('#next-song').click()
        peer.wait_for_function('!!window.finishGrant')
    peer.wait_for_function('!JSON.parse(localStorage.karaokeBrowserPlayback).owner')
    for order in ('BAC', 'ABC'):
        reorder(peer, order)
    if when == 'after_reselection':
        peer.locator('#next-song').click()
    if when == 'held':
        peer.mouse.up()
    else:
        peer.evaluate('finishGrant()')
    expect(peer.locator('#next-song')).to_be_enabled()
    assert playlist(peer) == (list('BC' if when == 'after_reselection' else 'ABC'), [])
    peer.locator('#play-toggle').click()
    peer.wait_for_function('document.querySelector("#video").currentTime > .1')


@pytest.mark.parametrize('startup', [False, True])
def test_play_on_a_new_selection_replaces_an_expired_next(pages, startup):
    owner, peer = pages
    delay_grant(owner, peer, startup)
    peer.locator('#next-song').click()
    peer.wait_for_function('!!window.finishGrant')
    reorder(peer, 'BAC')
    peer.locator('#play-toggle').click()
    peer.evaluate('finishGrant()')
    peer.wait_for_function('document.querySelector("#video").currentTime > .1')
    expect(peer.locator('#now-title')).to_have_text('B')
    assert playlist(peer) == (list('BAC'), [])


def test_shortcut_does_not_retarget_mouse_release(pages):
    owner, _ = pages
    button = owner.locator('#next-song')
    button.hover()
    owner.mouse.down()
    owner.keyboard.press('n')
    expect(owner.locator('#now-title')).to_have_text('B')
    expect(button).to_be_enabled()
    owner.mouse.up()
    expect(button).to_be_enabled()
    assert playlist(owner) == (list('BC'), [])


def test_arrow_during_drag_cannot_seek_the_next_song(pages):
    owner, peer = pages
    slider = owner.locator('#seek')
    slider.focus()
    slider.hover()
    owner.mouse.down()
    assert peer.request.post('/v1/room/commands', data=dict(action='remove', entry_id='A')).ok
    expect(owner.locator('#now-title')).to_have_text('B')
    slider.press('ArrowRight')
    box = slider.bounding_box()
    assert box
    owner.mouse.move(box['x'] + .8 * box['width'], box['y'] + box['height']/2)
    owner.mouse.up()
    expect(slider).to_have_value('0')
    slider.press('ArrowRight')
    expect(slider).to_have_value('0.1')


def test_every_step_and_toggle_counts_during_one_handoff(pages):
    owner, peer = pages
    delay_handoff(owner)
    for button in ('pitch-up', 'lead-toggle', 'play-toggle'):
        peer.locator(f'#{button}').dblclick()
    deliver(owner)
    expect(owner.locator('#pitch-value')).to_have_text('+2')
    expect(owner.locator('#lead-value')).to_have_text('0%')
    saved = peer.evaluate('JSON.parse(localStorage.karaokeBrowserPlayback).playback')
    assert not saved['playing']
    assert playlist(peer) == (list('ABC'), [])


@pytest.mark.parametrize('pages', ['A'], indirect=True)
def test_handoff_before_first_output_keeps_the_ready_song(pages):
    owner, peer = pages
    # B can play before A. The old screen is still waiting for its audio.
    owner.route('**/playback?*', lambda route: route.fulfill(status=503, headers={'Retry-After':'60'}))
    with owner.expect_request('**/playback?*'):
        owner.locator('#play-toggle').click()
    expect(peer.locator('#now-title')).to_have_text('B')
    peer.bring_to_front()
    peer.locator('#lead-toggle').click()
    expect(owner.locator('#lead-value')).to_have_text('100%')
    peer.wait_for_function('document.querySelector("#video").currentTime > .1')
    expect(peer.locator('#now-title')).to_have_text('B')
    assert owner.locator('#video').evaluate('video => video.paused')
    assert playlist(peer) == (list('ABC'), [])


@pytest.mark.parametrize('buttons', [
    ('pitch-up', 'lead-toggle'), ('lead-toggle', 'pitch-up'), ('lead-toggle', 'play-toggle'),
])
def test_newer_lead_only_expires_lead_gestures(pages, buttons):
    owner, peer = pages
    owner.locator('#lead-toggle').click()
    owner.locator('#play-toggle').click()
    owner.wait_for_function('document.querySelector("#video").currentTime > .1')
    expect(peer.locator('#lead-value')).to_have_text('100%')
    delay_handoff(owner)
    # Clicks in a background Chrome tab can wait for throttled animation frames.
    peer.bring_to_front()
    for button in buttons:
        peer.locator(f'#{button}').click()
    owner.wait_for_function('!!window.notice', polling=20)
    owner.bring_to_front()
    owner.locator('#lead-down').click()
    deliver(owner)
    if 'pitch-up' in buttons:
        expect(owner.locator('#pitch-value')).to_have_text('+1')
        peer.bring_to_front()
        peer.wait_for_function('!document.querySelector("#video").paused')
    else:
        owner.wait_for_function('!JSON.parse(localStorage.karaokeBrowserPlayback).playback.playing')
        assert peer.locator('#video').evaluate('v => v.paused')
    expect(peer.locator('#lead-value')).to_have_text('95%')
    assert owner.locator('#video').evaluate('v => v.paused')
    assert playlist(peer) == (list('ABC'), [])


def test_pause_after_next_during_handoff_stops_before_output(pages):
    owner, peer = pages
    owner.locator('#play-toggle').click()
    owner.wait_for_function('JSON.parse(localStorage.karaokeBrowserPlayback).playback.played_at')
    delay_handoff(owner)
    peer.locator('#next-song').click()
    peer.locator('#pitch-up').click()
    peer.locator('#play-toggle').click()
    deliver(owner)
    expect(peer.locator('#now-title')).to_have_text('B')
    expect(peer.locator('#next-song')).to_be_enabled()
    expect(peer.locator('#pitch-value')).to_have_text('原调')
    assert not peer.evaluate('JSON.parse(localStorage.karaokeBrowserPlayback).playback.playing')
    assert playlist(peer) == (list('BC'), ['A'])


@pytest.mark.parametrize('other_tab', [False, True])
def test_preview_can_pause_a_removed_performance(pages, other_tab):
    owner, peer = pages
    page = peer if other_tab else owner
    owner.locator('#play-toggle').click()
    owner.wait_for_function('JSON.parse(localStorage.karaokeBrowserPlayback).playback.played_at')
    assert peer.request.post('/v1/room/commands', data=dict(action='remove', entry_id='A')).ok
    expect(owner.locator('#nav-count')).to_have_text('2')
    page.locator('[data-entry="C"] .entry-title button').click()
    page.get_by_role('button', name='暂停演唱并试听').click()
    page.wait_for_function('document.querySelector("#preview-player video").currentTime > .1')
    expect(owner.locator('#now-title')).to_have_text('B')
    assert owner.locator('#video').evaluate('video => video.paused')
    assert playlist(owner) == (list('BC'), ['A'])


DELAY_SOUND = """() => {
    const resume = AudioContext.prototype.resume;
    AudioContext.prototype.resume = function() {
        return resume.call(this).then(() => new Promise(r => window.finishGrant = r));
    };
}"""


@pytest.mark.parametrize('waiting', ['sound', 'grant'])
def test_seeking_during_preview_start_keeps_sound_and_position(pages, waiting):
    _, peer = pages
    peer.locator('[data-entry="C"] .entry-title button').click()
    peer.evaluate("""() => {
        const start = AudioBufferSourceNode.prototype.start;
        AudioBufferSourceNode.prototype.start = function(...args) {
            start.apply(this, args);
            window.audioStarted = true;
        };
    }""")
    peer.evaluate(DELAY_GRANT if waiting == 'grant' else DELAY_SOUND)
    button = peer.locator('.preview-controls button').first
    button.click()
    peer.wait_for_function('!!window.finishGrant')
    if waiting == 'sound':
        expect(button).to_have_text('暂停')
    peer.get_by_role('slider', name='预览进度').fill('40')
    assert not peer.locator('#preview-player video').evaluate('v => v.hasAttribute("src")')
    peer.evaluate('finishGrant()')
    peer.wait_for_function('window.audioStarted && document.querySelector("#preview-player video").currentTime > 40.1')
    assert playlist(peer) == (list('ABC'), [])


@pytest.mark.parametrize('when', ['held', 'permission', 'resumed'])
def test_old_listen_cannot_stop_a_newer_preview(pages, when):
    owner, peer = pages
    peer.locator('[data-entry="C"] .entry-title button').click()
    listen = peer.locator('.preview-controls button').first
    if when == 'resumed':
        listen.click()
        peer.wait_for_function('document.querySelector("#preview-player video").currentTime > .1')
        listen.click()
    owner.bring_to_front()
    owner.locator('[data-entry="B"] .entry-title button').click()
    button = owner.locator('.preview-controls button').first
    if when == 'held':
        button.hover(position=dict(x=8, y=5))
        owner.mouse.down()
    else:
        owner.evaluate(DELAY_SOUND)
        button.click()
        owner.wait_for_function('!!window.finishGrant')
        expect(button).to_have_text('暂停')
    position = float(peer.get_by_role('slider', name='预览进度').input_value())
    if when == 'held':
        # Keep the mouse down on the first page while the second starts.
        listen.evaluate('b => b.click()')
    else:
        peer.bring_to_front()
        listen.click()
    peer.wait_for_function('at => document.querySelector("#preview-player video").currentTime > at + .2',
                           arg=position, polling=20)
    if when == 'held':
        owner.mouse.up()
    else:
        owner.evaluate('finishGrant()')
    expect(button).to_have_text('播放')
    assert owner.locator('#preview-player video').evaluate('v => v.paused')
    assert not peer.locator('#preview-player video').evaluate('v => v.paused')


def reject_next_audition_write(page):
    page.evaluate("""() => {
        const write = Storage.prototype.setItem;
        Storage.prototype.setItem = function(key, value) {
            if (key === 'karaokeAudition') {
                Storage.prototype.setItem = write;
                throw new Error('storage unavailable');
            }
            return write.call(this, key, value);
        };
    }""")


@pytest.mark.parametrize('same_page', [False, True])
def test_preview_can_restart_after_a_rejected_release(pages, same_page):
    first, peer = pages
    first.locator('[data-entry="B"] .entry-title button').click()
    button = first.locator('.preview-controls button').first
    button.click()
    first.wait_for_function('document.querySelector("#preview-player video").currentTime > .1')
    session = first.evaluate('JSON.parse(localStorage.karaokeAudition).session')
    reject_next_audition_write(first)
    button.click()
    assert first.locator('#preview-player video').evaluate('v => v.paused')
    page = first if same_page else peer
    if not same_page:
        peer.bring_to_front()
        peer.locator('[data-entry="C"] .entry-title button').click()
    position = float(page.get_by_role('slider', name='预览进度').input_value())
    page.locator('.preview-controls button').first.click()
    page.wait_for_function('at => document.querySelector("#preview-player video").currentTime > at + .2', arg=position)
    assert page.evaluate('JSON.parse(localStorage.karaokeAudition).session') != session


def test_canceling_a_pending_preview_does_not_stop_the_song(pages):
    owner, peer = pages
    owner.locator('#play-toggle').click()
    owner.wait_for_function('document.querySelector("#video").currentTime > .1')
    peer.bring_to_front()
    peer.locator('[data-entry="C"] .entry-title button').click()
    delay_handoff(owner)
    peer.get_by_role('button', name='暂停演唱并试听').click()
    owner.wait_for_function('!!window.notice', polling=20)
    peer.get_by_role('slider', name='预览进度').press('End')
    deliver(owner)
    assert owner.evaluate('JSON.parse(localStorage.karaokeBrowserPlayback).playback.playing')
    assert peer.locator('#preview-player video').evaluate('v => v.paused')
    expect(peer.locator('.preview-controls time')).to_have_text('0:00')
    assert playlist(owner) == (list('ABC'), [])


@pytest.mark.parametrize('fault', ['media', 'storage'])
def test_successful_preview_retry_clears_the_error(pages, fault):
    _, page = pages
    page.locator('[data-entry="C"] .entry-title button').click()
    if fault == 'storage':
        page.set_viewport_size(dict(width=667, height=375))
        reject_next_audition_write(page)
    else:
        page.route('**/playback?*', lambda route: route.fulfill(status=404), times=1)
    button = page.locator('.preview-controls button').first
    button.click()
    expect(page.locator('#preview-error')).to_be_in_viewport(ratio=1)
    assert not page.evaluate('JSON.parse(localStorage.getItem("karaokeAudition"))?.owner')
    button.click()
    page.wait_for_function('document.querySelector("#preview-player video").currentTime > .1')
    expect(page.locator('#preview-error')).to_be_hidden()
    page.get_by_role('slider', name='预览进度').press('End')
    assert not page.evaluate('JSON.parse(localStorage.karaokeAudition).owner')


@pytest.mark.parametrize('pages', ['C'], indirect=True)
def test_landscape_embed_shows_storage_error_and_allows_retry(pages):
    _, page = pages
    page.route('https://www.youtube.com/embed/**', lambda route: route.fulfill(content_type='text/html', body='preview'))
    page.locator('[data-entry="C"] .entry-title button').click()
    page.set_viewport_size(dict(width=667, height=375))
    reject_next_audition_write(page)
    listen = page.get_by_role('button', name='打开预览')
    listen.click()
    expect(page.locator('#preview-error')).to_be_in_viewport(ratio=1)
    listen.click()
    expect(page.locator('#preview-player iframe')).to_be_visible()
    expect(page.locator('#preview-error')).to_be_hidden()
    expect(page.locator('#preview-add')).to_be_in_viewport(ratio=1)
    page.locator('#close-preview').click()
    assert not page.evaluate('JSON.parse(localStorage.karaokeAudition).owner')
