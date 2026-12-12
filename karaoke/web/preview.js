import {Player, bindAimedButton, bindSeek} from './player.js';

// Both a cached preview and an embed can change their offer during a press.
// Never turn "silent" into permission to make sound or pause a new song.
export function bindPreviewButton(button, aim, action, act) {
  bindAimedButton(button, (event, target, intent) => {
    if (!button.hidden && !button.disabled && target === aim() && intent === action())
      act(intent, target, event);
  }, aim, action);
}

// Preview shares the singing player's clock, buffering and independent tracks.
export function mountPreview(container, song, acquireAudio, onError) {
  const video = document.createElement('video');
  const controls = document.createElement('div');
  controls.className = 'preview-controls';
  const button = document.createElement('button');
  const listen = document.createElement('button');
  const seek = document.createElement('input');
  Object.assign(seek, {type:'range', min:0, max:song.duration, step:.1, value:0});
  seek.setAttribute('aria-label', '预览进度');
  const time = document.createElement('time');
  controls.append(button, seek, time, listen);
  container.replaceChildren(video, controls);
  const entry = {...song, id:song.job_id};
  let silent = false, singing = false, position = 0, generation = 0;
  let mayTransfer = true, audio, owns, target;
  const action = () => audio || silent ? 'pause' : singing ? 'silent' : 'listen';
  function renderButtons() {
    button.textContent = {pause:'暂停', silent:'静音预览', listen:'播放'}[action()];
    listen.hidden = Boolean(audio) || (singing ? !mayTransfer : !silent);
    listen.textContent = singing ? '暂停演唱并试听' : '有声试听';
  }
  const update = value => {
    position = Math.max(0, value);
    if (!dragging()) seek.value = position;
    const seconds = Number(seek.value);
    seek.style.setProperty('--range-fill', `${100 * seconds / song.duration}%`);
    time.textContent = `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
  };
  const pause = () => {
    generation++;
    if (silent || owns) update(silent ? video.currentTime : player.position() ?? position);
    if (position >= song.duration) update(0);
    audio?.abort();
    audio = owns = null;
    silent = false;
    player.suspend();
    renderButtons();
  };
  const player = new Player(video, update, () => { pause(); update(0); });
  const start = async muted => {
    const token = ++generation;
    const active = () => token === generation && owns();
    silent = muted;
    renderButtons();
    try {
      if (silent) {
        // Singing keeps the audio device. Fetch just the silent MV for a look.
        onError(null);
        video.src = entry.artifacts.mv;
        video.currentTime = position;
        await video.play();
        return;
      }
      await player.load(entry, position);
      if (!active()) return;
      await player.apply({current_id:entry.id, position, playing:true, started_at:Date.now()/1000,
        levels:{instrumental:1, backing_vocals:1, lead_vocals:0}}, 0, active);
    } catch (error) {
      if (token === generation) { pause(); onError(error); }
    }
  };
  const audition = async (transfer, at) => {
    // Permission belongs to this audition. Seeks only change where it starts.
    audio = new AbortController();
    const {signal} = audio;
    renderButtons();
    onError(null);
    try {
      const granted = await acquireAudio(transfer, at, {signal, unlocked:player.unlock()});
      if (!granted?.()) return;
      if (silent) update(video.currentTime);
      owns = granted;
      start(false);
    } catch (error) {
      if (!signal.aborted) onError(error);
    } finally {
      if (!signal.aborted && !owns) { audio = null; renderButtons(); }
    }
  };
  const seekTo = value => {
    if (value >= song.duration) { pause(); update(0); return; }
    update(value);
    if (silent) video.currentTime = value;
    else if (owns?.()) { player.stop(); start(false); }
  };
  player.onBuffering = seekTo;
  player.onError = error => { pause(); onError(error); };
  video.ontimeupdate = () => { if (silent) update(video.currentTime); };
  video.onended = () => { if (silent && video.ended) { pause(); update(0); } };
  bindPreviewButton(button, () => audio || target, action,
    (intent, at) => intent === 'pause' ? pause() : intent === 'silent' ? start(true) : audition(false, at));
  bindPreviewButton(listen, () => target, () => singing, audition);
  const dragging = bindSeek(seek, () => entry.id, () => update(position), seekTo, () => audio || generation);
  video.poster = entry.poster || '';
  video.preload = 'none';
  update(0);
  return {
    sync(isSinging, ownsAudio, allowTransfer, selection) {
      singing = isSinging;
      target = selection;
      mayTransfer = allowTransfer;
      if (owns && (singing || !ownsAudio)) pause();
      renderButtons();
    },
    close() {
      button.disabled = seek.disabled = listen.disabled = true;
      pause();
      player.dispose();
    },
  };
}
