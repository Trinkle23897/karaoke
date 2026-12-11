// Room revisions order commands; progress and cache updates can share a revision.
export function isStaleRoomSnapshot(incoming, current) {
  return incoming.revision < current.revision ||
    (incoming.revision === current.revision && incoming.server_time < current.server_time);
}

export function applyRoomPatch(current, patch) {
  if (!current || current.stream !== patch.stream || current.sequence !== patch.base) return null;
  const next = {...current, ...patch.changes, sequence:patch.sequence,
    server_time:patch.server_time, playback_entry:patch.playback_entry};
  for (const [key, delta] of Object.entries(patch.collections)) {
    if (key === 'history' && delta.prepend) {
      next.history = delta.upsert.concat(current.history);
      continue;
    }
    const items = new Map(current[key].map(item => [item.id, item]));
    for (const id of delta.remove) items.delete(id);
    for (const item of delta.upsert) items.set(item.id, item);
    next[key] = delta.order ? delta.order.map(id => items.get(id)) : [...items.values()];
    if (next[key].some(item => !item)) return null;
  }
  return next;
}

// Posts JSON when given a body. A failure is an Error with the HTTP status.
export async function request(path, body, timeout = 0, controller = new AbortController()) {
  const timer = timeout ? setTimeout(() => controller.abort(), timeout) : null;
  try {
    const response = await fetch(path, {signal:controller.signal, ...(body ?
      {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)} : {})});
    // A failure keeps its status even when its body is not JSON (a proxy's
    // plain "Forbidden"): callers decide whether to retry by the status.
    const data = await response.json().catch(error => { if (response.ok) throw error; return null; });
    if (!response.ok) throw Object.assign(new Error(typeof data?.detail === 'string' ? data.detail : '请求没有成功，请检查输入后重试'),
      {status:response.status});
    return data;
  } finally { clearTimeout(timer); }
}

// A quiet room still sends a heartbeat. Reopen a dead stream without polling
// room state; the new subscription starts with the current complete snapshot.
export class RoomEvents {
  // remote.query() names this page's role; its other keys handle extra events.
  constructor(receive, connection, create = url => new EventSource(url), random = Math.random, remote = {}) {
    Object.assign(this, {receive, connection, create, random, remote, attempts:0});
    this.room = null;
  }
  // HTTP replies can update a live room. After pagehide only the new stream
  // can resume playback: an old reply may still contain a removed song.
  accept(room, fromStream = false) {
    const first = !this.room;
    if (first && !fromStream) return;
    if (!first && isStaleRoomSnapshot(room, this.room)) return;
    if (fromStream) this.instance = room.stream;
    this.room = room;
    this.receive(room, first);
  }
  connect(job = '', playingEntry = '', force = false) {
    const query = new URLSearchParams(this.remote.query?.() || {}), role = query.toString();
    const changed = job !== this.job || playingEntry !== this.playingEntry || role !== this.role;
    if (this.source && !changed && !force) return;
    if (changed) this.attempts = 0;
    this.close(); this.job = job; this.playingEntry = playingEntry; this.role = role;
    this.retrying = false;
    let snapshot = null;
    if (job) query.set('job_id', job);
    if (playingEntry) query.set('playing_entry_id', playingEntry);
    const source = this.source = this.create('/v1/room/events' + (query.size ? `?${query}` : ''));
    const alive = () => {
      if (this.source !== source || this.retrying) return false;
      this.schedule(source, 45000);
      this.connection(true);
      return true;
    };
    const receive = (event, delta) => {
      if (this.source !== source || this.retrying) return;
      try {
        const value = JSON.parse(event.data);
        snapshot = delta ? applyRoomPatch(snapshot, value) : value;
        if (!snapshot) { this.retry(source); return; }
      } catch { this.retry(source); return; }
      this.attempts = 0;
      if (alive()) this.accept(snapshot, true);
    };
    source.addEventListener('room', event => receive(event, false));
    for (const [name, handle] of Object.entries(this.remote.events || {}))
      source.addEventListener(name, event => { if (alive()) handle(JSON.parse(event.data)); });
    source.addEventListener('room_patch', event => receive(event, true));
    source.addEventListener('ping', () => { if (alive()) this.attempts = 0; });
    source.onopen = alive;
    source.onerror = () => {
      this.retry(source);
    };
    this.schedule(source, 45000);
  }
  retry(source) {
    if (this.source !== source || this.retrying) return;
    this.retrying = true;
    source.close(); // Own the retry so thousands of native retries cannot synchronize.
    this.connection(false);
    const delay = Math.min(30000, 1000 * 2 ** Math.min(this.attempts++, 5));
    this.schedule(source, delay * (.5 + .5 * this.random()), true);
  }
  schedule(source, delay, reconnect = false) {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => {
      if (this.source !== source) return;
      if (reconnect) this.connect(this.job, this.playingEntry, true);
      else this.retry(source);
    }, delay);
  }
  close() {
    clearTimeout(this.timer);
    this.source?.close(); this.source = null;
  }
  suspend() {
    this.close();
    this.connection(false);
    this.room = null;
  }
}

export function queueToTop(entries, id, playingIds = []) {
  const ids = entries.map(entry => entry.id);
  const playing = ids.filter(item => (Array.isArray(playingIds) ? playingIds : [playingIds]).includes(item));
  if (!ids.includes(id) || playing.includes(id)) return null;
  const first = [...playing, id];
  const order = [...first, ...ids.filter(item => !first.includes(item))];
  return order.some((item, index) => item !== ids[index]) ? order : null;
}

export function queueTopCandidates(entries, playingIds = []) {
  const playing = new Set(playingIds);
  const count = entries.filter(entry => playing.has(entry.id)).length;
  const pinned = entries.slice(0, count).every(entry => playing.has(entry.id));
  return new Set(entries.filter((entry, index) => !playing.has(entry.id) && (!pinned || index !== count))
    .map(entry => entry.id));
}

export function preparationRetry(entry) {
  if (entry?.status === 'completed' && entry.video_refresh_error)
    return {action:'retry', label:'重试更新'};
  if (entry?.status === 'failed' || (entry?.status === 'queued' && entry.next_retry_at))
    return {action:'retry', label:'重试'};
  return null;
}

const bounded = (value, min, max, fallback) => Number.isFinite(value) ? Math.max(min, Math.min(max, value)) : fallback;

// Only claims contend. Progress and the final pagehide save are synchronous
// single-writer operations. A short transaction serializes claims on LAN HTTP,
// where Web Locks may be unavailable. It stores only the last grant.
function grantPlayback(claim) {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open('karaokePlayback', 1);
    open.onupgradeneeded = () => open.result.createObjectStore('grant');
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const db = open.result, tx = db.transaction('grant', 'readwrite');
      const store = tx.objectStore('grant'), previous = store.get(0);
      let session;
      previous.onsuccess = () => {
        session = claim(previous.result);
        if (session) store.put(session, 0);
      };
      tx.oncomplete = () => resolve(Boolean(session));
      tx.onabort = () => reject(tx.error);
      db.close();
    };
  });
}

export class PlaybackTabs {
  constructor(storage, id, tabStorage, grant = grantPlayback) {
    this.storage = storage; this.id = id; this.key = 'karaokeBrowserPlayback';
    this.tabStorage = tabStorage;
    this.grant = grant;
    this.sequence = 0;
    let saved;
    try { saved = JSON.parse(tabStorage?.getItem('karaokePlayback') || 'null'); } catch { /* Start fresh. */ }
    this.suspendedSession = saved?.session ?? null;
    this.record = {revision:0, change:null, session:this.suspendedSession, owner:null, playback:saved?.playback ?? saved ?? {}};
    this.read();
  }
  read() {
    try {
      const raw = this.storage?.getItem(this.key);
      if (raw && raw !== this.raw) {
        const saved = JSON.parse(raw);
        if (Number.isSafeInteger(saved.revision) && saved.playback) {
          this.raw = raw;
          this.record = {...saved, change:saved.change || `${saved.owner}:${saved.revision}`,
            session:saved.session || saved.owner};
        }
      }
    } catch { /* Keep the last valid record. */ }
    return this.record;
  }
  owns(session) {
    const current = this.read();
    return !this.claiming && current.owner === this.id && (session === undefined || current.session === session);
  }
  write(playback, {claim = false, release = false, expectedSession, abandoned = false} = {}) {
    const current = this.read();
    if (claim ? ((current.owner && !abandoned) || current.session !== expectedSession) : current.owner !== this.id) return false;
    const change = `${this.id}:${++this.sequence}`;
    const record = {revision:current.revision+1, change, session:claim ? change : current.session,
      owner:release ? null : this.id, playback};
    const value = JSON.stringify(record);
    try { this.storage?.setItem(this.key, value); } catch {
      // Do not commit a shared grant if its record could not be saved.
      if (claim && !this.raw) this.storage = null;
      return false;
    }
    // The saved record must not share mutable levels or pending operations with the player.
    this.record = JSON.parse(value);
    this.raw = value;
    if (claim && this.storage) {
      try { this.tabStorage?.setItem('karaokePlayback', JSON.stringify({session:record.session})); } catch { /* Optional. */ }
    }
    return true;
  }
  listen(yieldAudio) {
    if (!this.storage || this.onStorage) return;
    if (typeof BroadcastChannel !== 'undefined') {
      this.channel = new BroadcastChannel(this.key);
      this.channel.onmessage = ({data}) => { if (this.owns(data)) yieldAudio(); };
    }
    this.onStorage = e => {
      if (e.key === this.key) this.checkRelease?.();
      if (e.key === this.key+'Request' && this.owns(e.newValue)) yieldAudio();
    };
    window.addEventListener('storage', this.onStorage);
  }
  waitForRelease(session) {
    return new Promise(resolve => {
      const done = () => { clearTimeout(timer); this.checkRelease = null; resolve(); };
      const timer = setTimeout(done, 1800);
      this.checkRelease = () => {
        const record = this.read();
        if (!this.claiming || !record.owner || record.session !== session) done();
      };
      if (this.channel) this.channel.postMessage(session);
      else {
        this.storage.removeItem(this.key+'Request');
        this.storage.setItem(this.key+'Request', session);
      }
      this.checkRelease();
    });
  }
  acquire(restore = false) {
    if (this.claiming) return this.claiming;
    const current = this.read(), expectedSession = current.session, saved = this.suspendedSession;
    if (restore) {
      this.suspendedSession = undefined;
      if (current.owner || saved === undefined || (saved !== null && saved !== expectedSession)) return Promise.resolve(false);
    } else if (current.owner === this.id) return Promise.resolve(true);

    const pending = Promise.resolve().then(async () => {
      if (pending !== this.claiming) return false;
      let abandoned = false;
      if (current.owner) {
        await this.waitForRelease(expectedSession);
        if (pending !== this.claiming || this.read().session !== expectedSession) return false;
        if (this.record.owner) {
          abandoned = window.confirm('另一个播放页没有回应。确定已经关闭那个页面，再接管播放？');
          if (!abandoned) return false;
        }
      }
      const claim = previous => {
        if (pending !== this.claiming || (previous && previous !== expectedSession)) return null;
        const {playback} = this.read();
        // A fresh tab may bring the display back online, but must stay silent.
        const value = restore && (saved === null || !this.raw) ? {...playback, playing:false} : playback;
        return this.write(value, {claim:true, expectedSession, abandoned}) ? this.record.session : null;
      };
      if (!this.storage) return Boolean(claim());
      try {
        const shared = await this.grant(claim);
        return pending === this.claiming && (shared || (!this.storage && Boolean(claim())));
      } catch (error) {
        // Private browsing can deny IndexedDB entirely. Never fall back over
        // another tab's grant; an isolated page only starts on a local tap.
        if (this.read().owner || pending !== this.claiming) throw error;
        this.storage = null;
        this.record.playback.playing = false;
        return Boolean(claim());
      }
    }).finally(() => { if (this.claiming === pending) this.claiming = null; });
    return this.claiming = pending;
  }
  suspend(playback) {
    if (this.claiming) playback = {...this.read().playback, playing:false};
    this.claiming = null;
    this.checkRelease?.();
    this.channel?.close();
    this.channel = null;
    if (this.onStorage) window.removeEventListener('storage', this.onStorage);
    this.onStorage = null;
    if (!this.owns() || !this.write(playback, {release:true})) return false;
    this.suspendedSession = this.record.session;
    return true;
  }
}

// Only the playlist and preparation results belong to the room. Transport is
// private to this browser. Only an already-running performance may outlive a
// queue removal on another device; paused/restored selections must be current.
export class LocalPlayback {
  constructor(saved = {}) {
    this.entry = saved?.entry?.id && saved.entry.job_id ? saved.entry : null;
    this.selection = saved?.selection || 0;
    this.roomRevision = saved?.room_revision || 0;
    this.state = {playing:saved?.playing === true, load_error:saved?.load_error || '',
      position:bounded(saved?.position, 0, Infinity, 0), started_at:null,
      levels:{instrumental:1, backing_vocals:1, lead_vocals:bounded(saved?.levels?.lead_vocals, 0, 1, 0)},
      pitch_semitones:Math.round(bounded(saved?.pitch_semitones, -6, 6, 0))};
    this.playedAt = saved?.played_at || null;
    this.positioned = saved?.positioned ?? (this.state.position > 0);
    this.live = false;
    this.livePosition = null;
    this.skipped = new Set(saved?.skipped_ids || []);
    this.state.lead_restore = this.state.levels.lead_vocals || bounded(saved?.lead_restore, 0, 1, 1) || 1;
    // Older builds could infer a finish from a missing row in a stale snapshot.
    this.pendingFinishes = (saved?.pending_finishes || []).map(item =>
      !item.action || (saved.room_revision == null && item.action === 'finish' && item.playback_started_at != null)
        ? {...item, action:'confirm'} : item);
  }

  reconcile(room, clockOffset = 0, owner = true) {
    this.canRecord = room.playback_protocol === 1;
    this.behind = room.revision < this.roomRevision;
    if (!this.behind) {
      this.roomRevision = room.revision ?? this.roomRevision;
      this.updateSelection(room, clockOffset, owner);
    }
    return {...room, ...this.state, current_id:this.entry?.id || null};
  }

  updateSelection(room, clockOffset, owner) {
    if (this.skipped.size) this.skipped = new Set(room.entries.filter(e => this.skipped.has(e.id)).map(e => e.id));
    const available = entry => !this.skipped.has(entry.id) && !this.isFinished(entry.id);
    const first = room.entries.find(available) || null;
    // A manual seek back to zero is still a selection. Only the tab actually
    // playing may keep a removed entry, including while it refills its buffers.
    const idle = !this.positioned && this.playedAt === null &&
      (!this.state.playing || this.entry?.status !== 'completed');
    if (!this.entry || (idle && this.entry.id !== first?.id)) this.select(first, this.state.playing);
    else {
      const queued = room.entries.find(entry => entry.id === this.entry.id);
      const watched = room.playback_entry?.job_id === this.entry.job_id ? room.playback_entry : null;
      const updated = queued || watched || room.library?.find(entry => entry.job_id === this.entry.job_id);
      const continuing = owner ? this.live : this.state.playing && this.playedAt !== null;
      if (!queued && !continuing) {
        if (owner && this.playedAt !== null && !room.history?.some(song => song.id === this.entry.id))
          this.finish('record_played', clockOffset);
        this.select(first, this.state.playing);
      } else if (updated) this.entry = {...updated, id:this.entry.id};
    }
    if (this.state.playing && this.entry?.status !== 'completed') {
      const ready = room.entries.find(entry => entry.status === 'completed' && available(entry));
      if (ready) this.select(ready, true);
    }
  }

  select(entry, playing) {
    if (this.entry?.id !== entry?.id) this.selection++;
    this.entry = entry;
    // Playing is this browser's intent. An empty queue waits without a clock;
    // finishing the last song must not discard the request to keep singing.
    Object.assign(this.state, {position:0, playing, started_at:null, load_error:'', pitch_semitones:0});
    this.playedAt = null;
    this.positioned = false;
    this.live = false;
    this.livePosition = null;
  }

  position() {
    return this.state.started_at === null ? this.state.position : this.livePosition;
  }

  get allSkipped() { return !this.entry && this.skipped.size > 0; }

  observe(entryId, startedAt, position) {
    if (entryId !== this.entry?.id || startedAt == null || startedAt !== this.state.started_at ||
        !Number.isFinite(position)) return;
    this.livePosition = Math.max(this.state.position, position);
    const elapsed = this.livePosition - this.state.position;
    if (elapsed > 0 && !this.live) {
      this.live = true;
      this.playedAt ??= Date.now()/1000 - elapsed;
      this.skipped.clear(); // A different song has actually started.
    }
  }

  isFinished(id) { return this.pendingFinishes.some(item => item.entry_id === id && ['finish','remove'].includes(item.action)); }

  confirmLegacy(entries, confirm) {
    for (const item of this.pendingFinishes) {
      if (item.action !== 'confirm') continue;
      const song = entries.find(e => e.id === item.entry_id);
      if (song && confirm(song)) item.action = 'finish';
      else if (!song && item.playback_started_at != null) item.action = 'record_played';
      else this.pendingFinishes = this.pendingFinishes.filter(other => item !== other);
    }
  }

  finish(action, clockOffset) {
    const finished = {action, entry_id:this.entry.id,
      playback_started_at:this.playedAt === null ? null : this.playedAt + clockOffset};
    this.pendingFinishes.push(finished);
    return finished;
  }

  get nextFinish() {
    return this.pendingFinishes.find(({action}) =>
      action === 'finish' || action === 'remove' || (action === 'record_played' && this.canRecord));
  }

  // Keep the original action until acknowledged, even across browser handoff.
  async flushFinishes(send, accept, owns = () => true) {
    if (this.flushing) return this.flushing;
    this.flushing = (async () => {
      while (owns() && !this.behind) {
        const finished = this.nextFinish;
        if (!finished) break;
        const updated = await send(finished);
        if (!owns()) return;
        this.pendingFinishes = this.pendingFinishes.filter(item => item !== finished);
        accept(updated);
      }
    })();
    try { await this.flushing; } finally { this.flushing = null; }
  }

  command(action, extra, entries, clockOffset = 0) {
    const state = this.state;
    if (extra.entry_id !== undefined && extra.entry_id !== (this.entry?.id ?? null)) return null;
    if (this.behind && !['lead','pitch','pause','play'].includes(action)) return null;
    let finished;
    if (action === 'remove' && extra.remove_id && extra.remove_id !== this.entry?.id) {
      if (this.isFinished(extra.remove_id) || !entries.some(e => e.id === extra.remove_id)) return null;
      finished = {action, entry_id:extra.remove_id, playback_started_at:null};
      this.pendingFinishes.push(finished);
      return {finished};
    }
    if (['next','remove'].includes(action)) {
      if (this.entry) {
        if (action === 'next' && (extra.waiting || this.entry.status !== 'completed')) this.skipped.add(this.entry.id);
        else if (!entries.some(e => e.id === this.entry.id)) {
          if (this.playedAt !== null) finished = this.finish('record_played', clockOffset);
        }
        else finished = this.finish(action === 'remove' ? 'remove' : 'finish', clockOffset);
      }
      const target = entries.find(entry => entry.id !== this.entry?.id && !this.skipped.has(entry.id) && !this.isFinished(entry.id));
      this.select(target || null, state.playing);
    } else if (action === 'lead') {
      state.levels.lead_vocals = bounded(extra.level, 0, 1, state.levels.lead_vocals);
      if (state.levels.lead_vocals > 0) state.lead_restore = state.levels.lead_vocals;
    } else if (action === 'pitch') {
      state.pitch_semitones = extra.pitch_semitones;
    } else if (action === 'play') {
      if (this.allSkipped) this.skipped.clear();
      state.load_error = '';
      state.playing = true;
    } else if (action === 'pause' || action === 'load_error') {
      if (action === 'load_error') {
        this.positioned = true; // Retry this selection, even before the first frame.
        state.load_error = extra.message;
      }
      Object.assign(state, {position:this.position(), playing:false, started_at:null});
      this.live = false;
      this.livePosition = null;
    } else if (this.entry) {
      if (action === 'restart' || action === 'seek') {
        this.positioned = true;
        state.position = action === 'restart' ? 0 : bounded(extra.position, 0, Math.max(0, (this.entry.duration || 0)-.05), 0);
        state.started_at = null;
      } else if (action === 'ready' && state.playing && state.started_at === null && this.entry.status === 'completed') {
        this.positioned = true;
        const delay = state.position === 0 ? Math.max(0, -(this.entry.opening_countdown?.start || 0)) : 0;
        this.livePosition = state.position;
        state.started_at = Date.now()/1000 + delay;
      } else if (action === 'buffering' && state.playing && state.started_at !== null && extra.playback_started_at === state.started_at) {
        Object.assign(state, {position:extra.position, started_at:null});
      }
    }
    return {finished};
  }

  save() {
    const {started_at, ...state} = this.state; // A new owner must establish its own output clock.
    return {...state, entry:this.entry, selection:this.selection, room_revision:this.roomRevision,
      position:this.position(), positioned:this.positioned,
      played_at:this.playedAt, pending_finishes:this.pendingFinishes, skipped_ids:[...this.skipped]};
  }
}
