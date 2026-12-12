// Room revisions order commands; progress and cache updates can share a revision.
export function isStaleRoomSnapshot(incoming, current) {
  if (incoming.revision !== current.revision) return incoming.revision < current.revision;
  if (incoming.stream && incoming.stream === current.stream && incoming.sequence !== current.sequence)
    return incoming.sequence < current.sequence;
  return incoming.server_time < current.server_time;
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
    const newRoom = first || room.room_id !== this.room.room_id || (room.stream && room.stream !== this.instance);
    if (newRoom ? !fromStream : isStaleRoomSnapshot(room, this.room)) return false;
    if (fromStream) this.instance = room.stream;
    this.room = room;
    this.receive(room, first, fromStream);
    return true;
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
// Leave output to schedule even if a pause or handoff landed on the last sample.
const playablePosition = (position, duration) => bounded(position, 0, Math.max(0, (duration ?? Infinity) - .05), 0);

// Only claims contend. Progress and the final pagehide save are synchronous
// single-writer operations. A short transaction serializes claims on LAN HTTP,
// where Web Locks may be unavailable. It stores only the last grant.
function grantPlayback(claim, key) {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open('karaokePlayback', 1);
    open.onupgradeneeded = () => open.result.createObjectStore('grant');
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const db = open.result, tx = db.transaction('grant', 'readwrite');
      const store = tx.objectStore('grant'), previous = store.get(key);
      let session;
      previous.onsuccess = () => {
        session = claim(previous.result);
        if (session) store.put(session, key);
        else if (session === '') store.delete(key);
      };
      tx.oncomplete = () => resolve(session != null);
      tx.onabort = () => reject(tx.error);
      db.close();
    };
  });
}

const HANDOFF_MS = 1800;
export const playbackKey = 'karaokeBrowserPlayback';
export const controlGroup = action => action === 'lead' || action === 'pitch' ? action : 'transport';

// Absolute control values are also the offer for the next tap, even before
// the screen confirms them. Never preview a queue edit or start a clock.
export function setControl(view, action, extra) {
  if (action === 'lead') {
    const level = bounded(extra.level, 0, 1, view.levels.lead_vocals);
    view.levels = {...view.levels, lead_vocals:level};
    if (level > 0) view.lead_restore = level;
  } else if (action === 'pitch') view.pitch_semitones = extra.pitch_semitones;
  else if (action === 'play' || action === 'pause') view.playing = action === 'play';
}

const selectionKey = (room, stream, selection, entry) => `${room}:${stream}:${selection}:${entry?.id}`;
export function playbackTarget({session, playback}, group = 'transport', local) {
  const selection = local?.selectionKey ?? selectionKey(playback.room_id, playback.room_stream, playback.selection || 0, playback.entry);
  return `${session}:${selection}:${group}:${(local || playback).revisions?.[group] || 0}`;
}

// Even a mixer gesture that transfers sound must respect a newer play/pause.
// Progress saves and controls in unrelated groups don't expire the request.
export function handoffTarget(record, group = 'transport', local) {
  const target = playbackTarget(record, group, local);
  return group === 'transport' ? target : `${target}:${(local || record.playback).revisions?.transport || 0}`;
}

// Releasing a tab silences it. A ready song already chosen for playback
// retains its position even if its first sample hasn't arrived.
function silentSelection(playback) {
  const paused = {...playback, playing:false};
  if (playback.playing && playback.entry?.status === 'completed') paused.positioned = true;
  return paused;
}

export class PlaybackTabs {
  constructor(storage, id, tabStorage, {grant = grantPlayback, key = playbackKey} = {}) {
    this.storage = storage; this.id = id; this.key = key;
    this.requestKey = key+'Request';
    this.tabStorage = tabStorage;
    this.grant = claim => grant(claim, key === playbackKey ? 0 : key);
    this.sequence = 0;
    let saved;
    try { saved = JSON.parse(tabStorage?.getItem('karaokePlayback') || 'null'); } catch { /* Start fresh. */ }
    this.suspendedSession = saved?.session ?? null;
    this.record = {revision:0, change:null, session:null, owner:null, playback:saved?.playback ?? saved ?? {}};
    this.read();
  }
  read() {
    if (!this.storage) return this.record;
    try {
      const raw = this.storage.getItem(this.key);
      if (raw === this.raw) return this.record;
      if (raw) {
        const saved = JSON.parse(raw);
        if (Number.isSafeInteger(saved.revision) && saved.playback) {
          this.raw = raw;
          this.record = {...saved, change:saved.change || `${saved.owner}:${saved.revision}`,
            session:saved.session || saved.owner};
          return this.record;
        }
      }
    } catch { /* A missing or unreadable record cannot confer ownership. */ }
    if (this.raw) {
      this.raw = null;
      this.record = {...this.record, change:null, owner:null, session:null, playback:{...this.record.playback, playing:false}};
    }
    return this.record;
  }
  owns(session) {
    const current = this.read();
    return !this.claiming && current.owner === this.id && (session === undefined || current.session === session);
  }
  write(playback, {session, release = false} = {}) {
    const current = this.read();
    if (!session && current.owner !== this.id) return false;
    const change = `${this.id}:${++this.sequence}`;
    const record = {revision:current.revision+1, change, session:session ?? current.session,
      owner:release ? null : this.id, playback};
    const value = JSON.stringify(record);
    try { this.storage?.setItem(this.key, value); } catch { return false; }
    // The saved record must not share mutable levels or pending operations with the player.
    this.record = JSON.parse(value);
    this.raw = value;
    if (session && this.storage) {
      try { this.tabStorage?.setItem('karaokePlayback', JSON.stringify({session:record.session})); } catch { /* Optional. */ }
    }
    return true;
  }
  listen(yieldAudio) {
    if (!this.storage || this.onStorage) return;
    // The notification must follow the write in the receiving tab. A
    // separate BroadcastChannel message can arrive before the shared value.
    this.onStorage = ({key, newValue:value}) => {
      if (key === this.key || key === this.requestKey || key === null) this.checkRelease?.();
      if (key !== this.requestKey || !value) return;
      let notice;
      try {
        if (value !== this.storage?.getItem(this.requestKey)) return;
        notice = JSON.parse(value);
      } catch { return; }
      if (!notice?.target) return;
      const elapsed = Date.now() - notice.at;
      if (elapsed < 0 || elapsed >= HANDOFF_MS || !this.owns()) return;
      // Validate before stopping sound. The same session may already be
      // singing a different selection, including the same song a second time.
      if (notice.target !== handoffTarget(this.record, notice.group) || yieldAudio(notice) === false) this.withdraw(value);
    };
    window.addEventListener('storage', this.onStorage);
  }
  withdraw(value) {
    try {
      if (this.storage.getItem(this.requestKey) === value) this.storage.removeItem(this.requestKey);
    } catch { /* The notice also expires if this page disappears. */ }
  }
  waitForRelease(target, {group, pause = false, isRetired, signal} = {}) {
    if (this.checkRelease || signal?.aborted || handoffTarget(this.read(), group) !== target) return Promise.resolve(false);
    return new Promise(resolve => {
      const retired = isRetired?.(), id = `${this.id}:${++this.sequence}`;
      const value = JSON.stringify({id, target, group, pause, retired, at:Date.now()});
      this.storage.setItem(this.requestKey, value);
      const done = valid => {
        clearTimeout(timer);
        signal?.removeEventListener('abort', cancel);
        this.checkRelease = null;
        this.withdraw(value);
        resolve(valid);
      };
      const cancel = () => done(false);
      this.checkRelease = (expired = false) => {
        const record = this.read();
        // Pausing a removed entry can select the next song. Only the pause
        // saved for this request can authorize that change of target.
        if (pause && record.playback.audition_pause === id && record.owner && !record.playback.playing)
          return done(playbackTarget(record));
        if (handoffTarget(record, group) !== target) return done(false);
        if (!record.owner) return done(!pause);
        if (isRetired?.() !== retired) return done(false);
        try {
          if (this.storage.getItem(this.requestKey) !== value) return done(false);
        } catch { return done(false); }
        if (expired) done(!pause);
      };
      const timer = setTimeout(this.checkRelease, HANDOFF_MS, true);
      signal?.addEventListener('abort', cancel, {once:true});
      this.checkRelease();
    });
  }
  // A preview borrows the sound output, never the screen's session. Closing
  // it before the pause withdraws the notice; after the pause the screen stays.
  async pauseOwner(target, signal) {
    const {session, owner} = this.read();
    if (this.claiming || !owner) return false;
    const paused = await this.waitForRelease(target, {pause:true, signal});
    const record = this.read();
    return paused && !signal.aborted && owner === record.owner && session === record.session &&
      !record.playback.playing && playbackTarget(record) === paused ? paused : false;
  }
  acquire({restore = false, preselection, group, target = handoffTarget(this.read(), group), isRetired,
    signal, prompt = true, allowIsolated = this.key === playbackKey, allowed = () => true} = {}) {
    if (signal?.aborted || !allowed()) return Promise.resolve(false);
    if (!this.storage && !allowIsolated) return Promise.resolve(false);
    const current = this.read(), expectedSession = current.session, saved = this.suspendedSession;
    if (handoffTarget(current, group) !== target || (preselection && current.owner)) return Promise.resolve(false);
    if (this.claiming) return this.claiming;
    if (restore) {
      this.suspendedSession = undefined;
      if (current.owner || saved === undefined || (saved !== null && saved !== expectedSession)) return Promise.resolve(false);
    } else if (current.owner === this.id) return Promise.resolve(true);

    const cancel = () => { if (this.claiming === pending) this.cancelClaim(); };
    const pending = Promise.resolve(this.rollback).then(async () => {
      const active = () => pending === this.claiming && allowed() && handoffTarget(this.read(), group) === target;
      if (!active()) return false;
      let abandoned = false;
      if (current.owner) {
        const valid = await this.waitForRelease(target, {isRetired, group});
        if (!valid || !active()) return false;
        if (this.record.owner) {
          abandoned = prompt && window.confirm(this.key === playbackKey ?
            '另一个播放页没有回应。确定已经关闭那个页面，再接管播放？' :
            '另一个试听页没有回应。确定已经关闭那个页面，再使用声音？');
          if (!abandoned) return false;
        }
      }
      const session = `${this.id}:${++this.sequence}`;
      const eligible = () => active() && (!this.record.owner || abandoned);
      const publish = () => {
        if (!eligible()) return false;
        let playback = this.record.playback;
        if (restore || preselection) {
          // Startup can share this grant with a click. Keep every change of
          // selection seen while waiting, even if the queue head is back to A.
          const latest = preselection?.() || playback;
          const resume = restore && saved != null && this.raw && latest.room_id === playback.room_id;
          playback = resume ? {...latest, playing:playback.playing} : silentSelection(latest);
        }
        return this.write(playback, {session});
      };
      if (!this.storage) return publish();
      let prior;
      const reserve = expected => this.grant(previous => {
        prior = previous || null;
        return eligible() && (!previous || previous === expected) ? session : null;
      });
      try {
        if (!await reserve(expectedSession)) {
          // A contender that just lost a live handoff must not steal it back.
          if (restore || !prompt || (current.owner && !abandoned) || !eligible() || !prior || prior === expectedSession ||
              !window.confirm(this.key === playbackKey ? '播放权与本机记录不一致。确定已关闭其他播放页，再恢复播放权？' :
                '试听记录不一致。确定已关闭其他试听页，再使用声音？') ||
              !await reserve(prior)) return false;
        }
        // Only a committed grant may be published. Undo our own reservation
        // if the page left or the shared record could not be written.
        if (publish()) return true;
        await this.grant(latest => latest === session ? prior || '' : null);
        if (!eligible()) return false;
        if (this.raw || prior) throw new Error('未能保存播放权');
      } catch (error) {
        if (prior !== undefined || this.raw || !eligible()) throw error;
      }
      // A failed first write is no reason to isolate just the preview. It
      // can play without shared storage only if the screen already does.
      if (!allowIsolated) return false;
      this.storage = null;
      this.record.playback.playing = false;
      return publish();
    }).finally(() => {
      signal?.removeEventListener('abort', cancel);
      if (this.claiming === pending) this.claiming = null;
    });
    signal?.addEventListener('abort', cancel);
    return this.claiming = pending;
  }
  cancelClaim() {
    // A cancelled claim can still hold a committed IndexedDB reservation.
    // Wait for its rollback before comparing a new grant with shared storage.
    if (this.claiming) this.rollback = this.claiming.catch(() => {});
    this.claiming = null;
    this.checkRelease?.(true);
  }
  suspend(playback) {
    this.cancelClaim();
    const owned = this.owns();
    // If the write failed, other tabs still see an owner. Stay reachable.
    if (owned && !this.write(playback, {release:true})) return false;
    if (this.onStorage) window.removeEventListener('storage', this.onStorage);
    this.onStorage = null;
    if (owned) this.suspendedSession = this.record.session;
    return owned;
  }
}

// Only the playlist and preparation results belong to the room. Transport is
// private to this browser. Only an already-running performance may outlive a
// queue removal on another device; paused/restored selections must be current.
export class LocalPlayback {
  // Unclaimed screens can preselect but cannot resume or publish. Keep the
  // same view until the saved record changes, including across A -> B -> A.
  static fromTab({owner, playback}) {
    return new LocalPlayback(owner ? playback : silentSelection(playback));
  }
  constructor(saved = {}) {
    this.entry = saved?.entry?.id && saved.entry.job_id ? saved.entry : null;
    this.selection = saved?.selection || 0;
    this.revisions = {transport:0, lead:0, pitch:0, ...saved?.revisions};
    this.auditionPause = saved?.audition_pause;
    this.roomId = saved?.room_id;
    this.otherFinishes = saved?.other_finishes;
    this.cursor = {revision:saved?.room_revision || 0, stream:saved?.room_stream, sequence:saved?.room_sequence};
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
        ? {...item, action:'confirm'} : {...item});
  }

  // Only a fresh room stream may switch databases. Retain outstanding writes
  // for the original database without ever sending them to its replacement.
  forRoom({room_id:roomId, revision, entries}) {
    if (!roomId || roomId === this.roomId || (!this.roomId && revision >= this.cursor.revision)) return this;
    const other = {...this.otherFinishes}, pending = [...(other[roomId] || [])];
    delete other[roomId];
    // An older browser record has no database ID. After a revision reset,
    // keep its operations aside until an original entry UUID reappears.
    if (other.legacy?.some(item => entries.some(entry => entry.id === item.entry_id))) {
      pending.push(...other.legacy);
      delete other.legacy;
    }
    if (this.pendingFinishes.length) other[this.roomId || 'legacy'] = this.pendingFinishes;
    return new LocalPlayback({room_id:roomId, room_revision:0, selection:this.selection+1,
      levels:this.state.levels, lead_restore:this.state.lead_restore, pending_finishes:pending, other_finishes:other});
  }

  needsRoom(room) {
    return (this.roomId != null && this.roomId !== room.room_id) || isStaleRoomSnapshot(room, this.cursor);
  }

  reconcile(room, clockOffset = 0, owner = true) {
    this.canRecord = room.playback_protocol === 1;
    this.behind = this.needsRoom(room);
    if (owner && !this.behind) {
      if (room.stream !== this.cursor.stream) this.auditionPause = undefined;
      this.roomId = room.room_id;
      this.cursor = {revision:room.revision ?? this.cursor.revision, stream:room.stream, sequence:room.sequence};
      this.updateSelection(room, clockOffset);
    } else if (!owner && !this.behind && this.entry) {
      // Followers can show preparation progress. Only the owner's saved
      // selection decides which song and media are ready for a gesture.
      const row = room.entries.find(entry => entry.id === this.entry.id);
      if (row?.job_id === this.entry.job_id && row.status === this.entry.status &&
          row.playback_version === this.entry.playback_version) this.entry = row;
    }
    return {...room, ...this.state, current_id:this.entry?.id || null};
  }

  updateSelection(room, clockOffset) {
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
      if (!queued && !this.live) {
        if (this.playedAt !== null && !room.history?.some(song => song.id === this.entry.id))
          this.finish('record_played', clockOffset);
        this.select(first, this.state.playing);
      } else if (updated) this.entry = {...updated, id:this.entry.id};
    }
    if (this.state.playing && this.entry?.status !== 'completed') {
      const ready = room.entries.find(entry => entry.status === 'completed' && available(entry));
      if (ready) this.select(ready, true);
    }
    if (this.state.playing && this.state.started_at === null && this.entry?.duration > 0)
      this.state.position = playablePosition(this.state.position, this.entry.duration);
  }

  select(entry, playing) {
    if (this.entry?.id !== entry?.id) {
      this.selection++;
      this.auditionPause = undefined;
    }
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

  get selectionKey() { return selectionKey(this.roomId, this.cursor.stream, this.selection, this.entry); }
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

  isFinished(id) { return this.pendingFinishes.some(item => !item.confirmed && item.entry_id === id && ['finish','remove'].includes(item.action)); }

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
    this.pendingFinishes.push({action, entry_id:this.entry.id,
      playback_started_at:this.playedAt === null ? null : this.playedAt + clockOffset});
  }

  get nextFinish() {
    return this.pendingFinishes.find(({action}) =>
      action === 'finish' || action === 'remove' || (action === 'record_played' && this.canRecord));
  }

  // Only an unconfirmed action needs a POST. If writing the receipt fails,
  // keep it with the original operation through retry and handoff.
  async flushFinishes(send, accept, owns = () => true, persist = () => true) {
    if (this.flushing) return;
    this.flushing = true;
    try {
      while (owns() && !this.behind) {
        const finished = this.nextFinish;
        if (!finished) break;
        if (!finished.confirmed) {
          const updated = await send({...finished});
          if (!owns()) return;
          finished.confirmed = true;
          accept(updated);
          if (!owns()) return;
        }
        const pending = this.pendingFinishes.filter(item => item !== finished);
        if (!persist({...this.save(), pending_finishes:pending})) throw new Error('未能保存歌单回执');
        this.pendingFinishes = pending;
      }
    } finally { this.flushing = false; }
  }

  // Stage only the mutable state. Keep the original clock on failure and
  // the same receipt objects across commands while a POST is in flight.
  applyCommand(action, extra, room, clockOffset, persist) {
    const next = Object.assign(Object.create(LocalPlayback.prototype), this, {
      state:{...this.state}, skipped:new Set(this.skipped), pendingFinishes:[...this.pendingFinishes],
    });
    if (!next.command(action, extra, room.entries, clockOffset)) return null;
    const view = next.reconcile(room, clockOffset);
    if (action === 'pause') next.auditionPause = extra.audition;
    if (!persist(next.save())) return null;
    Object.assign(this, next);
    return view;
  }

  command(action, extra, entries, clockOffset = 0) {
    const state = this.state;
    if (extra.entry_id !== undefined && extra.entry_id !== (this.entry?.id ?? null)) return null;
    if (this.behind && !['lead','pitch','pause','play'].includes(action)) return null;
    if (action === 'remove' && extra.remove_id && extra.remove_id !== this.entry?.id) {
      if (this.isFinished(extra.remove_id) || !entries.some(e => e.id === extra.remove_id)) return null;
      this.pendingFinishes.push({action, entry_id:extra.remove_id, playback_started_at:null});
      return true;
    }
    if (action !== 'ready' && action !== 'buffering') {
      const group = controlGroup(action);
      this.revisions = {...this.revisions, [group]:this.revisions[group]+1};
      if (group === 'transport') this.auditionPause = undefined;
    }
    if (['next','remove'].includes(action)) {
      if (this.entry) {
        if (action === 'next' && (extra.waiting || this.entry.status !== 'completed')) this.skipped.add(this.entry.id);
        else if (!entries.some(e => e.id === this.entry.id)) {
          if (this.playedAt !== null) this.finish('record_played', clockOffset);
        }
        else this.finish(action === 'remove' ? 'remove' : 'finish', clockOffset);
      }
      const target = entries.find(entry => entry.id !== this.entry?.id && !this.skipped.has(entry.id) && !this.isFinished(entry.id));
      this.select(target || null, state.playing);
    } else if (action === 'lead' || action === 'pitch') {
      setControl(state, action, extra);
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
        state.position = action === 'restart' ? 0 : playablePosition(extra.position, this.entry.duration || 0);
        state.started_at = null;
      } else if (action === 'ready' && state.playing && state.started_at === null && this.entry.status === 'completed') {
        this.positioned = true;
        const delay = state.position === 0 ? Math.max(0, -(this.entry.opening_countdown?.start || 0)) : 0;
        this.livePosition = state.position;
        state.started_at = Date.now()/1000 + delay;
      } else if (action === 'buffering' && state.playing && state.started_at !== null && extra.playback_started_at === state.started_at) {
        Object.assign(state, {position:playablePosition(extra.position, this.entry.duration), started_at:null});
      }
    }
    return true;
  }

  save() {
    const {started_at, ...state} = this.state; // A new owner must establish its own output clock.
    return {...state, entry:this.entry, selection:this.selection, revisions:this.revisions, audition_pause:this.auditionPause,
      room_id:this.roomId,
      room_revision:this.cursor.revision, room_stream:this.cursor.stream, room_sequence:this.cursor.sequence,
      position:this.position(), positioned:this.positioned,
      played_at:this.playedAt, pending_finishes:this.pendingFinishes, other_finishes:this.otherFinishes, skipped_ids:[...this.skipped]};
  }
}
