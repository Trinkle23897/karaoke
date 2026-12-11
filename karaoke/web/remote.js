// A display owns its playback and opts in. A remote only asks; it never plays,
// and a command that is late, repeated or meant for another song does nothing.
const NEEDS_SOUND = new Set(['play','restart','next','seek','skip_intro']);
// Registrations that succeed while the stream still asks for one mean the
// browser keeps no cookie: wait longer each time, then stop and say so.
const REGISTRATIONS = 4;
const COOKIE_HINT = '浏览器没有保存本站 Cookie，允许后关掉再打开遥控';
// The server refused the registration itself; asking again cannot help.
const refused = error => error?.status >= 400 && error.status < 500 && ![408, 429].includes(error.status);

// The same entry can be selected again before a delayed command arrives.
const sameSelection = (a, b) => a.selection === b.selection && (a.entry_id ?? null) === (b.entry_id ?? null);

const group = action => action === 'lead' || action === 'pitch' ? action : 'transport';

export class RemoteDisplay {
  constructor(key, send, host, clockOffset = () => 0) {
    Object.assign(this, {key, send, host, clockOffset, seq:0, unconfirmed:0, generation:0,
      revisions:{transport:0, lead:0, pitch:0}});
  }
  local(action) { this.revisions[group(action)]++; }
  start(tab, instance) {
    if (tab === this.tab && instance === this.instance) return;
    this.tab = tab;
    this.instance = instance;
    this.stuck = false;
    this.unconfirmed = 0;
    this.renew();
  }
  renew() {
    this.cancelClaims();
    this.accepting = false;
    this.retrying(0);
    clearTimeout(this.registerTimer);
    this.registering = this.connected = this.sending = this.confirmed = false;
    this.last = null;
    this.results = new Set();
    this.done = new Map();
    this.handled = 0;
    if (this.tab) {
      this.generation = this.host.nextGeneration();
      if (!this.generation) return this.stop();
    }
    this.session = this.tab ? `${this.tab}:${this.generation}` : null;
    this.host.changed?.();
  }
  stop() {
    const {session} = this;
    if (session) this.send('/v1/remote/display/leave', {session}).catch(() => {});
    this.start(null);
  }
  get delayed() { return this.failures >= 2; }
  role() { return this.session && !this.delayed && !this.stuck ? {display_session:this.session} : {}; }

  // The service fences registrations by generation. A slow old register or
  // leave cannot replace a new session or hold up its first report.
  register() {
    if (!this.session || this.registering || this.stuck) return;
    if (this.unconfirmed >= REGISTRATIONS) return this.giveUp(COOKIE_HINT);
    if (this.connected || this.unconfirmed) this.renew();
    if (!this.session) return;
    const {session, generation, instance, key} = this;
    this.registering = true;
    let retried = false;
    const attempt = async () => {
      if (session !== this.session || !this.host.owns()) return;
      try {
        await this.send('/v1/remote/display/register', {key, session, generation, instance, name:this.host.name()});
        if (session !== this.session || !this.registering) return;
        this.registering = false;
        this.unconfirmed++;
        this.host.reconnect();
      } catch (error) {
        if (session !== this.session || !this.registering) return;
        // The first reply may have been lost and its grace period expired.
        if (retried && error?.status === 409) {
          this.renew();
          this.host.reconnect();
          return;
        }
        if (refused(error)) return this.giveUp(error.message);
        retried = true;
        this.registerTimer = setTimeout(attempt, 2000);
      }
    };
    if (this.unconfirmed) this.registerTimer = setTimeout(attempt, 1000 * 2 ** this.unconfirmed);
    else Promise.resolve().then(attempt);
  }
  giveUp(reason) {
    this.connected = this.confirmed = false;
    this.stuck = reason;
    this.cancelClaims();
    this.host.stuck?.(reason);
    this.host.reconnect?.();
  }
  resync({id} = {}) {
    clearTimeout(this.registerTimer);
    this.registering = false;
    this.id = id;
    this.connected = true;
    this.last = null;
    this.report();
  }
  retrying(failures) {
    clearTimeout(this.timer);
    this.failures = failures;
    this.timer = failures ? setTimeout(() => { this.timer = null; this.report(); }, Math.min(30000, 500 * 2 ** failures)) : null;
  }
  async report() {
    if (!this.session || !this.connected || this.sending || this.timer || this.accepting) return;
    // Refining the server offset isn't a playback change.
    const state = {...this.host.state(), revisions:{...this.revisions}}, signature = JSON.stringify(state);
    if (signature === this.last && !this.results.size) return;
    if (!this.host.owns()) return;
    const {session} = this, results = [...this.results];
    this.last = signature;
    if (state.started_at != null) state.started_at += this.clockOffset();
    this.sending = true;
    try {
      await this.send('/v1/remote/display/state', {...state, session, seq:this.seq++, results});
      if (this.session !== session) return;
      for (const result of results) this.results.delete(result);
      const recovering = this.delayed;
      this.failures = this.unconfirmed = 0;
      if (this.stuck) { this.stuck = false; this.host.stuck?.(null); }
      if (!this.confirmed || recovering) { this.confirmed = true; this.host.changed?.(); }
      if (recovering) this.host.reconnect?.();
    } catch (error) {
      if (this.session !== session) return;
      this.last = null;
      if (error?.status === 404) { this.register(); this.connected = false; return; }
      if (refused(error)) return this.giveUp(error.message);
      this.retrying(this.failures + 1);
      if (this.failures === 2) {
        // Keep the room stream and backoff, but let the server expire this
        // display so phones stop extrapolating a clock we can't update.
        this.cancelClaims();
        this.host.changed?.();
        this.host.reconnect?.();
      }
    } finally {
      if (this.session === session) {
        this.sending = false;
        if (!this.stuck) this.report();
      }
    }
  }
  cancelClaims() {
    this.claiming?.abort();
    this.claiming = null;
    clearTimeout(this.claimRetry);
  }
  async receive({session, through}, retries = 2) {
    if (!this.session || this.delayed || this.stuck || session !== this.session || !this.host.owns()) return;
    this.through = through;
    if (this.claiming && !this.claiming.signal.aborted) return;
    clearTimeout(this.claimRetry);
    const batch = this.claiming = new AbortController();
    const wall = Date.now(), start = performance.now();
    try {
      const items = await this.send('/v1/remote/display/claim', {session}, 2000, batch);
      if (this.claiming !== batch || !this.host.owns()) return;
      this.accepting = true;
      for (const item of items) {
        if (this.claiming !== batch || !this.host.owns()) return;
        if (item.session !== session) continue;
        const {order, command_id} = item;
        let result = this.done.get(order);
        if (!result) {
          // Charge the entire round trip. A delayed SSE room timestamp, clock
          // skew or a sleeping device must never extend a command's deadline.
          const elapsed = performance.now() - start, real = Date.now() - wall;
          const fresh = real >= 0 && Math.abs(real - elapsed) < 1000 && item.remaining_ms > Math.max(real, elapsed);
          const status = order <= this.handled ? 'timeout' : fresh ? this.execute(item) : 'expired';
          result = {command_id, status};
          this.handled = Math.max(this.handled, order);
          this.done.set(order, result);
          if (this.done.size > 32) {
            const oldest = this.done.keys().next().value;
            this.results.delete(this.done.get(oldest));
            this.done.delete(oldest);
          }
        }
        this.results.add(result);
      }
    } catch (error) {
      if (this.claiming !== batch || refused(error) || !retries) return;
      this.claimRetry = setTimeout(() => this.receive({session, through}, retries - 1), 300);
    } finally {
      if (this.claiming === batch) {
        this.claiming = null;
        this.accepting = false;
        this.report();
        if (this.through > Math.max(through, this.handled)) this.receive({session, through:this.through});
      }
    }
  }
  execute(command) {
    const {action, entry_id = null, remove_id, position, level, pitch_semitones, waiting} = command;
    if (!sameSelection(command, this.host.state()) || command.revision !== this.revisions[group(action)]) return 'stale';
    if (NEEDS_SOUND.has(action) && this.host.locked()) return 'locked';
    if (action === 'pitch' && pitch_semitones !== 0 && this.host.pitchUnavailable()) return 'unavailable';
    try {
      // Apply intent synchronously. Preparing media never blocks a newer pause.
      const result = this.host.run(action, {entry_id, remove_id, position, level, pitch_semitones, waiting});
      return typeof result === 'string' ? result : result ? 'applied' : 'failed';
    } catch { return 'failed'; }
  }
}

export const REMOTE_ERRORS = {offline:'没有连上播放屏', locked:'请先在播放屏上点一次播放', stale:'播放屏状态已变化，请重新操作', expired:'操作太迟了，请再试一次',
  unavailable:'播放屏暂时不能升降调', passed:'已经过了前奏', failed:'播放屏没能完成操作', timeout:'播放屏尚未确认这次操作'};

function positionAt({position, started_at}, now) {
  return started_at === null ? position : position + Math.max(0, now - started_at);
}

// Replay the absolute commands on a fresh copy of the reported controls.
// Only a display report can select an entry or start a clock.
function preview(view, {body, at}, intro) {
  switch (body.action) {
    case 'lead':
      view.levels.lead_vocals = body.level;
      if (body.level > 0) view.lead_restore = body.level;
      return;
    case 'pitch': view.pitch_semitones = body.pitch_semitones; return;
    case 'next': case 'remove': view.phase = 'pending'; return;
    case 'play': case 'pause':
      view.position = positionAt(view, at);
      view.playing = body.action === 'play';
      break;
    case 'seek': view.position = body.position; break;
    case 'restart': view.position = 0; break;
    case 'skip_intro': view.position = Math.max(positionAt(view, at), intro ?? 0); break;
  }
  view.started_at = null;
  view.phase = 'pending';
}

// Only the view and the controls are shared with the local player.
export class RemoteControl {
  constructor({send, changed, chosen = null, choose = () => {}, clockOffset = () => 0, newId, wait = 3000}) {
    const sender = `${Date.now()}-${Math.random()}`;
    this.newId = newId || (sequence => `${sender}:${sequence}`);
    Object.assign(this, {send, changed, chosen, choose, clockOffset, wait, snapshot:null, pending:new Map(),
      posting:Promise.resolve(), targets:{}, sequence:0, acknowledged:0});
    this.entry = null; this.state = this.view(null);
  }
  get displays() { return this.snapshot?.displays || []; }
  get display() { return this.managing ? null : this.displays.find(display => display.id === this.chosen) || null; }
  get phase() { return this.state.phase; }
  get allSkipped() { return Boolean(this.display?.state.all_skipped); }
  target(action) { return this.targets[group(action)] || null; }
  manage() {
    this.managing = this.managing ? null : {};
    this.select(this.chosen);
  }
  receive(snapshot, reset = false) {
    const previous = this.display;
    this.snapshot = snapshot && {displays:snapshot.displays.filter(d => d.state.revisions)};
    if (reset || (previous && !this.display)) {
      // Freeze the last report across a disconnect, never across databases.
      this.targets = {};
      if (reset) this.entry = null;
      this.state = this.view(reset ? null : previous.state);
      this.state.position = this.position();
      this.state.started_at = null;
    }
    if (!snapshot && this.managing) this.managing = {}; // Cancel held removals.
    this.select(!this.chosen && this.displays.length === 1 ? this.displays[0].id : this.chosen);
  }
  select(id) {
    if (id !== this.chosen) { this.chosen = id; this.choose(id); }
    const display = this.display, prior = this.target();
    const sameSession = display && prior?.id === id && prior.session === display.session;
    if (!sameSession) {
      this.admitting = null;
      this.posting = Promise.resolve();
    }
    if (!sameSession || !sameSelection(prior, display.state)) this.targets = {};
    if (display) {
      this.name = display.name;
      const {selection, entry_id, revisions} = display.state;
      for (const [key, revision] of Object.entries(revisions)) {
        if (this.targets[key]?.revision !== revision)
          this.targets[key] = {id, session:display.session, selection, entry_id:entry_id ?? null, revision};
      }
    }
    // A sent next can be acknowledged after the selection changes. Never
    // send or preview a command against an obsolete selection or revision.
    for (const [key, command] of this.pending) {
      if (!sameSession || (!command.sent && command.target !== this.target(command.body.action)))
        this.settle(key, display ? 'stale' : 'offline');
    }
    for (const {command_id, status} of display?.results || []) {
      if (this.admitting?.id === command_id) this.admitting.resolve();
      const command = this.pending.get(command_id);
      if (!command?.sent) continue;
      this.acknowledged = Math.max(this.acknowledged, command.sequence);
      this.settle(command_id, status);
    }
    this.changed();
  }
  settle(id, status) {
    const command = this.pending.get(id);
    if (!command) return false;
    clearTimeout(command.timer);
    this.pending.delete(id);
    command.resolve(status);
    return true;
  }
  view(state) {
    const phase = state?.phase || (this.chosen || this.displays.length < 2 ? 'offline' : 'choose');
    // A silent display may still intend to play. A failed load needs a retry.
    const playing = Boolean(state?.playing) && phase !== 'error';
    const running = playing && phase === 'playing' && state.started_at != null;
    const view = {phase, playing, position:state?.position || 0,
      started_at:running ? state.started_at - this.clockOffset() : null,
      levels:{instrumental:1, backing_vocals:1, lead_vocals:state?.lead || 0},
      lead_restore:state?.lead_restore || 1, pitch_semitones:state?.pitch || 0};
    for (const command of this.pending.values())
      if (command.target === this.target(command.body.action) && command.sequence > this.acknowledged) preview(view, command, state.intro_start);
    return view;
  }
  reconcile(room) {
    if (this.managing) {
      this.state = {...this.view(null), phase:'manage'};
      this.entry = null;
    } else if (!this.snapshot || (this.chosen && !this.display)) {
      this.state = {...this.state, phase:this.snapshot ? 'offline' : 'reconnecting', playing:false, started_at:null};
    } else {
      const state = this.display?.state;
      this.state = this.view(state);
      const queued = state?.entry_id && room.entries.find(entry => entry.id === state.entry_id);
      const known = queued || (state?.job_id && room.library?.find(song => song.job_id === state.job_id));
      // A room update and a screen report can arrive in either order.
      // The screen decides whether "next" skips or finishes its selection.
      const song = known || (this.entry?.id === state?.entry_id && this.entry) ||
        {job_id:state?.job_id, title:'正在播放的歌', artist:'', status:'completed', duration:0};
      this.entry = state?.entry_id ? {...song, id:state.entry_id, status:state.entry_status ?? song.status} : null;
    }
    return {...room, ...this.state, current_id:this.entry?.id || null};
  }
  position() { return positionAt(this.state, Date.now()/1000); }
  introSkipTarget() {
    const intro = this.display?.state.intro_start;
    return this.phase === 'playing' && intro != null && this.position() < intro ? intro : null;
  }
  // What the play button asks for, matching the icon it shows.
  toggleAction() { return this.state.playing ? 'pause' : 'play'; }
  // Resolves with the display's own answer. Until then the control shows the
  // requested value, and a missing answer puts the real one back.
  async command(action, extra = {}) {
    const current = this.target(action), {target = current} = extra;
    if (!current) return 'offline';
    if (target !== current || (extra.entry_id !== undefined && extra.entry_id !== target.entry_id)) return 'stale';
    const sequence = ++this.sequence, id = this.newId(sequence);
    const body = {command_id:id, session:target.session, selection:target.selection, revision:target.revision, action};
    if (target.entry_id) body.entry_id = target.entry_id;
    if (action === 'remove') body.remove_id = extra.remove_id || target.entry_id;
    if (action === 'lead') body.level = Math.max(0, Math.min(1, extra.level));
    if (action === 'pitch') body.pitch_semitones = extra.pitch_semitones;
    if (action === 'seek') body.position = extra.position;
    if (action === 'next' && extra.waiting) body.waiting = true;
    const fail = status => { if (this.settle(id, status)) this.changed(); };
    const answer = new Promise(resolve => {
      this.pending.set(id, {body, target, sequence, at:Date.now()/1000, resolve,
        timer:setTimeout(() => fail('timeout'), this.wait)});
    });
    this.changed();
    // Either the POST or this command's receipt proves it reached the queue.
    // A UI timeout alone must never let a later tap overtake it.
    this.posting = this.posting.then(() => {
      const command = this.pending.get(id);
      if (!command || target !== this.target(action)) return;
      if (Date.now()/1000 >= command.at + this.wait/1000) return fail('timeout');
      command.sent = true;
      const admitted = new Promise(resolve => { this.admitting = {id, resolve}; });
      return Promise.race([admitted, this.send(`/v1/remote/displays/${encodeURIComponent(target.id)}/commands`, body)]);
    }).catch(error => fail(error.message)).finally(() => {
      if (this.admitting?.id === id) this.admitting = null;
    });
    return answer;
  }
}
