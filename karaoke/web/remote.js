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

export class RemoteDisplay {
  // key is this display's secret: the server derives the public ID from it.
  // It goes only into a registration body, which answers with a session cookie
  // for the event stream and reports, so no URL or access log holds the key.
  // send(path, body) posts; host exposes the live performance of this tab.
  constructor(key, send, host, clockOffset = () => 0, nonce = () => Math.random().toString(36).slice(2, 10)) {
    Object.assign(this, {key, send, host, clockOffset, nonce, seq:0, failures:0, results:[], done:new Map(), queue:Promise.resolve(),
      posting:Promise.resolve()});
  }
  // tab is the playback session. Each opt-in gets a session of its own, so a
  // command sent while remote control was off can never run after it is on.
  start(tab) {
    if (this.tab === tab) return;
    this.tab = tab;
    // seq keeps rising: the server may still hold this session's last report.
    this.session = tab ? `${tab}:${this.nonce()}` : null; this.results = []; this.done.clear();
    // Report once the server confirms this session's stream, not before.
    this.connected = false; this.last = null; this.retrying(0); this.unconfirmed = 0; this.stuck = false;
  }
  stop() {
    // Withdraw at once rather than waiting out the reconnection grace.
    const {session} = this;
    if (session) this.post(() => this.send('/v1/remote/display/leave', {session})).catch(() => {});
    this.start(null);
  }
  // Registering and leaving go one at a time: a late answer for an older
  // session must never replace a newer one on the server.
  post(request) {
    const sent = this.posting.then(request);
    this.posting = sent.catch(() => {});
    return sent;
  }
  // The event stream's query: the session only, never the key.
  role() { return this.session ? {display_session:this.session} : {}; }
  // The server has no registration for this session (first opt-in, a restart
  // or a long disconnection): prove the key, then reopen the stream.
  register() {
    const {session} = this;
    if (!session || this.registering === session || this.stuck) return;
    if (this.unconfirmed >= REGISTRATIONS) { this.giveUp(COOKIE_HINT); return; }
    // Only one request at a time; the server may forget it again later.
    this.registering = session;
    const done = () => { if (this.registering === session) this.registering = null; };
    const attempt = () => this.post(async () => {
      if (this.session !== session) return false;
      await this.send('/v1/remote/display/register', {key:this.key, session, name:this.host.name()});
      return true;
    }).then(
      sent => {
        done();
        if (!sent || this.session !== session) return;
        this.unconfirmed++; this.host.reconnect();
      },
      error => {
        if (refused(error) && this.session === session) { done(); this.giveUp(error.message); return; }
        setTimeout(() => { if (this.registering === session) { done(); this.register(); } }, 2000);
      });
    if (this.unconfirmed) setTimeout(attempt, 1000 * 2 ** this.unconfirmed);
    else attempt();
  }
  // Stop registering until remote control is turned off and on again.
  giveUp(reason) { this.stuck = reason; this.host.stuck?.(reason); }
  // The server forgot or never had this state: a new connection starts over.
  // A stream that knows the session proves nothing about the reports, so only
  // a report that gets through confirms the registration.
  resync() {
    this.connected = true; this.last = null; this.retrying(0);
    this.report();
  }
  confirmed() {
    this.unconfirmed = 0;
    if (this.stuck) { this.stuck = false; this.host.stuck?.(null); } // Connected after all.
  }
  retrying(failures) {
    clearTimeout(this.timer);
    this.failures = failures;
    this.timer = failures ? setTimeout(() => { this.timer = null; this.report(); }, Math.min(30000, 500 * 2 ** failures)) : null;
  }
  report() {
    if (!this.session || !this.connected || this.sending || this.timer) return;
    // Compare on this device's clock: every room update refines the offset by
    // a few milliseconds, which is not a change in playback.
    const state = this.host.state(), signature = JSON.stringify(state);
    if (signature === this.last && !this.results.length) return;
    const {session} = this, results = this.results.splice(0, 32);
    this.last = signature;
    if (state.started_at != null) state.started_at += this.clockOffset();
    this.sending = true;
    this.send('/v1/remote/display/state', {...state, session, seq:this.seq++, results})
      .then(() => { this.failures = 0; if (this.session === session) this.confirmed(); }, error => {
        if (this.session !== session) return;
        this.results.unshift(...results); this.last = null;
        // The server forgot this display while its stream stayed open, e.g.
        // another tab took the key over: prove it again, with the same
        // growing waits as a missing cookie, since this may be one too.
        if (error?.status === 404) { this.connected = false; this.register(); return; }
        // Playback calls report() on every tick, so a failure must hold them
        // off. Reopening the event stream resyncs without waiting.
        this.retrying(this.failures + 1);
      })
      .then(() => { this.sending = false; this.report(); });
  }
  receive(command) {
    const {session} = this;
    if (!session || command.session !== session) return this.queue;
    // Serialise: each command is judged against the song the previous one left.
    return this.queue = this.queue.then(async () => {
      if (this.session !== session) return;
      const status = this.done.get(command.command_id) || await this.execute(command, session);
      if (this.session !== session) return;
      this.done.set(command.command_id, status);
      if (this.done.size > 64) this.done.delete(this.done.keys().next().value);
      this.results.push({command_id:command.command_id, status});
      this.report();
    });
  }
  // Why this command must not run now, or nothing if it still may.
  refuse(command, session) {
    const {action, expires_at} = command;
    if (this.session !== session) return 'stale';
    if (Date.now()/1000 + this.clockOffset() > expires_at) return 'expired';
    // Every command names the song it was meant for, the lead level included:
    // a late one must not change the next song. Both empty is waiting to sing.
    if (!sameSelection(command, this.host.state())) return 'stale';
    if (NEEDS_SOUND.has(action) && this.host.locked()) return 'locked';
    if (action === 'pitch' && command.pitch_semitones !== 0 && this.host.pitchUnavailable()) return 'unavailable';
    return null;
  }
  async execute(command, session) {
    const {action, entry_id = null, position, level, pitch_semitones, waiting} = command;
    try {
      // Preparing sound takes time, during which the song, the session or
      // the deadline may pass: judge again right before acting.
      const early = this.refuse(command, session);
      if (early) return early;
      if (NEEDS_SOUND.has(action)) {
        await this.host.prepare?.();
        const late = this.refuse(command, session);
        if (late) return late;
      }
      const result = await this.host.run(action, {entry_id, position, level, pitch_semitones, waiting});
      return typeof result === 'string' ? result : result ? 'applied' : 'failed';
    } catch { return 'failed'; }
  }
}

export const REMOTE_ERRORS = {offline:'没有连上播放屏', locked:'请先在播放屏上点一次播放', stale:'播放屏或歌曲已切换', expired:'操作太迟了，请再试一次',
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
  constructor({send, changed, chosen = null, choose = () => {}, clockOffset = () => 0, newId = () => `${Date.now()}-${Math.random()}`, wait = 3000}) {
    Object.assign(this, {send, changed, chosen, choose, clockOffset, newId, wait, snapshot:null, pending:new Map(),
      posting:Promise.resolve(), aim:null, sequence:0, acknowledged:0});
    this.entry = null; this.state = this.view(null);
  }
  get displays() { return this.snapshot?.displays || []; }
  get display() { return this.displays.find(display => display.id === this.chosen) || null; }
  get phase() { return this.state.phase; }
  get allSkipped() { return Boolean(this.display?.state.all_skipped); }
  target() { return this.aim; }
  receive(snapshot) {
    if (!snapshot && this.display) {
      // Discard speculative values before freezing the last reported position.
      this.aim = null;
      this.state = this.view(this.display.state);
    }
    this.snapshot = snapshot;
    const displays = this.displays;
    this.select(!this.chosen && displays.length === 1 ? displays[0].id : this.chosen);
  }
  select(id) {
    if (id !== this.chosen) { this.chosen = id; this.choose(id); }
    const display = this.display, entry_id = display?.state.entry_id ?? null;
    const sameSession = display && this.aim?.id === id && this.aim.session === display.session;
    if (!sameSession || !sameSelection(this.aim, display.state)) {
      // Reuse the target only while it stays selected. Coming back to the
      // very same song must not revive a held button or an unsent command.
      this.aim = display && {id, session:display.session, entry_id, selection:display.state.selection};
      for (const [key, command] of this.pending)
        if (!sameSession || !command.sent) this.settle(key, display ? 'stale' : 'offline');
    }
    // Results can follow a song change. The display processes requests in order
    // but only the latest results are retained. Don't replay a missing earlier
    // command over a later confirmed state, or claim that it succeeded.
    for (const {command_id, status} of display?.results || []) {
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
      if (command.target === this.aim && command.sequence > this.acknowledged) preview(view, command, state.intro_start);
    return view;
  }
  reconcile(room) {
    if (!this.snapshot) {
      // Keep the title and freeze the readout. Removing this song must
      // still go through the chosen screen, even with no current target.
      this.state = {...this.state, phase:'reconnecting', playing:false, position:this.position(), started_at:null};
    } else {
      const state = this.display?.state;
      this.state = this.view(state);
      const queued = state?.entry_id && room.entries.find(entry => entry.id === state.entry_id);
      const known = queued || (state?.job_id && room.library?.find(song => song.job_id === state.job_id));
      this.entry = !state?.entry_id ? null : known ? {...known, id:state.entry_id} :
        {id:state.entry_id, job_id:state.job_id, title:'正在播放的歌', artist:'', status:'completed', duration:0};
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
    const {target = this.aim} = extra;
    if (!this.aim) return 'offline';
    if (target !== this.aim || (extra.entry_id !== undefined && extra.entry_id !== target.entry_id)) return 'stale';
    if (action === 'toggle_lead') {
      action = 'lead';
      extra = {level:this.state.levels.lead_vocals > 0 ? 0 : this.state.lead_restore};
    }
    const id = this.newId(), body = {command_id:id, session:target.session, selection:target.selection, action};
    if (target.entry_id) body.entry_id = target.entry_id;
    if (action === 'lead') body.level = Math.max(0, Math.min(1, extra.level));
    if (action === 'pitch') body.pitch_semitones = extra.pitch_semitones;
    if (action === 'seek') body.position = extra.position;
    if (action === 'next' && extra.waiting) body.waiting = true;
    const fail = status => { if (this.settle(id, status)) this.changed(); };
    const answer = new Promise(resolve => {
      this.pending.set(id, {body, target, sequence:++this.sequence, at:Date.now()/1000, resolve,
        timer:setTimeout(() => fail('timeout'), this.wait)});
    });
    this.changed();
    // Serialise HTTP requests, not taps. Acceptance is not a display result.
    this.posting = this.posting.then(() => {
      const command = this.pending.get(id);
      if (!command || target !== this.aim) return;
      if (Date.now()/1000 >= command.at + this.wait/1000) return fail('timeout');
      command.sent = true;
      return this.send(`/v1/remote/displays/${encodeURIComponent(target.id)}/commands`, body);
    }).catch(error => fail(error.message));
    return answer;
  }
}
