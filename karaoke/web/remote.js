// A display owns its playback and opts in. A remote only asks; it never plays,
// and a command that is late, repeated or meant for another song does nothing.
const NEEDS_SOUND = new Set(['play','restart','next','seek','skip_intro']);
// Registrations that succeed while the stream still asks for one mean the
// browser keeps no cookie: wait longer each time, then stop and say so.
const REGISTRATIONS = 4;
const COOKIE_HINT = '浏览器没有保存本站 Cookie，允许后关掉再打开遥控';
// The server refused the registration itself; asking again cannot help.
const refused = error => error?.status >= 400 && error.status < 500 && ![408, 429].includes(error.status);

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
  refuse({action, entry_id = null, expires_at}, session) {
    if (this.session !== session) return 'stale';
    if (Date.now()/1000 + this.clockOffset() > expires_at) return 'expired';
    // Every command names the song it was meant for, the lead level included:
    // a late one must not change the next song. Both empty is waiting to sing.
    if (entry_id !== this.host.entry()) return 'stale';
    if (NEEDS_SOUND.has(action) && this.host.locked()) return 'locked';
    if (action === 'pitch' && this.host.pitchUnavailable()) return 'unavailable';
    return null;
  }
  async execute(command, session) {
    const {action, entry_id = null, position, level, pitch_semitones, waiting} = command;
    try {
      // Preparing sound takes time, during which the song, the session or
      // the deadline may pass: judge again right before acting.
      const early = this.refuse(command, session);
      if (early) return early;
      await this.host.prepare?.(action);
      const late = this.refuse(command, session);
      if (late) return late;
      const result = await this.host.run(action, {entry_id, position, level, pitch_semitones, waiting});
      return typeof result === 'string' ? result : result ? 'applied' : 'failed';
    } catch { return 'failed'; }
  }
}

export const REMOTE_ERRORS = {offline:'没有连上播放屏', locked:'请先在播放屏上点一次播放', stale:'播放屏已经换到另一首歌', expired:'操作太迟了，请再试一次',
  unavailable:'播放屏暂时不能升降调', passed:'已经过了前奏', failed:'播放屏没能完成操作', timeout:'播放屏尚未确认，已显示它的实际状态'};

// Presents the chosen display with LocalPlayback's shape, so the existing
// controls render it. It has no saved state and nothing to finish.
export class RemoteControl {
  constructor({send, changed, chosen = null, choose = () => {}, clockOffset = () => 0, newId = () => `${Date.now()}-${Math.random()}`, wait = 3000}) {
    Object.assign(this, {send, changed, chosen, choose, clockOffset, newId, wait, displays:[], pending:new Map(), pendingFinishes:[],
      posting:Promise.resolve(), leadRestore:1});
    this.entry = null; this.state = this.view(null);
  }
  get display() { return this.displays.find(display => display.id === this.chosen) || null; }
  get phase() { return this.display?.state.phase || (this.chosen || this.displays.length < 2 ? 'offline' : 'choose'); }
  get allSkipped() { return Boolean(this.display?.state.all_skipped); }
  // What a control aims at when pressed. A command that waits its turn must
  // still find the same display, tab and song, or it goes nowhere.
  target() {
    const display = this.display;
    return display ? {id:display.id, session:display.session, entry_id:this.entry?.id || null} : null;
  }
  reaches(target) {
    const now = this.target();
    return Boolean(target && now) && ['id', 'session', 'entry_id'].every(key => target[key] === now[key]);
  }
  receive({displays}) {
    this.displays = displays;
    // Only the first display is picked automatically. Once chosen, a missing
    // display stays missing rather than quietly controlling another room.
    if (!this.chosen && displays.length === 1) this.select(displays[0].id);
    for (const {results} of displays) for (const {command_id, status} of results)
      this.settle(command_id, status);
    this.changed();
  }
  select(id) {
    if (id === this.chosen) return;
    this.chosen = id; this.choose(id);
    for (const command of [...this.pending.keys()]) this.settle(command, 'stale');
  }
  settle(id, status) {
    const command = this.pending.get(id);
    if (!command) return;
    clearTimeout(command.timer);
    this.pending.delete(id);
    command.resolve(status);
  }
  view(state) {
    // Intent, not sound: a display without sound can still be asked to pause.
    // A failed load is not playing, though: its play button retries.
    return {playing:Boolean(state?.playing) && state.phase !== 'error', position:state?.position || 0,
      started_at:state?.started_at == null ? null : state.started_at - this.clockOffset(),
      levels:{instrumental:1, backing_vocals:1, lead_vocals:state?.lead || 0}, pitch_semitones:state?.pitch || 0};
  }
  reconcile(room) {
    const state = this.display?.state, aim = this.target();
    this.state = this.view(state); this.leadRestore = state?.lead_restore || 1;
    // Show a requested value only while it still applies to the same target.
    // The lead switch remembers a level the same way, so it reads one state.
    for (const {patch, target} of this.pending.values())
      if (target.id === aim?.id && target.session === aim.session && target.entry_id === (state?.entry_id ?? null)) {
        Object.assign(this.state, patch);
        if (patch.levels?.lead_vocals > 0) this.leadRestore = patch.levels.lead_vocals;
      }
    const queued = state?.entry_id && room.entries.find(entry => entry.id === state.entry_id);
    const known = queued || (state?.job_id && room.library?.find(song => song.job_id === state.job_id));
    this.entry = !state?.entry_id ? null : known ? {...known, id:state.entry_id} :
      {id:state.entry_id, job_id:state.job_id, title:'正在播放的歌', artist:'', status:'completed', duration:0};
    return {...room, ...this.state, current_id:this.entry?.id || null};
  }
  position() {
    const {position, playing, started_at} = this.state;
    return position + (playing && started_at !== null ? Math.max(0, Date.now()/1000 - started_at) : 0);
  }
  introSkipTarget() {
    const state = this.display?.state, position = this.position();
    return state?.phase === 'playing' && state.intro_start != null && position < state.intro_start ? state.intro_start : null;
  }
  // What the play button asks for, matching the icon it shows.
  toggleAction() { return this.state.playing ? 'pause' : 'play'; }
  isFinished() { return false; }
  observe() {}
  save() { return {}; }
  // Resolves with the display's own answer. Until then the control shows the
  // requested value, and a missing answer puts the real one back.
  async command(action, extra = {}) {
    const display = this.display, aim = this.target();
    if (!display) return 'offline';
    const {target = {...aim, entry_id:extra.entry_id || aim.entry_id}} = extra;
    if (!this.reaches(target)) return 'stale';
    if (action === 'toggle_lead') {
      action = 'lead';
      extra = {level:this.state.levels.lead_vocals > 0 ? 0 : this.leadRestore};
    }
    const id = this.newId(), started = this.state.started_at === null ? null : Date.now()/1000;
    const patch = {lead:{levels:{...this.state.levels, lead_vocals:Math.max(0, Math.min(1, extra.level))}},
      pitch:{pitch_semitones:extra.pitch_semitones}, seek:{position:extra.position, started_at:started},
      skip_intro:{position:display.state.intro_start ?? this.position(), started_at:started},
      pause:{position:this.position(), playing:false, started_at:null}}[action] || {};
    const body = {command_id:id, session:display.session, action};
    if (target.entry_id) body.entry_id = target.entry_id;
    if (action === 'lead') body.level = patch.levels.lead_vocals;
    if (action === 'pitch') body.pitch_semitones = extra.pitch_semitones;
    if (action === 'seek') body.position = extra.position;
    if (action === 'next' && extra.waiting) body.waiting = true;
    const answer = new Promise(resolve => {
      this.pending.set(id, {patch, target, resolve, timer:setTimeout(() => this.settle(id, 'timeout'), this.wait)});
    });
    this.changed();
    // The display runs commands in the order the server receives them, so
    // they leave one at a time, in the order pressed: a slow first request
    // must not land after a second one. A command already answered by its
    // turn (its wait ran out, or another display was chosen meanwhile, even
    // if chosen back) stays home, and so does one whose tab or song is gone.
    // The wait ends on time even if a request is slow; the display's own
    // state still arrives later and is shown.
    const sent = this.posting.then(() => {
      if (!this.pending.has(id)) return;
      if (!this.reaches(target)) { this.settle(id, this.display ? 'stale' : 'offline'); return; }
      return this.send(`/v1/remote/displays/${encodeURIComponent(display.id)}/commands`, body);
    });
    this.posting = sent.catch(() => {});
    sent.catch(error => this.settle(id, error.message));
    const status = await answer;
    this.changed();
    return status;
  }
}
