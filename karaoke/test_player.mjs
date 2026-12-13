import test, {beforeEach} from 'node:test';
import assert from 'node:assert/strict';
import {Player, bindAimedButton, bindSeek, bindSongButton, stepPitch, leadLevel} from './web/player.js';
import {bindPreviewButton} from './web/preview.js';
import {RemoteControl, RemoteDisplay} from './web/remote.js';
import {isStaleRoomSnapshot, applyRoomPatch, LocalPlayback, PlaybackTabs, playbackTarget, RoomEvents, queueToTop, queueTopCandidates, preparationRetry, request} from './web/room-state.js';

test('room subscriptions recover closed and silent connections without polling or accepting old events', t => {
  t.mock.timers.enable({apis:['setTimeout']});
  const streams=[], received=[], connected=[];
  class Stream extends EventTarget {
    readyState=0;
    close() { this.readyState=2; }
    room(value) { this.dispatchEvent(new MessageEvent('room', {data:JSON.stringify(value)})); }
  }
  const events=new RoomEvents(value=>received.push(value), value=>connected.push(value), url=>{
    const stream=new Stream(); stream.url=url; streams.push(stream); return stream;
  }, () => 1);
  try {
    events.connect();
    const first=streams[0]; first.readyState=1; first.onopen(); first.room({entries:[]});
    for (let i=0;i<5;i++) {t.mock.timers.tick(15000); first.dispatchEvent(new Event('ping'));}
    events.connect(); assert.equal(streams.length,1);
    first.close(); first.onerror();
    t.mock.timers.tick(1000);
    assert.equal(streams.length,2);
    first.room({entries:['stale']});
    streams[1].room({entries:['new song']});
    assert.deepEqual(received,[{entries:[]},{entries:['new song']}]);
    // A half-open connection can stop delivering data without firing onerror.
    t.mock.timers.tick(45000);
    t.mock.timers.tick(1000);
    assert.equal(streams.length,3); assert.equal(streams[1].readyState,2);
    events.connect('singing job');
    assert.equal(new URL(streams[3].url,'http://localhost').searchParams.get('job_id'),'singing job');
    streams[2].room({entries:['old subscription']});
    assert.equal(received.length,2);
    streams[3].readyState=0; streams[3].onerror();
    t.mock.timers.tick(1000); assert.equal(streams.length,5); // Close native retry and back off ourselves.
    events.connect('singing job','playing entry');
    const playingQuery = stream => new URL(stream.url,'http://localhost').searchParams.get('playing_entry_id');
    assert.equal(playingQuery(streams[5]),'playing entry');
    events.connect('singing job','playing entry');
    assert.equal(streams.length,6);
    t.mock.timers.tick(45000);
    t.mock.timers.tick(1000);
    assert.equal(playingQuery(streams[6]),'playing entry'); // Reconnect retains presence, not a play command.
    events.connect('singing job');
    assert.equal(playingQuery(streams[7]),null);
    events.close(); t.mock.timers.tick(60000);
    assert.equal(streams.length,8); assert.equal(connected.at(-1),false);
  } finally { events.close(); }
});

test('room patches retain unchanged collections and apply progress, removal and reordering', () => {
  const a={id:'a',status:'running'}, b={id:'b',status:'completed'};
  const initial={stream:'session',sequence:4,revision:2,entries:[a,b],library:[a,b],history:[]};
  const progress=applyRoomPatch(initial,{stream:'session',base:4,sequence:5,server_time:100,
    changes:{},collections:{entries:{upsert:[{...a,progress:50}],remove:[]}}});
  assert.equal(progress.library,initial.library);
  assert.equal(progress.history,initial.history);
  assert.equal(progress.entries[1],b);
  assert.equal(progress.entries[0].progress,50);
  assert.equal(initial.entries[0].progress,undefined);
  const removed=applyRoomPatch(progress,{stream:'session',base:5,sequence:9,server_time:101,
    changes:{revision:3},collections:{entries:{upsert:[{id:'c'}],remove:['a'],order:['c','b']}}});
  assert.deepEqual(removed.entries,[{id:'c'},b]);
  assert.equal(removed.revision,3);
  const history = [a], newRows = [{id:'c'}, b];
  const sung = applyRoomPatch({...removed,history},{stream:'session',base:9,sequence:10,changes:{},
    collections:{history:{upsert:newRows,remove:[],prepend:true}}});
  assert.deepEqual(sung.history,[...newRows,a]);
  assert.equal(sung.history[2],history[0]);
  assert.equal(applyRoomPatch(initial,{stream:'other',base:4}),null);
  assert.equal(applyRoomPatch(progress,{stream:'session',base:4}),null);
});

test('stream retry backs off with jitter and a missing patch base forces a full resubscription', t => {
  t.mock.timers.enable({apis:['setTimeout']});
  const streams=[], received=[];
  class Stream extends EventTarget { close() { this.closed=true; } }
  const events=new RoomEvents(value=>received.push(value),()=>{},()=>{
    const stream=new Stream(); streams.push(stream); return stream;
  },()=>0);
  try {
    events.connect();
    const fail=()=>streams.at(-1).onerror();
    fail(); assert.equal(streams[0].closed,true);
    t.mock.timers.tick(499); assert.equal(streams.length,1);
    t.mock.timers.tick(1); assert.equal(streams.length,2);
    fail(); t.mock.timers.tick(999); assert.equal(streams.length,2);
    t.mock.timers.tick(1); assert.equal(streams.length,3);
    streams.at(-1).dispatchEvent(new MessageEvent('room',{data:JSON.stringify({stream:'s',sequence:3,entries:[]})}));
    streams.at(-1).dispatchEvent(new MessageEvent('room_patch',{data:JSON.stringify({stream:'s',sequence:5,base:4})}));
    assert.equal(received.length,1);
    t.mock.timers.tick(500); assert.equal(streams.length,4); // Valid snapshot reset the backoff.
  } finally { events.close(); }
});

test('queue move availability preserves singing pins without constructing an order for every row', () => {
  const entries=['a','b','c','d'].map(id=>({id}));
  assert.deepEqual([...queueTopCandidates(entries)],['b','c','d']);
  assert.deepEqual([...queueTopCandidates(entries,['a','b'])],['d']);
  assert.deepEqual([...queueTopCandidates(entries,['b'])],['a','c','d']);
  assert.deepEqual([...queueTopCandidates(entries,['missing'])],['b','c','d']);
  assert.deepEqual([...queueTopCandidates([],['missing'])],[]);
});

const tabStorage = () => {
  const data = new Map();
  return {getItem:key=>data.get(key), setItem:(key, value)=>data.set(key, value), removeItem:key=>data.delete(key)};
};

function browserTabs() {
  const storage = tabStorage(), grants = new Map();
  const grant = (claim, key) => {
    const session = claim(grants.get(key));
    if (session != null) grants.set(key, session);
    return session != null;
  };
  return (id, tab, key) => new PlaybackTabs(storage,id,tab,{grant,key});
}

test('a restored page resumes its released session without undoing pause or taking audio from another tab', async () => {
  for (const playing of [true,false]) {
    const tab=browserTabs(), first=tab('first'), other=tab('other');
    const waiting={entry:null,playing,position:0};
    await first.acquire();
    assert.equal(first.suspend(waiting),true);
    assert.equal(first.owns(),false);
    assert.equal(await first.acquire({restore:true}),true);
    assert.equal(first.owns(),true);
    assert.equal(first.record.playback.playing,playing);
    assert.equal(await first.acquire({restore:true}),false);
    first.suspend(waiting);
    await other.acquire(); other.write({playing:true,position:5});
    assert.equal(await first.acquire({restore:true}),false);
    assert.equal(other.owns(),true);
    assert.equal(first.write(waiting),false);
  }
});

test('simultaneous handoff waits for the final position and gives only one tab the grant', async () => {
  const tab=browserTabs(), first=tab('first'), a=tab('a'), b=tab('b');
  await first.acquire(); first.write({playing:true,position:10});
  const original=first.record.session;
  let release;
  const ready=new Promise(resolve=>release=resolve);
  a.waitForRelease=b.waitForRelease=()=>ready;
  const waiting=[a.acquire(), b.acquire()];
  await Promise.resolve();
  assert.equal(first.owns(original),true);
  assert.equal(a.owns() || b.owns(),false);
  const final={playing:true,position:12,pending_finishes:[{entry_id:'old',action:'remove'}]};
  first.suspend(final); release(true);
  assert.equal((await Promise.all(waiting)).filter(Boolean).length,1);
  assert.notEqual(a.owns(),b.owns());
  assert.deepEqual(a.read().playback,final);
  assert.equal(first.write({position:80}),false);
  assert.equal(first.owns(original),false);
});

test('denied storage leaves no shared grant and the isolated page starts silently', async () => {
  const tab=browserTabs(), first=tab('first'), second=tab('second');
  first.storage={getItem:()=>null,setItem(){throw new Error('disabled');}};
  assert.equal(await first.acquire({restore:true}),true);
  assert.equal(first.storage,null);
  assert.equal(first.record.playback.playing,false);
  assert.equal(await second.acquire({restore:true}),true);
  const saved=second.record;
  second.storage.setItem=()=>{throw new Error('full');};
  assert.equal(second.write({playing:true}),false);
  assert.deepEqual(second.read(),saved);
});

test('a failed handoff publishes no grant and can be retried without losing a pending removal', async () => {
  const tab=browserTabs(), owner=tab('owner'), peer=tab('peer');
  await owner.acquire();
  const saved={position:8,pending_finishes:[{entry_id:'old',action:'remove'}]};
  owner.suspend(saved);
  const previous=owner.record.session, grant=peer.grant;
  peer.grant=claim=>{
    assert.ok(claim(previous));
    throw new Error('transaction aborted');
  };
  await assert.rejects(peer.acquire(),/aborted/);
  assert.equal(peer.owns(),false);
  assert.equal(peer.read().session,previous);
  peer.grant=grant;
  const write=peer.storage.setItem;
  peer.storage.setItem=()=>{throw new Error('full');};
  await assert.rejects(peer.acquire());
  assert.equal(peer.owns(),false);
  peer.storage.setItem=write;
  assert.equal(await peer.acquire(),true);
  assert.deepEqual(peer.read().playback,saved);
  peer.suspend(saved);
  assert.equal(await owner.acquire(),true);
});

test('losing only the shared playback record requires explicit recovery and stops the old owner', async t => {
  const tab=browserTabs(), first=tab('first'), next=tab('next');
  await first.acquire();
  first.write({playing:true,position:8});
  first.storage.removeItem(first.key);
  assert.equal(first.owns(),false);
  assert.equal(await next.acquire({restore:true}),false);
  const original=globalThis.window;
  globalThis.window={confirm:()=>false};
  t.after(()=>{globalThis.window=original;});
  assert.equal(await next.acquire(),false);
  assert.equal(next.owns(),false);
  globalThis.window.confirm=()=>true;
  assert.equal(await next.acquire(),true);
  assert.equal(first.write({playing:true}),false);
});

function holdGrant(tab) {
  const grant=tab.grant;
  let commit;
  tab.grant=claim => {
    tab.grant=grant;
    const granted=grant(claim);
    return new Promise(resolve=>{ commit=()=>resolve(granted); });
  };
  return ()=>commit();
}

test('a grant still being committed cannot play or overwrite the final position on pagehide', async () => {
  const tab=browserTabs(), first=tab('first'), second=tab('second');
  await first.acquire(); first.suspend({position:52});
  const commit=holdGrant(second);
  const waiting=second.acquire();
  await settled();
  assert.equal(second.owns(),false);
  second.suspend({position:18});
  commit();
  assert.equal(await waiting,false);
  assert.equal(first.read().owner,null);
  assert.equal(first.read().playback.position,52);
  assert.equal(await first.acquire({restore:true}),true);
});

test('an audition cannot keep a reservation if the screen resumes before it commits', async () => {
  const tab=browserTabs(), screen=tab('screen'), preview=tab('preview',null,'karaokeAudition');
  await screen.acquire();
  const grant=preview.grant;
  preview.grant=async claim => {
    preview.grant=grant;
    const reserved=grant(claim);
    screen.write({playing:true});
    return reserved;
  };
  const listen=()=>preview.acquire({prompt:false, allowed:()=>!screen.read().playback.playing});
  assert.equal(await listen(),false);
  assert.equal(preview.read().owner,null);
  assert.equal(screen.owns(),true);
  screen.write({playing:false});
  assert.equal(await listen(),true);
});

test('a new audition can start while a cancelled grant is rolling back', async () => {
  const tab=browserTabs(), preview=tab('preview',null,'karaokeAudition');
  const commit=holdGrant(preview), first=new AbortController();
  const pending=preview.acquire({signal:first.signal});
  await settled();
  first.abort();
  const retry=preview.acquire({prompt:false});
  await settled();
  assert.equal(preview.owns(),false);
  commit();
  assert.deepEqual(await Promise.all([pending,retry]),[false,true]);
  assert.equal(preview.owns(),true);
});

test('leaving while a claim is waiting cancels it, and an unanswered request cannot claim by timeout alone', async t => {
  const tab=browserTabs(), first=tab('first'), next=tab('next');
  await first.acquire(); first.write({playing:true,position:8});
  const savedWindow=globalThis.window;
  globalThis.window={confirm:()=>false};
  t.after(()=>{globalThis.window=savedWindow;});
  next.waitForRelease=()=>Promise.resolve(true);
  assert.equal(await next.acquire(),false);
  assert.equal(first.owns(),true);
  globalThis.window.confirm=()=>true;
  assert.equal(await next.acquire({prompt:false}),false);
  assert.equal(await next.acquire({preselection:()=>next.read().playback}),false);
  assert.equal(first.owns(),true);
  const claim=next.acquire();
  next.suspend({});
  assert.equal(await claim,false);
  assert.equal(await next.acquire(),true);
  assert.equal(next.record.playback.position,8);
  assert.equal(first.owns(),false);
});

test('a delayed handoff cannot stop a reselected or newly removed song', async t => {
  const tab=browserTabs(), owner=tab('screen'), peer=tab('peer');
  const original=globalThis.window;
  globalThis.window=new EventTarget();
  t.after(()=>{ owner.suspend({}); globalThis.window=original; });
  let stops=0;
  await owner.acquire();
  owner.write({playing:true, selection:1, entry:song});
  owner.listen(()=>{ stops++; });
  const target=playbackTarget(owner.record);
  for (const change of ['removed','restarted','reselected']) {
    let removed=false;
    const request=peer.acquire({target:playbackTarget(owner.record),isRetired:()=>removed});
    await settled();
    const value=owner.storage.getItem(owner.requestKey);
    if (change==='removed') {
      removed=true; // Only the requesting page has received the new playlist.
      peer.checkRelease();
    } else if (change==='restarted') {
      owner.write({...owner.record.playback,room_stream:'new'});
    } else {
      owner.write({playing:true, selection:2, entry:{...song,id:'other'}});
      owner.write({playing:true, selection:3, entry:song});
    }
    globalThis.window.dispatchEvent(Object.assign(new Event('storage'),{key:owner.requestKey,newValue:value}));
    peer.checkRelease?.();
    assert.equal(await request,false);
  }
  assert.equal(await peer.acquire({target}),false);
  assert.equal(stops,0);
  assert.equal(owner.owns(),true);
});

test('canceling a preview on either side of the pause keeps the original screen and its position', async t => {
  const tab=browserTabs(), owner=tab('screen'), peer=tab('peer');
  const original=globalThis.window;
  globalThis.window=new EventTarget();
  t.after(()=>{ owner.suspend({}); globalThis.window=original; });
  await owner.acquire();
  owner.write({entry:song, position:9, playing:true});
  const {session}=owner.record;
  owner.listen(({pause,id})=>pause && owner.write({...owner.record.playback, playing:false, audition_pause:id}));
  for (const before of [true,false]) {
    const preview=new AbortController();
    const paused=peer.pauseOwner(playbackTarget(owner.record),preview.signal);
    const value=owner.storage.getItem(owner.requestKey);
    if (before) preview.abort();
    globalThis.window.dispatchEvent(Object.assign(new Event('storage'),{key:owner.requestKey,newValue:value}));
    if (!before) preview.abort();
    assert.equal(await paused,false);
    assert.equal(owner.owns(session),true);
    assert.equal(owner.record.playback.playing,before);
    assert.equal(owner.record.playback.position,9);
  }
  owner.suspend({...owner.record.playback, playing:true});
  assert.equal(await peer.acquire({preselection:()=>peer.read().playback}),true);
  assert.equal(peer.record.playback.playing,false);
  assert.equal(peer.record.playback.position,9);
});

test('a held preview control cannot turn on sound or pause a new performance', () => {
  const button={}, actions=[];
  let selection='first:A', action='silent';
  bindPreviewButton(button,()=>selection,()=>action,(intent,at)=>actions.push([intent,at]));
  button.onpointerdown(); action='listen'; button.onclick({detail:1});
  action='pause-and-listen';
  button.onpointerdown(); selection='first:B'; button.onclick({detail:1});
  button.onpointerdown(); selection='second:B'; button.onclick({detail:1});
  button.onkeydown({code:'Space'}); selection='second:C';
  button.onkeydown({code:'Space',repeat:true});
  button.onkeyup({code:'Space'});
  button.onclick({detail:0,isTrusted:true});
  assert.deepEqual(actions,[]);
  button.onclick({detail:0});
  assert.deepEqual(actions,[['pause-and-listen','second:C']]);
});

test('closing a preview withdraws its notice without silencing the owner or canceling a later request', async t => {
  t.mock.timers.enable({apis:['Date']}); // Two gestures can share a timestamp.
  const tab=browserTabs(), owner=tab('owner'), peer=tab('peer');
  const original=globalThis.window;
  globalThis.window=new EventTarget();
  t.after(()=>{owner.suspend({}); peer.suspend({}); globalThis.window=original;});
  await owner.acquire();
  owner.listen(()=>owner.write({position:37},{release:true}));
  peer.listen(()=>assert.fail('peer cannot release the original tab'));
  const request=async signal=>{
    const pending=peer.acquire({signal});
    await settled();
    const value=owner.storage.getItem(owner.requestKey);
    return {pending, deliver:()=>owner.onStorage({key:owner.requestKey,newValue:value})};
  };
  const preview=new AbortController();
  const canceled=await request(preview.signal);
  preview.abort();
  assert.equal(await canceled.pending,false);
  const live=await request();
  canceled.deliver();
  assert.equal(owner.owns(),true);
  live.deliver();
  peer.checkRelease();
  assert.equal(await live.pending,true);
  assert.equal(peer.record.playback.position,37);
});

test('two tabs can hand off an audition without changing the paused performance', async () => {
  const tab=browserTabs(), screen=tab('screen'), left=tab('screen',null,'preview'), right=tab('remote',null,'preview');
  await screen.acquire(); screen.write({playing:false,position:24});
  const session=screen.record.session;
  assert.equal(await left.acquire(),true);
  right.waitForRelease=()=>left.suspend({});
  assert.equal(await right.acquire(),true);
  assert.equal(left.owns(),false);
  assert.equal(screen.owns(session),true);
  assert.equal(screen.record.playback.position,24);
  assert.equal(screen.suspend(screen.record.playback),true);
  assert.equal(await screen.acquire({restore:true}),true);
  assert.equal(right.owns(),true);
});

test('a restored page waits for the new queue even if an old request or stream completes first', async () => {
  const tabs=new PlaybackTabs(null,'screen');
  const entry={id:'a',job_id:'ja',status:'completed'};
  const old={entries:[entry],revision:1}, next={entries:[{id:'b',job_id:'jb',status:'completed'}],revision:2};
  await tabs.acquire(); tabs.write({entry,playing:true,position:9});
  const selections=[];
  const events=new RoomEvents(async (room,first) => {
    if (first && await tabs.acquire({restore:true})) selections.push(new LocalPlayback(tabs.read().playback).reconcile(room));
  },()=>{},()=>Object.assign(new EventTarget(),{close(){}}));
  const snapshot=(source,room)=>source.dispatchEvent(new MessageEvent('room',{data:JSON.stringify(room)}));
  try {
    events.connect(); const previous=events.source; snapshot(previous,old);
    events.suspend(); tabs.suspend(tabs.record.playback);
    events.connect(); events.source.onopen();
    events.accept(old); snapshot(previous,old);
    events.source.dispatchEvent(new Event('ping'));
    assert.equal(tabs.owns(),false);
    snapshot(events.source,next);
    await tabs.claiming;
    assert.equal(tabs.owns(),true);
    assert.deepEqual(selections.map(s=>[s.current_id,s.playing,s.position]),[['b',true,0]]);
    events.accept(old);
    assert.deepEqual(events.room,next);
  } finally { events.close(); }
});

test('late HTTP replies cannot undo a newer room command or same-revision progress update', () => {
  const current = {revision:4,server_time:100,entries:[{status:'completed'}]};
  assert.equal(isStaleRoomSnapshot({revision:3,server_time:101},current),true);
  assert.equal(isStaleRoomSnapshot({revision:4,server_time:99,entries:[{status:'running'}]},current),true);
  assert.equal(isStaleRoomSnapshot({revision:4,server_time:101},current),false);
  assert.equal(isStaleRoomSnapshot(current,current),false);
  assert.equal(isStaleRoomSnapshot({revision:5,server_time:99},current),false);
  assert.equal(isStaleRoomSnapshot({revision:0,server_time:100},{revision:0}),false);
  const events=new RoomEvents(()=>{});
  events.accept({...current, stream:'one', sequence:8},true);
  assert.equal(events.accept({...current, stream:'one', sequence:7, server_time:102}),false);
  assert.equal(events.accept({...current, stream:'one', sequence:9, server_time:97}),true);
  assert.equal(events.accept({...current, stream:'two', sequence:0, server_time:96},true),true);
  assert.equal(events.accept({...current, stream:'one', sequence:10}),false);
});

test('only the current stream can switch databases and pending finishes stay with their playlist', async () => {
  const a={room_id:'first',revision:30,entries:[{...song,status:'completed'}]};
  const b={...a,room_id:'second',revision:1};
  let playback=new LocalPlayback({playing:true});
  const events=new RoomEvents(room=>{
    playback=playback.forRoom(room);
    playback.reconcile(room);
  });
  events.accept(a,true);
  playback.command('lead',{level:.6});
  playback.command('next',{},a.entries);
  const owner=playback;
  let reply;
  const flush=owner.flushFinishes(()=>new Promise(resolve=>reply=resolve),
    ()=>assert.fail('previous database'),()=>playback===owner);
  events.accept(b,true);
  reply(a);
  await flush;
  events.accept(a); // A delayed HTTP response has the higher revision.
  assert.equal(events.room,b);
  assert.equal(playback.entry.id,song.id); // Same ID must not be filtered out.
  assert.equal(playback.state.playing,false);
  assert.equal(playback.state.levels.lead_vocals,.6);
  assert.equal(playback.nextFinish,undefined);
  playback=new LocalPlayback(playback.save());
  events.accept(a,true);
  assert.equal(playback.nextFinish.entry_id,song.id);
  assert.equal(playback.entry,null);
});

test('a revision reset on upgrade pauses an unidentified performance and keeps its writes for the original playlist', () => {
  const entry={...song,status:'completed'};
  const saved={entry,playing:true,position:8,room_revision:14,pending_finishes:[{action:'remove',entry_id:'previous'}]};
  const old={room_id:'same',revision:15,entries:[entry,{...entry,id:'previous'}]};
  const empty={room_id:'fresh',revision:0,entries:[]};
  const resumed=new LocalPlayback(saved).forRoom(old);
  assert.equal(resumed.reconcile(old).playing,true);
  assert.equal(resumed.position(),8);
  let switched=new LocalPlayback(saved).forRoom(empty);
  assert.equal(switched.reconcile(empty).playing,false);
  assert.equal(switched.entry,null);
  assert.equal(switched.nextFinish,undefined);
  switched=new LocalPlayback(switched.save()).forRoom(old);
  switched.reconcile(old);
  assert.equal(switched.nextFinish.entry_id,'previous');
  assert.equal(switched.state.playing,false);
});

test('tab restoration follows the last grant even when a successor released it, and devices are independent', async () => {
  const tab=browserTabs(), left=tabStorage(), right=tabStorage();
  const a=tab('a',left), b=tab('b',right), other=browserTabs()('phone');
  assert.equal(await a.acquire({restore:true}),true);
  assert.equal(await b.acquire({restore:true}),false);
  assert.equal(await other.acquire({restore:true}),true);
  const performance={playing:true, position:9, levels:{lead_vocals:.5}};
  a.suspend(performance);
  assert.equal(await b.acquire(),true);
  assert.equal(a.write(performance,{release:true}),false);
  assert.deepEqual(b.read().playback,performance);
  b.suspend({playing:true,position:15});
  const restoredA=tab('back-a',left), restoredB=tab('back-b',right);
  assert.equal(await restoredA.acquire({restore:true}),false);
  assert.equal(restoredA.read().owner,null);
  assert.equal(await restoredB.acquire({restore:true}),true);
  assert.deepEqual(restoredB.read().playback,{playing:true,position:15});
  assert.equal(other.owns(),true);
  assert.equal(other.record.playback.playing,false);
});

test('a new tab holds playback nobody else does, without singing by itself', async () => {
  const tab=browserTabs(), left=tabStorage();
  const closed=tab('closed',left);
  await closed.acquire({restore:true});
  const other=tab('other');
  assert.equal(await other.acquire({restore:true}),false);
  closed.suspend({playing:true,position:9});
  const opened=tab('opened');
  assert.equal(await opened.acquire({restore:true}),true);
  assert.deepEqual(opened.read().playback,{playing:false,position:9});
  opened.suspend({playing:true,position:12});
  assert.equal(await other.acquire({restore:true}),false);
  const back=tab('back',left);
  assert.equal(await back.acquire({restore:true}),false);
  assert.equal(back.read().owner,null);
});

test('a pending grant cannot overwrite a newer session even if its browser has a stale storage view', async () => {
  const tab=browserTabs(), first=tab('a'), other=tab('b');
  await first.acquire(); first.suspend({position:10});
  const old=first.storage.getItem(first.key);
  await other.acquire(); other.suspend({position:20});
  first.storage={getItem:()=>old, setItem:()=>assert.fail('stale grant')};
  assert.equal(await first.acquire({restore:true}),false);
  assert.equal(other.read().playback.position,20);
});

test('restored or paused deleted songs return to the queue head instead of the library copy', () => {
  const old={id:'removed',job_id:'old',status:'completed'}, first={id:'head',job_id:'new',status:'queued'};
  for (const playing of [false,true]) {
    const local=new LocalPlayback({entry:old,position:120,playing,pitch_semitones:3});
    local.reconcile({entries:[first],library:[old],playback_entry:old});
    assert.equal(local.entry.id,'head'); assert.equal(local.state.position,0);
    assert.equal(local.state.started_at,null); assert.equal(local.state.pitch_semitones,0);
    assert.equal(local.state.playing,playing);
    local.reconcile({entries:[],library:[old,first]});
    assert.equal(local.entry,null);
  }
});

test('removing the current song preserves pause or continuous-play intent', () => {
  const entries=[{id:'one',job_id:'one',status:'completed'},{id:'two',job_id:'two',status:'completed'}];
  for (const playing of [false,true]) {
    const local=new LocalPlayback(); local.select(entries[0],playing);
    local.command('remove',{entry_id:'one'},entries);
    assert.equal(local.pendingFinishes.at(-1).entry_id,'one');
    assert.equal(local.entry.id,'two'); assert.equal(local.state.playing,playing);
    local.command('remove',{entry_id:'two'},[entries[1]]);
    assert.equal(local.entry,null); assert.equal(local.state.playing,playing);
  }
});

test('skipping a waiting entry stays local after reload; an explicit removal is replayed as remove', async () => {
  const entries=['one','two'].map(id=>({id,job_id:id,status:'queued'}));
  let local=new LocalPlayback(); local.reconcile({entries});
  local.command('next',{entry_id:'one'},entries);
  local=new LocalPlayback(local.save());
  entries[0].status='completed';
  local.reconcile({entries});
  assert.equal(local.entry.id,'two');
  await local.flushFinishes(()=>assert.fail('a local skip must not delete a queue entry'),()=>{});
  local.command('remove',{entry_id:'two'},entries);
  local=new LocalPlayback(local.save()); const sent=[];
  await local.flushFinishes(async command=>{sent.push(command);return {entries:[entries[0]]};},room=>local.reconcile(room));
  assert.deepEqual(sent,[{action:'remove',entry_id:'two',playback_started_at:null}]);
  local.command('play',{},[entries[0]]); local.reconcile({entries:[entries[0]]});
  assert.equal(local.entry.id,'one');
});

test('the last skipped song can be restored after it becomes ready, pause and reload', () => {
  const entries = [{id:'first',job_id:'one',status:'queued'}];
  let local = new LocalPlayback();
  local.reconcile({entries});
  local.command('play',{},entries);
  // Preparation can complete while the skip gesture is activating audio.
  entries[0].status = 'completed';
  local.command('next',{entry_id:'first',waiting:true},entries);
  assert.equal(local.reconcile({entries}).current_id,null);
  assert.equal(local.allSkipped,true);
  local.command('pause',{},entries);
  local = new LocalPlayback(local.save());
  local.reconcile({entries});
  assert.equal(local.allSkipped,true);
  local.command('play',{},entries);
  assert.equal(local.reconcile({entries}).current_id,'first');
  assert.equal(local.allSkipped,false);
  assert.equal(local.state.playing,true);
  assert.deepEqual(local.pendingFinishes,[]);
});

test('a double tap or a held next button cannot skip a second song', () => {
  const entries = ['a','b','c','d'].map(id => ({id,job_id:id,status:'completed'}));
  const local = new LocalPlayback();
  local.reconcile({entries});
  const button = {disabled:false}, aims=[];
  let tab='first';
  const advance = (song,aimed) => { aims.push(aimed); local.command('next',{entry_id:song.id},entries); };
  bindSongButton(button, () => local.entry, advance, () => tab);
  for (const timeStamp of [100,250]) {
    button.onpointerdown();
    button.onclick({detail:1,timeStamp});
  }
  assert.equal(local.entry.id,'b');
  button.onpointerdown();
  advance(local.entry); // Natural end during the press.
  button.onclick({detail:1,timeStamp:3000});
  assert.equal(local.entry.id,'c');
  button.onpointerdown(); tab='second'; // Another tab took over during the press.
  button.onclick({detail:1,timeStamp:6000});
  assert.equal(local.entry.id,'d');
  button.onclick({detail:0}); // A fresh keyboard activation aims where it is now.
  assert.equal(local.entry,null);
  assert.deepEqual(aims,['first',undefined,'first','second']);
});

test('a remote step or level button keeps the target it was pressed on, and every tap counts', () => {
  const button={}, aims=[];
  let tab='first';
  bindAimedButton(button, (event, aimed) => aims.push(aimed), () => tab);
  button.onpointerdown(); tab='second'; // The display changed song during the press.
  button.onclick({detail:1});
  button.onpointerdown(); button.onclick({detail:2}); // A quick second tap still steps.
  button.onpointerdown(); tab='third'; button.onpointercancel();
  button.onclick({detail:0}); // A keyboard activation aims where it is now.
  tab='fourth'; button.onclick({detail:1}); // A click with no press of its own.
  assert.deepEqual(aims,['first','second','third','fourth']);
});

test('a shortcut or Enter during a held Next cannot retarget its release', () => {
  for (const pointer of [true, false]) {
    const entries = ['a','b','c'].map(id => ({id,job_id:id,status:'completed'}));
    const local = new LocalPlayback(), next = {};
    local.reconcile({entries});
    bindSongButton(next, () => local.entry, song => local.command('next',{entry_id:song.id},entries));
    if (pointer) next.onpointerdown({pointerId:1});
    else next.onkeydown({code:'Space'});
    next.onclick({detail:0, isTrusted:!pointer}); // N invokes click(); Enter clicks on keydown.
    assert.equal(local.entry.id,'b');
    if (pointer) next.onclick({detail:1, pointerId:1, timeStamp:1000});
    else {
      next.onkeyup({code:'Space'});
      next.onclick({detail:0,isTrusted:true});
    }
    assert.equal(local.entry.id,'b');
    assert.deepEqual(local.pendingFinishes.map(item=>item.entry_id),['a']);
  }
});

test('releasing a progress drag after the song ends cannot seek the next entry for the same recording', () => {
  const entries = ['one','two'].map(id => ({id,job_id:'same',duration:150,status:'completed'}));
  const local = new LocalPlayback();
  local.reconcile({entries});
  const slider = {value:'148'};
  let tab='first'; const aims=[], target=()=>`${tab}:${local.selectionKey}`;
  const dragging = bindSeek(slider, () => local.entry.id,
    () => { if (!dragging()) slider.value = String(local.position()); },
    (position,entry_id,aimed) => { aims.push(aimed); local.command('seek',{position,entry_id},entries); }, target);
  slider.onpointerdown();
  local.reconcile({entries:entries.toReversed()});
  local.reconcile({entries}); // The row is the same again, but the gesture has expired.
  slider.value='8'; slider.oninput(); slider.onpointerup(); slider.onchange();
  assert.equal(local.position(),0);
  slider.onpointerdown();
  slider.value = '75'; slider.oninput();
  local.command('next',{entry_id:'one'},entries);
  assert.equal(local.reconcile({entries}).current_id,'two');
  slider.onblur();
  slider.value = '.1'; slider.oninput(); slider.onchange(); // Key while still dragging.
  slider.value = '98'; slider.oninput(); slider.onpointerup();
  // A range reset to its original value need not fire change on release.
  assert.equal(local.position(),0);
  assert.equal(slider.value,'0');
  const first=target();
  slider.onkeydown?.({key:'ArrowRight'});
  slider.value = '12'; slider.oninput(); slider.onchange();
  assert.equal(local.position(),12);
  slider.onpointerdown(); slider.value = '36'; slider.oninput(); slider.onpointercancel();
  assert.equal(slider.value,'12');
  slider.onpointerdown(); tab='second'; slider.value = '20'; slider.oninput(); slider.onpointerup(); slider.onchange();
  assert.deepEqual(aims,[first]); // Changing the target cancels the drag and its preview.
  assert.equal(slider.value,'12');
  slider.value = '20'; slider.oninput(); slider.onchange();
  assert.deepEqual(aims,[first,target()]);
});

let frame;
class Context extends EventTarget {
  sampleRate = 48000;
  currentTime = 10;
  state = 'running';
  destination = {};
  createGain() { return {gain:{value:0,setTargetAtTime(value){this.value=value;}},connect(target){this.target=target;},disconnect(){this.target=null;}}; }
  createBufferSource() {
    return {playbackRate:{value:1},connect(target){this.target=target;},start(time,offset,duration){this.started=[time,offset];this.length=duration;},stop(){this.stopped=true;},disconnect(){}};
  }
  resume() { return Promise.resolve(); }
  close() { this.state='closed'; return Promise.resolve(); }
  decodeAudioData(data) { return Promise.resolve({duration:20, tag:data}); }
}
globalThis.window = {AudioContext:Context};
const metadata = {sample_rate:48000, channels:2, frames:960000, chunk_frames:960000, padding_frames:256};
const fetchAudio = async url => ({ok:true,json:async()=>metadata,arrayBuffer:async()=>url});
globalThis.fetch = fetchAudio;
const song = {id:'one',job_id:'one',duration:20,artifacts:{mv:'video.mp4',instrumental_preview:'instrumental',backing_vocals_preview:'backing',lead_vocals_preview:'lead'}};
const state = {current_id:'one',position:3,started_at:100,playing:true,levels:{instrumental:1,backing_vocals:1,lead_vocals:0}};
function setup(onEnd=()=>{}) {
  let position=0, since=10, p;
  const video = Object.assign(new EventTarget(), {readyState:4,load(){},removeAttribute(name){delete this[name];},
    pause(){position=this.currentTime;this.paused=true;},
    play(){since=p.context.currentTime;this.paused=false;return Promise.resolve();}});
  Object.defineProperty(video,'currentTime',{configurable:true,
    get:()=>position+(video.paused ? 0 : (p?.context?.currentTime ?? 10)-since),
    set:value=>{position=value;since=p?.context?.currentTime ?? 10;}});
  p=new Player(video,()=>{},onEnd);
  // Most tests advance the audio clock explicitly. Scheduling itself is
  // exercised with fake timers below, independent of monitor refresh rate.
  p.scheduleTick=()=>{};
  frame=()=>p.tick();
  return p;
}
const clockOffset = () => 100-Date.now()/1000;
const output = (local, position) => local.observe(local.entry.id, local.state.started_at, position);
test('media maintenance sleeps while idle and preserves a precise start without per-frame work', async t => {
  t.mock.timers.enable({apis:['setTimeout', 'Date'], now:100000});
  const p=setup(), ticks=[], ended=[];
  delete p.scheduleTick;
  p.onTick=value=>ticks.push(value);
  p.onEnd=id=>ended.push(id);
  await p.unlock(); await p.load(song);
  Object.defineProperty(p.context,'currentTime',{get:()=>10+(Date.now()-100000)/1000});
  const advance = milliseconds => {
    for(let remaining=milliseconds; remaining>0;) {
      const step=Math.min(25,remaining); t.mock.timers.tick(step); remaining-=step;
    }
  };
  try {
    advance(1000);
    assert.deepEqual(ticks,[]);
    await p.apply({...state,position:0,started_at:Date.now()/1000+.125},0);
    const sources=[...p.sources], audible=p.audibleWhen;
    advance(100); assert.equal(p.video.paused,true);
    advance(25); assert.equal(p.video.paused,false);
    assert.ok(Math.abs(p.context.currentTime-audible)<1e-8);
    ticks.length=0;
    advance(1000);
    assert.equal(ticks.length,10);
    assert.ok(Math.abs(ticks.at(-1)-1)<1e-8);
    assert.deepEqual(p.sources,sources);
    p.stop(); const pausedTicks=ticks.length;
    advance(1000);
    assert.equal(ticks.length,pausedTicks);
    assert.ok(sources.every(source=>source.stopped));
    assert.deepEqual(ended,[]);
    await p.apply({...state,position:19.5,started_at:Date.now()/1000},0);
    advance(750);
    assert.deepEqual(ended,['one']);
    const finalTicks=ticks.length;
    advance(1000);
    assert.equal(ticks.length,finalTicks);
    assert.deepEqual(ended,['one']);
  } finally {p.dispose();}
});

test('two-track songs load two streams, retain the bed and adjust only the lead', async () => {
  const previous = globalThis.fetch, urls = [];
  globalThis.fetch = async url => {
    urls.push(url);
    return {ok:true, json:async()=>({...metadata, stems:['accompaniment','lead_vocals']}), arrayBuffer:async()=>url};
  };
  const p=setup();
  try {
    await p.unlock();
    const entry={...song,artifacts:{mv:'silent.mp4',accompaniment:'bed.flac',lead_vocals:'lead.flac'}};
    await p.load(entry); await p.apply(state,clockOffset());
    assert.equal(p.sources.length,2);
    assert.equal(p.sources[0].target,p.gains[0]); assert.equal(p.sources[1].target,p.gains[2]);
    assert.ok(!urls.some(url=>url.includes('/backing_vocals/') || url.includes('/instrumental/')));
    const sources=[...p.sources];
    for (const lead of [0,.35,1]) {
      p.setLevels({lead_vocals:lead});
      assert.equal(p.gains[0].gain.value,1); assert.equal(p.gains[2].gain.value,lead);
      assert.deepEqual(p.sources,sources);
    }
    assert.equal(p.matches({...entry,artifacts:{...entry.artifacts,accompaniment:'new.flac'}}),false);
    await p.load(entry,12); await p.apply({...state,position:12,started_at:101},clockOffset());
    assert.ok(p.sources.every(source=>source.started[1]===12));
    p.clear(); assert.equal(p.sources.length,0);
  } finally {p.clear();globalThis.fetch=previous;}
});
// The wall clock and simulated AudioContext advance only when the test asks.
beforeEach(t => t.mock.method(Date, 'now', () => 100_000));

test('two devices play, pause, seek and mix independently across shared queue updates', async () => {
  const room={revision:1,entries:[{...song,status:'completed'},{...song,id:'two',status:'queued'}]};
  const computer=new LocalPlayback(), phone=new LocalPlayback(), desktop=setup(), mobile=setup();
  const snapshot=device=>device.reconcile(room);
  const command=(device,action,extra={})=>device.command(action,extra,room.entries);
  try {
    for (const [device,p] of [[computer,desktop],[phone,mobile]]) {
      snapshot(device); await p.unlock(); await p.load(device.entry);
      command(device,'play'); command(device,'ready'); await p.apply(snapshot(device),0);
    }
    const desktopSources=[...desktop.sources];
    assert.equal(desktopSources.length,3); assert.equal(mobile.sources.length,3);
    command(phone,'seek',{position:9}); command(phone,'ready'); command(phone,'lead',{level:1});
    await mobile.apply(snapshot(phone),0);
    command(phone,'pause'); await mobile.apply(snapshot(phone),0);
    // Even a legacy client changing server transport is only a queue update here.
    Object.assign(room,{revision:2,current_id:'two',playing:false,position:19,levels:{lead_vocals:0}});
    await desktop.apply(snapshot(computer),0);
    assert.equal(computer.state.playing,true); assert.equal(computer.state.position,0);
    assert.equal(computer.state.levels.lead_vocals,0);
    assert.equal(phone.state.position,9); assert.equal(phone.state.levels.lead_vocals,1);
    assert.ok(desktopSources.every(s=>!s.stopped)); assert.deepEqual(desktop.sources,desktopSources);
    assert.equal(mobile.sources.length,0);
    command(phone,'next',{entry_id:'one'});
    assert.equal(phone.entry.id,'two'); assert.equal(phone.state.started_at,null);
    assert.equal(computer.entry.id,'one');
    room.entries[1].status='completed'; snapshot(phone); command(phone,'ready');
    assert.equal(phone.state.playing,false); assert.equal(phone.state.started_at,null);
    command(phone,'play'); command(phone,'ready');
    assert.notEqual(phone.state.started_at,null);
  } finally { desktop.clear(); mobile.clear(); }
});

test('finishing on one device does not interrupt the other or resurrect a removed queue item', t => {
  let now=100; t.mock.method(Date,'now',()=>now*1000);
  const room={entries:[{...song,status:'completed'},{...song,id:'two',status:'completed'}]};
  const computer=new LocalPlayback(), phone=new LocalPlayback();
  for (const device of [computer,phone]) {
    device.reconcile(room); device.command('play',{},room.entries); device.command('ready',{},room.entries);
  }
  now+=5;
  output(computer,5); output(phone,5);
  phone.command('next',{entry_id:'one'},room.entries);
  assert.deepEqual(phone.nextFinish,{action:'finish',entry_id:'one',playback_started_at:100});
  room.entries.shift();
  computer.reconcile(room); phone.reconcile(room);
  assert.equal(computer.entry.id,'one'); assert.equal(computer.position(),5);
  assert.equal(computer.state.playing,true); assert.equal(phone.entry.id,'two');
  const unchanged=phone.save();
  phone.command('next',{entry_id:'one'},room.entries);
  assert.deepEqual(phone.save(),unchanged);
  phone.command('next',{entry_id:'two'},room.entries);
  phone.reconcile(room); // HTTP finish acknowledgement has not arrived yet.
  assert.equal(phone.entry,null);
  room.entries.push({...song,id:'three'}); phone.reconcile(room);
  assert.equal(phone.entry.id,'three'); assert.equal(phone.state.playing,true);
});

test('a removed performance survives seek and buffering until it is paused or the page reloads', () => {
  const original = {...song,status:'completed'}, head = {...original,id:'two',job_id:'two'};
  const local = new LocalPlayback();
  local.select(original,true);
  local.command('pitch',{pitch_semitones:3},[original,head]);
  local.command('ready',{},[original,head]); output(local,2);
  const room = {entries:[head],playback_entry:original};
  local.reconcile(room);
  local.command('seek',{entry_id:original.id,position:9},room.entries);
  assert.equal(local.reconcile(room).current_id,original.id);
  local.command('ready',{},room.entries); output(local,10);
  local.command('buffering',{playback_started_at:local.state.started_at,position:10},room.entries);
  assert.equal(local.reconcile(room).current_id,original.id);
  assert.equal(local.position(),10); assert.equal(local.state.pitch_semitones,3);
  const restored = new LocalPlayback(local.save());
  local.command('pause',{},room.entries);
  for (const tab of [local,restored]) {
    assert.equal(tab.reconcile(room).current_id,head.id);
    tab.reconcile(room);
    assert.equal(tab.pendingFinishes.length,1);
    assert.equal(tab.pendingFinishes[0].action,'record_played');
    assert.equal(tab.pendingFinishes[0].entry_id,original.id);
    assert.ok(tab.pendingFinishes[0].playback_started_at);
  }
});

test('an older queue and a follower cannot infer an end, even after taking over and adjusting lead', () => {
  const a={...song, id:'a',status:'completed'}, b={...a,id:'b'};
  const older={entries:[a],revision:6}, newer={entries:[b],revision:7};
  const owner=new LocalPlayback({playing:true});
  owner.reconcile(newer);
  owner.command('ready',{},newer.entries); output(owner,1);
  owner.command('pause',{},newer.entries);
  for (const rooms of [[older,newer],[newer,older]]) {
    const peer=new LocalPlayback(owner.save());
    for (const room of rooms) peer.reconcile(room,0,false);
    assert.equal(peer.entry.id,'b');
    peer.command('lead',{level:leadLevel(peer.state)},older.entries);
    peer.reconcile(older); peer.reconcile(newer);
    assert.equal(peer.entry.id,'b');
    assert.deepEqual(peer.pendingFinishes,[]);
  }
});

test('readiness and selection may arrive in either order without moving the wrong song', () => {
  const a={...song,status:'completed'}, b={...a,id:'second'};
  const ready={room_id:'home', stream:'server', sequence:8, revision:4, entries:[a,b]};
  const waiting={...ready, sequence:7, entries:[{...a,status:'running'},b]};
  const owner=new LocalPlayback();
  owner.reconcile(waiting);
  const early=new LocalPlayback(owner.save());
  early.reconcile(ready,0,false);
  assert.equal(early.entry.status,'running'); // A room update alone cannot authorize a finish.
  owner.reconcile(ready);
  owner.command('play',{},ready.entries); owner.command('ready',{},ready.entries); output(owner,2);
  for (const first of [waiting,ready]) {
    const peer=new LocalPlayback(owner.save());
    peer.reconcile(first,0,false);
    assert.equal(peer.selectionKey,owner.selectionKey);
    assert.equal(peer.entry.status,'completed');
    peer.reconcile(first);
    if (first===waiting) assert.equal(peer.command('next',{},first.entries),null);
    peer.reconcile(ready);
    peer.command('lead',{level:1});
    assert.equal(peer.reconcile(ready).current_id,a.id);
    assert.equal(peer.position(),2);
    assert.deepEqual(peer.pendingFinishes,[]);
    peer.command('next',{},ready.entries);
    assert.equal(peer.nextFinish.entry_id,a.id);
    assert.equal(peer.entry.id,b.id);
  }
  // A genuine later loss of media or a service restart must still be seen.
  for (const stamp of [{sequence:9}, {stream:'new',sequence:0}]) {
    const next=new LocalPlayback(owner.save());
    assert.equal(next.reconcile({...waiting,...stamp}).current_id,b.id);
    assert.deepEqual(next.pendingFinishes,[]);
  }
});

test('a rejected command leaves output, mixer and queue evidence intact for a safe pause', () => {
  const entry={...song,status:'completed'}, entries=[entry,{...entry,id:'second'}];
  for (const action of ['next','remove','lead','pause']) {
    const local=new LocalPlayback({playing:true});
    local.reconcile({entries}); local.command('ready',{},entries); output(local,3);
    const room={playback_protocol:1, entries:action==='pause' ? entries.slice(1) : entries};
    assert.equal(local.applyCommand(action,{level:1},room,2,()=>false),null);
    assert.equal(local.live,true);
    assert.equal(local.entry.id,entry.id);
    assert.equal(local.state.levels.lead_vocals,0);
    assert.equal(local.position(),3);
    assert.equal(local.nextFinish,undefined);
    local.command('pause',{});
    local.reconcile(room,2);
    const restored=new LocalPlayback(local.save());
    restored.reconcile(room,2);
    assert.equal(restored.state.playing,false);
    if (action==='pause') assert.deepEqual(restored.pendingFinishes,
      [{action:'record_played',entry_id:entry.id,playback_started_at:99}]);
    else {
      assert.deepEqual(restored.pendingFinishes,[]);
      assert.equal(restored.position(),3);
    }
  }
});

test('readiness, count-in and seeking to a nonzero position are not proof of live output', () => {
  const a={...song,status:'completed'}, b={...a,id:'two'};
  for (const position of [0,18]) {
    const p=new LocalPlayback({playing:true});
    p.reconcile({entries:[a,b]});
    p.command('seek',{position},[a,b]); p.command('ready',{},[a,b]); output(p,position);
    p.reconcile({entries:[b],playback_entry:a});
    assert.equal(p.entry.id,'two');
    assert.deepEqual(p.pendingFinishes,[]);
  }
});

test('restoring an ambiguous old finish asks before deleting, and a missing row can only add history', async () => {
  const entry = {...song,status:'completed'};
  for (const queued of [true,false]) {
    const saved = {pending_finishes:[{action:'finish',entry_id:entry.id,playback_started_at:123}]};
    const local = new LocalPlayback(saved);
    const sent = [], send = async body => { sent.push(body.action); };
    await local.flushFinishes(send,()=>{});
    assert.deepEqual(sent,[]);
    local.confirmLegacy(queued ? [entry] : [], target=>{ assert.equal(target.id,entry.id); return false; });
    local.reconcile({entries:queued ? [entry] : [], playback_protocol:1});
    await local.flushFinishes(send,()=>{});
    assert.deepEqual(sent,queued ? [] : ['record_played']);
  }
});

test('a server without history-only writes gets no substitute finish or blocked removals', async () => {
  const history={action:'record_played',entry_id:'sung',playback_started_at:123}, remove={action:'remove',entry_id:'other'};
  const local=new LocalPlayback({pending_finishes:[history,remove]});
  const sent=[], flush=()=>local.flushFinishes(async operation=>sent.push(operation),()=>{});
  local.reconcile({entries:[]});
  await flush();
  assert.deepEqual(sent,[remove]);
  assert.deepEqual(local.save().pending_finishes,[history]);
  local.reconcile({entries:[],playback_protocol:1});
  await flush();
  assert.deepEqual(sent,[remove,history]);
});

test('a delayed manifest failure reaches the latest waiter and can be retried once', async t => {
  const p = setup(), original = globalThis.fetch;
  p.pitchFactory=async()=>({input:{},setPitch(){}});
  let fail, hits = 0;
  t.mock.method(globalThis, 'fetch', (...args) => {
    if (String(args[0]).includes('/playback') && ++hits === 1)
      return new Promise(resolve=>{fail=()=>resolve(new Response('',{status:404}));});
    return original(...args);
  });
  try {
    await p.unlock();
    const loads = [p.load(song), p.load(song, 8)];
    await settled();
    fail();
    assert.deepEqual((await Promise.allSettled(loads)).map(load=>load.status),['rejected','rejected']);
    p.setLevels({lead_vocals:.5}); p.setPitch(1);
    assert.equal(hits,1);
    await p.load(song,8);
    assert.ok(p.hasAudio(8));
  } finally { p.clear(); }
});

test('seeking during initial buffering uses the new window without waiting for the old one', async t => {
  const p = setup(), entry = {...song, duration:80};
  let fail, first, manifests = 0;
  t.mock.method(globalThis, 'fetch', streamingFetch((url, {signal}) => {
    if (url.endsWith('/playback')) manifests++;
    if (url.endsWith('/lead_vocals/0')) {
      first = signal;
      return new Promise(resolve => { fail = () => resolve(new Response('', {status:404})); });
    }
  }));
  await p.unlock();
  const opening = p.load(entry);
  await settled();
  const seek = p.load(entry, 60);
  try {
    await settled();
    assert.equal(first.aborted, true);
    await seek;
    assert.equal(manifests, 1);
    await p.apply({...state, position:60}, clockOffset());
    const sources = [...p.sources];
    assert.ok(sources.length && sources[0].buffer.tag.includes('/7?'));
    fail();
    await opening;
    assert.ok(p.hasAudio(60) && sources.every(source => !source.stopped));
    assert.equal(p.video.currentTime, 60);
  } finally {
    p.clear(); fail();
    await Promise.allSettled([opening, seek]);
  }
});

test('interrupting initial pitch setup preserves the sound gesture, without scheduling by itself', async () => {
  const p = setup();
  let resume;
  p.pitchFactory=()=>new Promise(resolve=>{resume=()=>resolve({input:{},setPitch(){}});});
  try {
    const init=p.unlock();
    await settled();
    p.context.state='interrupted'; p.context.onstatechange();
    resume(); await init;
    assert.equal(p.unlocked,true);
    p.context.state='running'; p.context.onstatechange();
    assert.equal(p.sources.length,0);
  } finally { p.dispose(); }
});

test('only output past the requested sample counts as singing or advances the saved position', async t => {
  let now = 100; t.mock.method(Date,'now',()=>now*1000);
  const entries = ['one','two'].map(id=>({...song,id,status:'completed'}));
  const local = new LocalPlayback(), p = setup();
  p.onTick = position => local.observe(p.entry.id,p.startedAt,position);
  try {
    local.select(entries[0],true);
    await p.unlock();
    p.context.outputLatency = .24;
    for (const entry of entries) {
      local.command('seek',{position:5},entries);
      await p.load(entry,5);
      local.command('ready',{},entries);
      now += 2;
      await p.apply(local.reconcile({entries}),0);
      p.context.currentTime = p.audibleWhen;
      p.tick();
      assert.equal(local.save().position,5); assert.equal(local.save().played_at,null);
      if (entry.id === 'one') {
        local.command('next',{},entries);
        assert.equal(local.pendingFinishes.at(-1).playback_started_at,null);
      } else {
        now += 10;
        p.context.currentTime += .24 + .125;
        output(local,p.position());
        local.command('pause',{},entries);
        assert.ok(Math.abs(local.position()-5.125)<1e-9);
        assert.ok(Math.abs(local.playedAt-(now-.125))<1e-9);
      }
    }
  } finally {p.dispose();}
});

test('queue to top inserts after the playing song without changing either device transport', () => {
  const entries = ['one', 'two', 'three', 'four'].map(id => ({...song,id,status:'completed'}));
  assert.deepEqual(queueToTop(entries,'four'),['four','one','two','three']);
  assert.deepEqual(queueToTop(entries,'four','one'),['one','four','two','three']);
  assert.deepEqual(queueToTop(entries,'four','two'),['two','four','one','three']);
  assert.equal(queueToTop(entries,'one'),null);
  assert.equal(queueToTop(entries,'one','one'),null);
  assert.equal(queueToTop(entries,'two','one'),null);
  assert.equal(queueToTop(entries,'deleted'),null);
  assert.deepEqual(queueToTop(entries,'four','removed-playing-entry'),['four','one','two','three']);
  assert.deepEqual(queueToTop(entries,'four',['one']),['one','four','two','three']);
  assert.deepEqual(queueToTop(entries,'four',['two','one']),['one','two','four','three']);
  assert.equal(queueToTop(entries,'two',['one','two']),null);
  assert.deepEqual(entries.map(e=>e.id),['one','two','three','four']);
  const computer = new LocalPlayback(), phone = new LocalPlayback();
  computer.select(entries[1],true); phone.select(entries[0],true);
  const before = [computer,phone].map(p=>p.save());
  const room = {entries:queueToTop(entries,'four',computer.entry.id).map(id=>entries.find(e=>e.id===id))};
  for (const device of [computer,phone]) device.reconcile(room);
  assert.deepEqual([computer,phone].map(p=>p.save()),before);
  assert.ok(computer.state.playing && phone.state.playing);
  // An idle browser still receives other devices' active entry IDs.
  const orderingPhone = new LocalPlayback();
  const shared = {entries, playing_entry_ids:['one']};
  orderingPhone.reconcile(shared);
  assert.equal(orderingPhone.state.playing,false);
  assert.deepEqual(queueToTop(shared.entries,'three',shared.playing_entry_ids),['one','three','two','four']);
});

test('only idle preselection follows queue order; pause, refresh and seek preserve a performance', t => {
  let now=100; t.mock.method(Date,'now',()=>now*1000);
  const entries = ['one','two','three'].map(id => ({...song,id,status:'completed'}));
  const idle = new LocalPlayback({levels:{lead_vocals:.35}});
  idle.reconcile({entries});
  const singing = new LocalPlayback(idle.save());
  singing.command('play',{},entries); singing.command('ready',{},entries);
  singing.command('pitch',{pitch_semitones:2},entries);
  now+=12;
  output(singing,12);
  const before = singing.save();
  const reordered = queueToTop(entries,'three').map(id => entries.find(e => e.id === id));
  idle.reconcile({entries:reordered}); singing.reconcile({entries:reordered});
  assert.equal(idle.entry.id,'three'); assert.equal(idle.state.position,0);
  assert.equal(idle.state.playing,false); assert.equal(idle.state.pitch_semitones,0);
  assert.equal(idle.state.levels.lead_vocals,.35);
  assert.deepEqual(singing.save(),before);
  singing.command('pause',{},reordered);
  for (const paused of [singing,new LocalPlayback(singing.save())]) {
    paused.reconcile({entries:reordered});
    assert.equal(paused.entry.id,'one'); assert.equal(paused.position(),12);
    assert.equal(paused.state.playing,false); assert.equal(paused.state.pitch_semitones,2);
    paused.command('play',{},reordered); paused.command('ready',{},reordered);
    assert.equal(paused.position(),12);
  }
  const seeked = new LocalPlayback(); seeked.reconcile({entries});
  seeked.command('pitch',{pitch_semitones:3},entries);
  seeked.command('seek',{position:8},entries); seeked.reconcile({entries:reordered});
  assert.equal(seeked.entry.id,'one'); assert.equal(seeked.position(),8);
  for (const action of ['restart','seek']) {
    const selected = new LocalPlayback(seeked.save());
    selected.command(action,{position:0},reordered);
    for (const browser of [selected,new LocalPlayback(selected.save())]) {
      browser.reconcile({entries:reordered});
      assert.equal(browser.entry.id,'one'); assert.equal(browser.position(),0);
      assert.equal(browser.state.pitch_semitones,3); assert.equal(browser.playedAt,null);
    }
  }
  idle.command('play',{},reordered); idle.command('ready',{},reordered);
  assert.equal(idle.entry.id,'three');
  idle.command('next',{},reordered); idle.reconcile({entries:reordered});
  assert.equal(idle.entry.id,'one');
});

test('a ready song behind a preparing head retains its place when paused and resumed', t => {
  let now=100; t.mock.method(Date,'now',()=>now*1000);
  const entries=[{...song,status:'queued'},{...song,id:'ready',status:'completed',duration:60}];
  const local=new LocalPlayback(); local.reconcile({entries});
  local.command('play',{},entries); local.reconcile({entries}); local.command('ready',{},entries);
  local.command('pause',{},entries); local.reconcile({entries});
  assert.equal(local.entry.id,'ready'); assert.equal(local.playedAt,null);
  local.command('play',{},entries); local.command('ready',{},entries);
  now+=30; output(local,30);
  local.command('pause',{},entries); local.reconcile({entries});
  assert.equal(local.entry.id,'ready'); assert.equal(local.position(),30);
  local.command('play',{},entries); local.reconcile({entries}); local.command('ready',{},entries);
  now+=2; output(local,32);
  assert.equal(local.entry.id,'ready'); assert.equal(local.position(),32);
});

test('failed finishes survive reload, retry idempotently and do not repeat or skip the next song', async t => {
  let now=100; t.mock.method(Date,'now',()=>now*1000);
  const entries=['one','two','three'].map(id=>({...song,id,status:'completed'}));
  const room={entries:[...entries],history:[]};
  let local=new LocalPlayback(); local.reconcile(room);
  local.command('play',{},entries); local.command('ready',{},entries); now+=5; output(local,5);
  local.command('next',{entry_id:'one'},entries,60);
  const finish={action:'finish',entry_id:'one',playback_started_at:160};
  await assert.rejects(local.flushFinishes(async body=>{
    assert.deepEqual(body,finish); throw new Error('offline');
  },()=>assert.fail('unconfirmed operation')));
  local=new LocalPlayback(JSON.parse(JSON.stringify(local.save()))); local.reconcile(room);
  assert.equal(local.entry.id,'two'); assert.equal(local.pendingFinishes.length,1);
  const send=async body=>{
    const entry=room.entries.find(e=>e.id===body.entry_id);
    if(entry) { room.entries=room.entries.filter(e=>e!==entry); room.history.push(entry.id); }
    return {...room};
  };
  await assert.rejects(local.flushFinishes(async body=>{
    await send(body); throw new Error('response lost');
  },()=>assert.fail('lost response')));
  local.command('ready',{},room.entries); now+=5; output(local,5);
  local.command('next',{entry_id:'two'},room.entries,60);
  assert.equal(local.pendingFinishes.length,2);
  const sent=[];
  await local.flushFinishes(async body=>{sent.push(body); return send(body);},updated=>local.reconcile(updated));
  assert.deepEqual(sent,[finish,{action:'finish',entry_id:'two',playback_started_at:165}]);
  assert.deepEqual(room.history,['one','two']); assert.deepEqual(room.entries.map(e=>e.id),['three']);
  assert.equal(local.entry.id,'three'); assert.equal(local.state.playing,true);
  assert.equal(local.pendingFinishes.length,0);
  assert.equal(new LocalPlayback(local.save()).pendingFinishes.length,0);
});

test('an in-flight finish transfers with the audio session; the old response cannot overwrite its successor', async () => {
  const entries=['one','two','three'].map(id=>({...song,id,status:'completed'}));
  const first=new LocalPlayback(); first.reconcile({entries}); first.command('next',{},entries);
  let resolve, owns=true, accepted=0;
  const pending=first.flushFinishes(()=>new Promise(done=>resolve=done),()=>accepted++,()=>owns);
  const second=new LocalPlayback(JSON.parse(JSON.stringify(first.save())));
  owns=false;
  second.command('next',{},entries);
  resolve({entries:entries.slice(1)}); await pending;
  assert.equal(accepted,0); assert.equal(first.pendingFinishes.length,1);
  assert.equal(second.entry.id,'three'); assert.equal(second.pendingFinishes.length,2);
  const sent=[];
  await second.flushFinishes(async body=>{sent.push(body.entry_id);return {entries:entries.slice(2)};},()=>{});
  assert.deepEqual(sent,['one','two']); assert.equal(second.pendingFinishes.length,0);
});

test('a failed receipt write retries locally, including after another tab takes over', async () => {
  const entries=['one','two'].map(id=>({...song,id,status:'completed'}));
  let local=new LocalPlayback();
  local.reconcile({entries});
  local.command('next',{},entries);
  local.command('remove',{},entries);
  const sent=[], send=async item=>sent.push([item.action,item.entry_id]);
  const first=local.flushFinishes(send,()=>{},()=>true,()=>false);
  // A mixer change can commit before the response. Keep the receipt with
  // the original operation so neither a retry nor a new tab resends it.
  assert.ok(local.applyCommand('lead',{level:.8},{entries},0,()=>true));
  await assert.rejects(first);
  await assert.rejects(local.flushFinishes(send,()=>{},()=>true,()=>false));
  assert.deepEqual(sent,[['finish','one']]);
  local=new LocalPlayback(local.save());
  await local.flushFinishes(send,()=>{});
  assert.deepEqual(sent,[['finish','one'],['remove','two']]);
  assert.deepEqual(local.pendingFinishes,[]);
});

test('a finish refused after loss of media leaves the row available even if the receipt arrives late', async () => {
  const entries=[{...song,status:'completed'}], local=new LocalPlayback();
  const events=new RoomEvents(room=>local.reconcile(room));
  events.accept({entries,revision:1},true);
  local.command('next',{},entries);
  assert.equal(local.entry,null);
  const reply={entries:[{...song,status:'failed'}],revision:1};
  const latest={entries:[...reply.entries,{...song,id:'two'}],revision:2};
  events.accept(latest,true);
  assert.equal(local.entry.id,'two');
  const accept=view=>{ if (!events.accept(view)) local.reconcile(events.room); };
  await assert.rejects(local.flushFinishes(async()=>reply, accept, ()=>true, ()=>false), /未能保存/);
  assert.equal(events.room,latest);
  assert.equal(local.isFinished(song.id),false);
  assert.equal(local.entry.status,'failed');
  await local.flushFinishes(()=>assert.fail('already confirmed'),()=>{});
  assert.equal(local.nextFinish,undefined);
});

test('resuming at the last sample allows one natural finish, and seeking alone never counts as singing', async () => {
  const entry={...song,status:'completed'}, room={entries:[entry]};
  const local=new LocalPlayback({entry,position:song.duration,positioned:true});
  const p=setup(()=>local.command('next',{entry_id:song.id},room.entries));
  p.onTick=position=>output(local,position);
  try {
    local.command('play',{},room.entries);
    const {position}=local.reconcile(room);
    await p.unlock(); await p.load(song,position);
    local.command('ready',{},room.entries);
    await p.apply(local.reconcile(room),0);
    assert.ok(p.sources.every(s=>s.length>0));
    assert.equal(local.playedAt,null);
    assert.equal(local.nextFinish,undefined);
    p.context.currentTime+=1; frame(); frame();
    assert.equal(local.entry,null);
    assert.equal(local.pendingFinishes.length,1);
    assert.ok(local.nextFinish.playback_started_at>0);
  } finally {p.dispose();}
});

test('manual preparation actions cover failures and backoff without interrupting an older performance', () => {
  assert.deepEqual(preparationRetry({status:'failed'}),{action:'retry',label:'重试'});
  assert.deepEqual(preparationRetry({status:'completed',video_refresh_error:{}}),{action:'retry',label:'重试更新'});
  assert.deepEqual(preparationRetry({status:'queued',next_retry_at:123}),{action:'retry',label:'重试'});
  for (const status of ['completed','queued','running','unprepared']) assert.equal(preparationRetry({status}),null);
  const original={...song,status:'completed'}, local=new LocalPlayback();
  local.select(original,true);
  local.command('ready',{},[original]);
  output(local, 1);
  const before=local.save();
  const replacement={...song,id:'new-entry',job_id:'new-job',status:'queued',artifacts:{}};
  local.reconcile({entries:[replacement],library:[original]});
  assert.deepEqual(local.save(),before);
  local.command('next',{},[replacement]);
  assert.equal(local.pendingFinishes.at(-1).entry_id,original.id);
  assert.equal(local.entry.id,replacement.id);
});

test('a browser waiting to sing starts the first ready song without arming another browser or overriding pause', () => {
  const pending={...song,status:'queued'}, ready={...song,id:'ready',status:'completed'};
  const local=new LocalPlayback(), other=new LocalPlayback();
  const room={entries:[pending]};
  local.reconcile(room); other.reconcile(room);
  local.command('play',{},room.entries);
  assert.equal(local.state.playing,true);
  assert.equal(local.state.started_at,null);
  room.entries.push(ready);
  local.reconcile(room); other.reconcile(room);
  assert.equal(local.entry.id,'ready'); assert.equal(local.state.playing,true);
  assert.equal(other.state.playing,false);
  assert.equal(other.entry.id,pending.id);
  const unclaimed = LocalPlayback.fromTab({owner:null,playback:local.save()});
  assert.equal(unclaimed.reconcile(room).current_id,'ready');
  assert.equal(unclaimed.state.playing,false);
  assert.equal(unclaimed.reconcile({entries:[pending]}).current_id,pending.id);
  assert.equal(unclaimed.nextFinish,undefined);
  local.command('pause',{},room.entries);
  room.entries[0]={...pending,status:'completed'};
  local.reconcile(room);
  assert.equal(local.state.playing,false);
  assert.equal(local.entry.id,pending.id);
});

test('a failed start stays on the selected song for retry across a handoff', () => {
  const room={entries:[{id:'preparing',status:'queued'},{...song,status:'completed'}]};
  const local=new LocalPlayback({playing:true});
  local.reconcile(room);
  local.command('load_error',{entry_id:song.id,message:'音轨加载失败'},room.entries);
  const peer=new LocalPlayback(local.save());
  peer.command('pitch',{pitch_semitones:1},room.entries);
  const view=peer.reconcile(room);
  assert.equal(view.current_id,song.id);
  assert.equal(view.playing,false);
  assert.equal(view.load_error,'音轨加载失败');
  local.command('next',{entry_id:song.id},room.entries);
  assert.equal(local.entry.id,'preparing');
  assert.equal(local.state.playing,false);
  assert.equal(local.nextFinish.playback_started_at,null);
  peer.command('play',{},room.entries);
  assert.equal(peer.state.load_error,'');
  assert.equal(peer.reconcile(room).current_id,song.id);
  assert.equal(peer.state.pitch_semitones,1);
});

test('browser refresh restores only its own playback intent, with no clock before audio is ready', t => {
  let now=100; t.mock.method(Date,'now',()=>now*1000);
  const room={entries:[{...song,status:'completed'},{...song,id:'two',status:'completed'}]};
  const computer=new LocalPlayback(); computer.reconcile(room);
  computer.command('next',{entry_id:'one'},room.entries);
  assert.equal(computer.state.playing,false);
  computer.command('play',{},room.entries); computer.command('ready',{},room.entries);
  computer.command('lead',{level:1},room.entries); computer.command('pitch',{pitch_semitones:2},room.entries);
  now+=7; output(computer,7);
  const restored=new LocalPlayback(JSON.parse(JSON.stringify(computer.save())));
  restored.reconcile({...room,playing:true,position:99,current_id:'one'});
  assert.equal(restored.entry.id,'two'); assert.equal(restored.position(),7);
  assert.deepEqual(restored.state.levels,{instrumental:1,backing_vocals:1,lead_vocals:1}); assert.equal(restored.state.pitch_semitones,2);
  assert.equal(restored.state.playing,true); assert.equal(restored.state.started_at,null);
  restored.command('next',{entry_id:'two'},room.entries);
  assert.equal(restored.pendingFinishes.at(-1).playback_started_at,100);
  const other=new LocalPlayback(); other.reconcile(room);
  assert.equal(other.entry.id,'one'); assert.equal(other.position(),0); assert.equal(other.state.levels.lead_vocals,0);
  computer.command('pause',{},room.entries);
  assert.equal(new LocalPlayback(computer.save()).state.playing,false);
});

test('an empty playback queue keeps waiting for a ready song until this browser pauses', () => {
  const local=new LocalPlayback(), other=new LocalPlayback();
  const room={entries:[{...song,status:'completed'}]};
  local.reconcile(room); local.command('play',{},room.entries);
  local.command('next',{entry_id:song.id},room.entries);
  room.entries=[]; local.reconcile(room);
  assert.equal(local.entry,null); assert.equal(local.state.playing,true);
  assert.equal(local.state.started_at,null); assert.equal(local.position(),0);
  const pending={...song,id:'new-song',status:'queued'};
  room.entries.push(pending); local.reconcile(room); other.reconcile(room);
  assert.equal(local.entry.id,pending.id); assert.equal(local.state.started_at,null);
  room.entries[0]={...pending,status:'completed'};
  local.reconcile(room); other.reconcile(room);
  assert.equal(local.state.playing,true); assert.equal(other.state.playing,false);
  local.command('next',{entry_id:pending.id},room.entries);
  room.entries=[]; local.reconcile(room); local.command('pause',{},room.entries);
  room.entries.push({...pending,id:'after-pause',status:'completed'}); local.reconcile(room);
  assert.equal(local.state.playing,false);
  assert.equal(new LocalPlayback(local.save()).state.playing,false);
});

test('song changes reset pitch while restart, pause, seek, refresh and other devices preserve it', () => {
  const entries=[{...song,status:'completed'},{...song,id:'two',status:'completed'}];
  const local=new LocalPlayback(), other=new LocalPlayback();
  for (const device of [local,other]) {
    device.reconcile({entries}); device.command('play',{},entries);
    device.command('pitch',{pitch_semitones:3},entries);
  }
  local.command('lead',{level:.65},entries);
  for (const [action,extra] of [['pause',{}],['play',{}],['seek',{position:0}],['ready',{}]]) {
    local.command(action,extra,entries);
    assert.equal(local.state.pitch_semitones,3);
  }
  const restored=new LocalPlayback(local.save()); restored.reconcile({entries});
  assert.equal(restored.state.pitch_semitones,3);
  local.command('next',{entry_id:song.id},entries);
  assert.equal(local.entry.id,'two'); assert.equal(local.state.pitch_semitones,0);
  assert.equal(local.state.levels.lead_vocals,.65);
  local.command('pitch',{pitch_semitones:-2},entries);
  local.command('seek',{position:8},entries);
  local.command('restart',{entry_id:song.id},entries);
  assert.equal(local.state.pitch_semitones,-2); assert.equal(local.state.position,8);
  local.command('restart',{},entries);
  assert.equal(local.state.pitch_semitones,-2); assert.equal(local.state.position,0);
  assert.equal(local.state.levels.lead_vocals,.65);
  assert.equal(local.state.started_at,null); assert.equal(local.state.playing,true);
  local.command('pitch',{pitch_semitones:2},entries);
  local.command('next',{entry_id:'two'},[...entries,{...song,id:'three',status:'completed'}]);
  assert.equal(local.state.pitch_semitones,0);
  local.command('pitch',{pitch_semitones:4},entries);
  local.select({...song,status:'queued'},true);
  local.reconcile({entries:[{...entries[1],id:'new-request'}]});
  assert.equal(local.entry.id,'new-request'); assert.equal(local.state.pitch_semitones,0);
  other.reconcile({entries}); assert.equal(other.state.pitch_semitones,3);
});

for (const playing of [false,true]) {
  test(`restart keeps sound settings and waits for readiness while ${playing ? 'playing' : 'paused'}`, async () => {
    const entries=[{...song,status:'completed'}], p=setup();
    const local=new LocalPlayback({entry:entries[0],position:8,playing,
      levels:{lead_vocals:.35},pitch_semitones:3});
    p.pitchFactory=async()=>({input:{},latency:0,setPitch(){},start(){},stop(){}});
    try {
      await p.unlock(); await p.load(local.entry,8);
      if (playing) local.command('ready',{},entries);
      await p.apply(local.reconcile({entries}),0);
      for (const muted of [false,true]) {
        local.command('seek',{position:8},entries);
        if (muted) local.command('lead',{level:leadLevel(local.state)},entries);
        local.command('restart',{entry_id:entries[0].id},entries);
        await p.apply(local.reconcile({entries}),0);
        assert.equal(local.state.position,0); assert.equal(local.state.started_at,null);
        assert.equal(local.state.playing,playing); assert.equal(p.anchor,null);
        assert.equal(local.state.pitch_semitones,3); assert.equal(p.pitch,3);
        assert.deepEqual(p.gains.map(g=>g.gain.value),[1,1,muted ? 0 : .35]);
        assert.equal(local.state.lead_restore,.35);
        await p.load(local.entry,0);
        if (playing) local.command('ready',{},entries);
        await p.apply(local.reconcile({entries}),0);
        assert.equal(p.pitch,3); assert.equal(p.gains[2].gain.value,muted ? 0 : .35);
        assert.equal(p.anchor!==null,playing);
        const restored=new LocalPlayback(JSON.parse(JSON.stringify(local.save())));
        restored.reconcile({entries});
        assert.equal(restored.state.pitch_semitones,3);
        assert.equal(restored.state.levels.lead_vocals,muted ? 0 : .35);
        assert.equal(restored.state.lead_restore,.35);
      }
    } finally {p.dispose();}
  });
}

test('lead percentage preserves the mix and playback through adjustment, refresh and song changes', async () => {
  const entries=[{...song,status:'completed'}];
  const local=new LocalPlayback({levels:{instrumental:0,backing_vocals:.2,lead_vocals:.4}}), p=setup();
  local.reconcile({entries}); await p.unlock(); await p.load(local.entry);
  local.command('play',{},entries); local.command('ready',{},entries);
  await p.apply(local.reconcile({entries}),0);
  const sources=[...p.sources], position=p.video.currentTime;
  assert.equal(p.master.gain.value,1);
  assert.deepEqual(p.gains.map(g=>g.gain.value),[1,1,.4]);
  for (const level of [0,.25,.73,1]) {
    local.command('lead',{level},entries); await p.apply(local.reconcile({entries}),0);
    assert.deepEqual(p.gains.map(g=>g.gain.value),[1,1,level]);
    assert.equal(p.master.gain.value,1);
    assert.deepEqual(p.sources,sources); assert.equal(p.video.currentTime,position);
    assert.deepEqual(new LocalPlayback(local.save()).state.levels,local.state.levels);
  }
  for (const [level, expected] of [[-.1,0],[2,1],[.35,.35],[NaN,.35],[undefined,.35]]) {
    local.command('lead',{level},entries);
    assert.equal(local.state.levels.lead_vocals,expected);
  }
  local.command('lead',{level:leadLevel(local.state)},entries); await p.apply(local.reconcile({entries}),0);
  assert.equal(local.state.levels.lead_vocals,0);
  assert.deepEqual(p.gains.map(g=>g.gain.value),[1,1,0]);
  assert.deepEqual(p.sources,sources); // Muting never reloads or restarts the song.
  const restored=new LocalPlayback(JSON.parse(JSON.stringify(local.save())));
  restored.command('lead',{level:leadLevel(restored.state)},entries);
  assert.equal(restored.state.levels.lead_vocals,.35);
  assert.equal(local.state.levels.lead_vocals,0);
  local.command('next',{entry_id:'one'},[...entries,{...song,id:'two',status:'completed'}]);
  local.command('lead',{level:leadLevel(local.state)},entries);
  assert.equal(local.state.levels.lead_vocals,.35); // Song changes retain the restore level.
  local.command('lead',{level:0},entries); local.command('lead',{level:.05},entries);
  local.command('lead',{level:leadLevel(local.state)},entries); local.command('lead',{level:leadLevel(local.state)},entries);
  assert.equal(local.state.levels.lead_vocals,.05); // +/- replaces the remembered nonzero level.
  local.command('lead',{level:.35},entries);
  assert.deepEqual(local.state.levels,{instrumental:1,backing_vocals:1,lead_vocals:.35});
  assert.equal(new LocalPlayback(local.save()).state.levels.lead_vocals,.35);
  const initial=new LocalPlayback(); initial.command('lead',{level:leadLevel(initial.state)},[]);
  assert.equal(initial.state.levels.lead_vocals,1); // No previous nonzero setting yet.
  p.clear();
});

test('skip intro lands at the baked count-in and seeks all stems without resetting sound controls', async t => {
  const entry={...song,status:'completed',artifacts:{...song.artifacts,mv:'video.mp4?v=first'}};
  const opening={line:0,unit:0,start:12.25,onset:16.25,dots:3,step_seconds:1,settle_seconds:1};
  const job={status:'completed',result:{artifacts:{mv:{sha256:'first'}},quality:{countdown_events:[opening]}}};
  let requests=0;
  t.mock.method(globalThis,'fetch',async url=>{
    if (url==='/v1/jobs/one') {requests++;return {ok:true,json:async()=>job};}
    return fetchAudio(url);
  });
  let now=100; t.mock.method(Date,'now',()=>now*1000);
  const p=setup(), local=new LocalPlayback();
  p.pitchFactory=async()=>({input:{},latency:0,setPitch(){},start(){},stop(){}});
  try {
    local.reconcile({entries:[entry]}); local.command('play',{},[entry]);
    local.command('lead',{level:.35},[entry]); local.command('pitch',{pitch_semitones:2},[entry]);
    await p.unlock(); await p.load(entry);
    local.command('ready',{},[entry]);
    await p.apply({...local.state,current_id:entry.id},0);
    assert.equal(p.introSkipTarget(0),12.25);
    assert.equal(p.introSkipTarget(7.25),12.25);
    assert.equal(p.introSkipTarget(12.24),12.25); // Stay available until the count-in starts.
    for (const position of [-1,12.25,16.25,19,NaN]) assert.equal(p.introSkipTarget(position),null);
    p.context.currentTime=p.anchor+10;
    const oldSources=[...p.sources], target=p.introSkipTarget();
    p.context.currentTime=p.anchor+13;
    assert.ok(local.position()<target); // The display tick has not caught up.
    assert.equal(p.introSkipTarget(),null);
    local.command('seek',{entry_id:entry.id,position:target},[entry]);
    await p.apply({...local.state,current_id:entry.id},0);
    assert.ok(oldSources.every(source=>source.stopped));
    now+=2;
    assert.equal(local.position(),12.25); // Loading the target consumes no count-in time.
    await p.load(entry,target); local.command('ready',{},[entry]);
    await p.apply({...local.state,current_id:entry.id},0);
    assert.equal(p.video.currentTime,target);
    assert.ok(p.sources.every(source=>source.started[1]===target));
    assert.equal(local.state.levels.lead_vocals,.35); assert.equal(local.state.pitch_semitones,2);
    assert.equal(p.introSkipTarget(target),null); assert.equal(requests,1);
    local.command('seek',{entry_id:'old song',position:0},[entry]);
    assert.equal(local.position(),target);
  } finally {p.dispose();}
});

test('skip intro remains available for a verified MV after a failed or cancelled refresh', async t => {
  const entry={...song,status:'completed',artifacts:{...song.artifacts,mv:'video.mp4?v=kept'}};
  const opening={line:0,unit:0,start:12.25,onset:16.25};
  let job;
  t.mock.method(globalThis,'fetch',async url=>url==='/v1/jobs/one'
    ? {ok:true,json:async()=>job} : fetchAudio(url));
  for (const [status,playable,sha256,target] of [
    ['failed',true,'kept',12.25], ['cancelled',true,'kept',12.25],
    ['failed',true,'other',null], ['failed',false,'kept',null],
    ['completed',false,'kept',null], ['failed',undefined,'kept',null],
  ]) {
    job={status,playable,result:{artifacts:{mv:{sha256}},quality:{countdown_events:[opening]}}};
    const p=setup();
    try {
      await p.load(entry); await settled();
      assert.equal(p.introSkipTarget(0),target,JSON.stringify({status,playable,sha256}));
      assert.equal(p.introSkipTarget(12.25),null);
    } finally {p.dispose();}
  }
});

test('intro metadata never blocks playback or leaks from an older song or video revision', async t => {
  const pending=[];
  t.mock.method(globalThis,'fetch',url=>url==='/v1/jobs/one'
    ? new Promise(resolve=>pending.push(resolve)) : fetchAudio(url));
  const entry={...song,artifacts:{...song.artifacts,mv:'video.mp4?v=first'}};
  const job={status:'completed',result:{artifacts:{mv:{sha256:'first'}},
    quality:{countdown_events:[{line:0,unit:0,start:12,onset:16}]}}};
  const p=setup();
  try {
    await p.load(entry); assert.equal(p.ready,true); assert.equal(p.introSkipTarget(0),null);
    await p.load({...entry,artifacts:{...entry.artifacts,mv:'video.mp4?v=repaired'}});
    pending.shift()({ok:true,json:async()=>job}); await settled();
    assert.equal(p.introSkipTarget(0),null);
    pending.shift()({ok:true,json:async()=>job}); await settled();
    assert.equal(p.introSkipTarget(0),null); // Metadata for the wrong video version.
    await p.load(entry); p.clear();
    pending.shift()({ok:true,json:async()=>job}); await settled();
    assert.equal(p.introSkipTarget(0),null);
    await p.load(entry);
    pending.shift()({ok:false}); await settled();
    assert.equal(p.ready,true); assert.equal(p.introSkipTarget(0),null);
  } finally {p.dispose();}
});

test('missing, short or invalid opening cues never skip lyrics or a later instrumental break', async t => {
  let opening;
  t.mock.method(globalThis,'fetch',async url=>url==='/v1/jobs/one'
    ? {ok:true,json:async()=>({status:'completed',result:{artifacts:{mv:{sha256:'first'}},quality:{countdown_events:opening ? [opening] : []}}})}
    : fetchAudio(url));
  for (const cue of [null,{line:0,unit:0,start:-3,onset:1},{line:0,unit:0,start:4.9,onset:8.9},
    {line:3,unit:0,start:12,onset:16},{line:0,unit:1,start:12,onset:16},
    {line:0,unit:0,start:12,onset:24},{line:0,unit:0,start:'12',onset:16}]) {
    opening=cue; const p=setup();
    try {
      await p.load({...song,artifacts:{...song.artifacts,mv:'video.mp4?v=first'}});
      assert.equal(p.introSkipTarget(0),null); assert.equal(p.ready,true);
    } finally {p.dispose();}
  }
});

test('local readiness, count-in and stale buffering never start or rewind the wrong clock', t => {
  let now=100; t.mock.method(Date,'now',()=>now*1000);
  const room={entries:[{...song,status:'completed',opening_countdown:{start:-3}}]};
  const p=new LocalPlayback(); p.reconcile(room); p.command('play',{},room.entries);
  now+=2; assert.equal(p.position(),0); assert.equal(p.state.started_at,null);
  p.command('ready',{},room.entries); assert.equal(p.state.started_at,105);
  now=104; output(p,-1); assert.equal(p.position(),0); assert.equal(p.playedAt,null);
  now=109; output(p,4); assert.equal(p.position(),4);
  p.command('buffering',{entry_id:'one',position:3.5,playback_started_at:105},room.entries);
  now=112; assert.equal(p.position(),3.5); assert.equal(p.state.started_at,null);
  p.command('ready',{},room.entries); assert.equal(p.state.started_at,112);
  p.observe('one',105,12); p.observe('another',112,10);
  p.command('buffering',{entry_id:'one',position:1,playback_started_at:105},room.entries);
  assert.equal(p.state.started_at,112); assert.equal(p.position(),3.5);
});

test('preparing playback loads its first frame before starting the clock', async () => {
  const p=setup(); p.video.preload='metadata';
  p.video.load=function () {
    this.readyState=1;
    if (this.preload === 'auto') queueMicrotask(() => {
      this.readyState=3; this.dispatchEvent(new Event('canplay'));
    });
  };
  let loaded=false;
  const pending=p.load(song).then(()=>{loaded=true;});
  try {
    await new Promise(resolve=>setImmediate(resolve));
    assert.equal(loaded,true);
    assert.equal(p.video.paused,true);
    assert.equal(p.sources.length,0);
  } finally { p.clear(); await pending; }
});

test('media loading does not wait for an audio processor that needs a user gesture', async () => {
  const p=setup(); p.ensureContext(); p.context.state='suspended';
  let activateProcessor;
  const processor=new Promise(resolve=>{activateProcessor=resolve;});
  p.pitchFactory=()=>processor;
  p.context.resume=async()=>{p.context.state='running';};
  let loaded=false;
  const pending=p.load(song).then(()=>{loaded=true;});
  try {
    await new Promise(resolve=>setImmediate(resolve));
    assert.equal(loaded,true);
    await p.apply(state,clockOffset());
    assert.equal(p.sources.length,0);
    let unlocked=false;
    const unlocking=p.unlock().then(()=>{unlocked=true;});
    await new Promise(resolve=>setImmediate(resolve));
    assert.equal(unlocked,false);
    activateProcessor({input:{},setPitch(){},stop(){},start(){}});
    await unlocking; await p.apply(state,clockOffset());
    assert.equal(p.sources.length,3);
  } finally { activateProcessor({input:{},setPitch(){},stop(){},start(){}}); await pending; p.clear(); }
});

test('music playback selects the media audio session and requires a running audio context', async () => {
  const session={type:'auto'}, p=setup();
  Object.defineProperty(navigator,'audioSession',{configurable:true,value:session});
  try {
    p.ensureContext(); p.context.state='suspended';
    p.context.resume=async()=>{if (session.type==='playback') p.context.state='running';};
    await p.unlock(); await p.load(song); await p.apply(state,clockOffset());
    assert.equal(p.sources.length,3);
    p.stop(); p.unlocked=false; p.context.state='interrupted'; p.context.resume=async()=>{};
    await assert.rejects(p.unlock(),/声音尚未启动/);
    assert.equal(p.unlocked,false);
    await p.apply(state,clockOffset()); assert.equal(p.sources.length,0);
  } finally { delete navigator.audioSession; p.clear(); }
});

test('transient audio interruptions freeze playback without revoking permission or starting the clock early', async t => {
  t.mock.timers.enable({apis:['Date'],now:100000});
  const p=setup(), waiting=[], errors=[], local=new LocalPlayback();
  const entry={...song,status:'completed'}, room={entries:[entry]};
  local.select(entry,true); local.command('ready',{},room.entries);
  p.onBuffering=(position,startedAt)=>{
    waiting.push(position);
    local.command('buffering',{position,playback_started_at:startedAt},room.entries);
  };
  p.onError=error=>errors.push(error.message);
  try {
    await p.unlock(); await p.load(entry); await p.apply(local.reconcile(room),0);
    let attempts=0;
    // Some browsers fulfill resume() while the external interruption persists.
    p.context.resume=async()=>{attempts++;};
    for (const [index, interrupted] of ['interrupted','suspended','interrupted'].entries()) {
      const position=4+index;
      p.context.currentTime=p.anchor+position;
      const sources=[...p.sources];
      p.context.state=interrupted; p.context.onstatechange();
      assert.equal(p.anchor,null); assert.equal(p.video.paused,true); assert.equal(p.unlocked,true);
      assert.ok(sources.every(s=>s.stopped)); assert.equal(local.state.started_at,null);
      const ready=p.resumeAudio();
      assert.equal(p.resumeAudio(),ready);
      let resumed=false; ready.then(()=>{resumed=true;});
      await new Promise(resolve=>setImmediate(resolve));
      t.mock.timers.tick(3000);
      assert.equal(resumed,false); assert.equal(attempts,index+1);
      assert.equal(local.position(),position); assert.equal(p.sources.length,0);
      p.context.onstatechange(); assert.equal(waiting.length,index+1);
      p.context.state='running'; p.context.dispatchEvent(new Event('statechange'));
      await ready;
      local.command('ready',{},room.entries);
      await p.apply(local.reconcile(room),0);
      assert.equal(p.sources.length,3); assert.equal(p.sources[0].started[1],position);
      p.context.currentTime=p.audibleWhen; p.tick();
      assert.equal(p.video.paused,false);
    }
    assert.deepEqual(errors,[]);
  } finally { p.clear(); }
});

test('late audio recovery cannot undo pause, seek, song replacement, or disposal', async () => {
  for (const action of ['pause','seek','replace','dispose']) {
    const p=setup();
    try {
      await p.unlock(); await p.load(song);
      p.context.state='interrupted';
      const stale=p.apply(state,clockOffset());
      await new Promise(resolve=>setImmediate(resolve));
      assert.equal(p.sources.length,0);
      if (action==='pause') await p.apply({...state,playing:false,started_at:null,position:5},clockOffset());
      if (action==='replace') await p.load({...song,id:'two',job_id:'two'});
      if (action==='dispose') p.dispose();
      let current;
      if (action==='seek') current=p.apply({...state,position:12},clockOffset());
      p.context.state=action==='dispose'?'closed':'running';
      if (action==='pause') {
        // The display must update the remote even though playback has no timer now.
        let reported;
        p.onSoundChange=()=>{reported=p.context.state;};
        p.context.onstatechange();
        assert.equal(reported,'running');
      }
      p.context.dispatchEvent(new Event('statechange'));
      await stale; await current;
      if (action==='seek') {
        assert.equal(p.sources.length,3); assert.equal(p.sources[0].started[1],12);
      } else {
        assert.equal(p.sources.length,0,action); assert.equal(p.anchor,null,action);
      }
    } finally { p.clear(); }
  }
});

test('a genuine audio resume rejection remains retryable with a new play gesture', async () => {
  const p=setup(), errors=[];
  p.onError=error=>errors.push(error.message);
  try {
    await p.unlock(); await p.load(song);
    p.context.state='suspended';
    p.context.resume=async()=>{throw new DOMException('User gesture required','NotAllowedError');};
    await p.apply(state,clockOffset());
    assert.equal(p.unlocked,false); assert.equal(p.sources.length,0);
    assert.deepEqual(errors,['User gesture required']);
    p.context.resume=async()=>{p.context.state='running';};
    await p.unlock(); await p.apply(state,clockOffset());
    assert.equal(p.sources.length,3);
  } finally {p.clear();}
});

test('a fresh play gesture can release an automatic resume that is still waiting', async () => {
  const p=setup();
  try {
    await p.unlock(); await p.load(song);
    p.context.state='suspended';
    const ready=p.resumeAudio();
    await new Promise(resolve=>setImmediate(resolve));
    let resumed=false; ready.then(()=>{resumed=true;});
    let gestures=0;
    p.context.resume=async()=>{
      gestures++; p.context.state='running'; p.context.dispatchEvent(new Event('statechange'));
    };
    await p.unlock();
    assert.equal(gestures,1); await ready; assert.equal(resumed,true);
    await p.apply(state,clockOffset()); assert.equal(p.sources.length,3);
  } finally {p.clear();}
});

test('decoded audio cannot start the clock before the video is ready', async () => {
  const p=setup(); await p.unlock(); p.video.readyState=0;
  let loaded=false;
  const pending=p.load(song).then(()=>{loaded=true;});
  await new Promise(resolve=>setImmediate(resolve));
  await p.apply(state,clockOffset());
  assert.equal(loaded,false); assert.equal(p.sources.length,0); assert.equal(p.ready,false);
  p.video.readyState=1; p.video.dispatchEvent(new Event('loadeddata'));
  await new Promise(resolve=>setImmediate(resolve)); assert.equal(loaded,false);
  p.video.readyState=3; p.video.dispatchEvent(new Event('canplay'));
  await pending; await p.apply(state,clockOffset()); assert.equal(p.sources.length,3);
  p.clear();
});

test('a failed or superseded video never releases stale audio', async () => {
  const p=setup(); await p.unlock(); p.video.readyState=0;
  const failed=p.load(song);
  p.video.dispatchEvent(new Event('error'));
  await assert.rejects(failed,/视频加载失败/); assert.equal(p.ready,false);
  const old=p.load(song);
  const current=p.load({...song,id:'two'});
  await old; assert.equal(p.ready,false);
  p.video.readyState=3; p.video.dispatchEvent(new Event('canplay'));
  await current; assert.equal(p.entry.id,'two');
  p.clear();
});

test('native video startup must resolve before scheduling any audio; stale startup cannot restart a song', async () => {
  const p=setup(), ticks=[];
  p.onTick=value=>ticks.push(value);
  await p.unlock(); await p.load(song);
  const play=p.video.play.bind(p.video);
  let release;
  p.video.play=()=>new Promise(resolve=>{release=()=>{play();resolve();};});
  const starting=p.apply(state,clockOffset());
  await settled();
  p.context.currentTime+=3; frame();
  assert.equal(p.sources.length,0); assert.equal(ticks.at(-1),3);
  release(); await starting;
  assert.equal(p.sources.length,3);
  assert.ok(p.sources.every(source=>source.started[1]===3));
  assert.equal(p.video.paused,true); // Hold until the shared audible start.
  const stale=p.apply({...state,position:8},clockOffset());
  await settled();
  p.stop();
  await p.load({...song,id:'two',job_id:'two'});
  release(); await stale;
  assert.equal(p.sources.length,0); assert.equal(p.entry.id,'two');
  assert.equal(p.video.paused,true);
  p.clear();
});

test('a slow seek wakes the muted decoder once and still waits for the requested frame', async t => {
  const p=setup(); await p.unlock(); await p.load(song);
  t.mock.timers.enable({apis:['setTimeout']});
  const play=t.mock.method(p.video,'play');
  let position=0, seeks=0, finished=false;
  Object.defineProperty(p.video,'currentTime',{configurable:true,get:()=>position,
    set:value=>{position=value;seeks++;p.video.seeking=true;}});
  const loading=p.load(song,12).then(()=>{finished=true;});
  await settled();
  p.video.readyState=1;
  t.mock.timers.tick(2000);
  p.video.readyState=4;
  for (let i=0;i<5;i++) p.video.dispatchEvent(new Event('canplay'));
  assert.equal(play.mock.callCount(),0);
  t.mock.timers.tick(2000);
  p.video.dispatchEvent(new Event('canplay'));
  t.mock.timers.tick(2000);
  await settled();
  assert.equal(play.mock.callCount(),1); assert.equal(p.video.paused,true);
  assert.equal(seeks,1); assert.equal(finished,false); assert.equal(p.sources.length,0);
  p.video.seeking=false; p.video.dispatchEvent(new Event('seeked'));
  await loading; await p.apply({...state,position:12},clockOffset());
  assert.equal(seeks,1); assert.equal(p.sources.length,3);
  assert.ok(p.sources.every(source=>source.started[1]===12));
  p.stop();
  const cancelled=p.load(song,4);
  await settled(); p.clear();
  const calls=play.mock.callCount();
  t.mock.timers.tick(2000);
  await cancelled;
  assert.equal(play.mock.callCount(),calls);
  assert.equal(p.sources.length,0);
});

test('video startup rejection or timeout freezes the room and exposes a retryable error', async t => {
  for (const failure of ['rejected','timeout']) {
    const p=setup(), waiting=[], errors=[];
    p.onBuffering=(...args)=>waiting.push(args); p.onError=error=>errors.push(error.message);
    await p.unlock(); await p.load(song);
    if (failure==='timeout') t.mock.timers.enable({apis:['setTimeout']});
    p.video.play=()=>failure==='timeout' ? new Promise(()=>{}) : Promise.reject(new Error('blocked'));
    const starting=p.apply(state,clockOffset());
    await settled();
    if (failure==='timeout') t.mock.timers.tick(15000);
    await starting;
    assert.equal(p.sources.length,0); assert.equal(p.anchor,null); assert.equal(p.unlocked,true);
    assert.deepEqual(waiting,[]); assert.equal(errors.length,1);
    t.mock.timers.reset(); p.clear();
  }
});

test('readiness priming is shared across state updates and reused when the room starts', async () => {
  const p=setup(); await p.unlock(); await p.load(song);
  const play=p.video.play.bind(p.video); let calls=0, release;
  p.video.play=()=>{calls++;return new Promise(resolve=>{release=()=>{play();resolve();};});};
  const first=p.prepareVideo(3), repeated=p.prepareVideo(3);
  assert.equal(first,repeated);
  await settled(); assert.equal(calls,1); assert.equal(p.sources.length,0);
  release(); await first;
  await p.apply(state,clockOffset());
  assert.equal(calls,1); assert.equal(p.sources.length,3); assert.equal(p.video.paused,true);
  p.clear();
});

test('a late audio start cannot play after a tab handoff, even before the storage event arrives', async () => {
  const tab=browserTabs(), owner=tab('owner'), peer=tab('peer');
  await owner.acquire(); owner.write({playing:true});
  const session=owner.record.session, p=setup();
  try {
    await p.unlock(); await p.load(song);
    let release;
    p.prepareVideo=()=>new Promise(resolve=>{release=resolve;});
    const pending=p.apply(state,clockOffset(),()=>owner.owns(session));
    await settled();
    owner.suspend({playing:true,position:12}); await peer.acquire();
    release(); await pending;
    assert.equal(p.sources.length,0);
    assert.equal(p.video.paused,true);
    assert.equal(p.outputStart(song,state.started_at),null);
    assert.equal(owner.read().playback.position,12);
  } finally { p.clear(); }
});

test('the remote clock starts after audio preparation and preserves the full count-in', async t => {
  t.mock.timers.enable({apis:['Date'],now:100000});
  const p=setup(), start={...state,position:0,started_at:103};
  let release;
  p.pitchFactory=async()=>({input:{},setPitch(){},stop(){},prepare:()=>new Promise(resolve=>{release=resolve;})});
  try {
    await p.unlock(); await p.load(song);
    p.context.outputLatency=.25;
    const playing=p.apply(start,0);
    await settled();
    p.context.currentTime+=5; t.mock.timers.tick(5000);
    assert.equal(p.outputStart(song,103),null);
    assert.equal(p.position(),0);
    release(); await playing;
    assert.equal(p.outputStart(song,103),null);
    assert.equal(p.position(),-3.25);
    t.mock.timers.tick(4250); p.context.currentTime+=4.25;
    assert.equal(p.outputStart(song,103),108.25);
    assert.equal(p.position(),1);
    assert.equal(p.outputStart(song,104),null);
    p.suspend();
    assert.equal(p.outputStart(song,103),null);
  } finally { p.clear(); }
});

test('stems begin together and changing their levels does not restart or seek', async () => {
  const p=setup();await p.unlock();await p.load(song);await p.apply(state,clockOffset());
  assert.equal(p.sources.length,3);
  assert.deepEqual(p.sources.map(s=>s.started),[p.sources[0].started,p.sources[0].started,p.sources[0].started]);
  assert.deepEqual(p.gains.map(g=>g.gain.value),[1,1,0]);
  const originalSources=[...p.sources], originalPosition=p.video.currentTime;
  await p.apply({...state,levels:{...state.levels,backing_vocals:0}},clockOffset());
  assert.deepEqual(p.sources,originalSources);assert.equal(p.video.currentTime,originalPosition);
  assert.deepEqual(p.gains.map(g=>g.gain.value),[1,0,0]);
  await p.apply({...state,levels:{...state.levels,lead_vocals:1}},clockOffset());
  assert.deepEqual(p.gains.map(g=>g.gain.value),[1,1,1]);assert.deepEqual(p.sources,originalSources);
  await p.apply({...state,levels:{instrumental:.8,backing_vocals:.35,lead_vocals:.2}},clockOffset());
  assert.deepEqual(p.gains.map(g=>g.gain.value),[.8,.35,.2]);
  assert.deepEqual(p.sources,originalSources);assert.equal(p.video.currentTime,originalPosition);
  assert.equal(p.master.gain.value,1);
  p.setLevels({backing_vocals:0});
  assert.deepEqual(p.gains.map(g=>g.gain.value),[.8,0,.2]);
  await p.apply({...state,levels:{instrumental:0,backing_vocals:0,lead_vocals:0}},clockOffset());
  assert.ok(p.gains.every(g=>g.gain.value===0));assert.deepEqual(p.sources,originalSources);
  // A late ready callback must still start on the requested sample.
  await p.apply({...state,started_at:98},clockOffset());
  assert.equal(p.video.currentTime,3);
  assert.ok(p.sources.every(s=>s.started[1]===3));
  p.clear();
});

test('opening pre-roll holds video and all stems on a future shared start; pause and seek cancel it', async () => {
  const p=setup(), ticks=[];
  p.onTick=value=>ticks.push(value);
  p.pitchFactory=async()=>({input:{},latency:.12,setPitch(){},start(){},stop(){}});
  await p.unlock(); await p.load(song);
  const start={...state,position:0,started_at:103.369};
  await p.apply(start,clockOffset());
  const sources=[...p.sources], audible=p.audibleWhen;
  assert.ok(Math.abs(audible-13.369)<.01);
  assert.ok(sources.every(s=>Math.abs(s.started[0]+.12-audible)<1e-9 && s.started[1]===0));
  frame(); assert.equal(p.video.paused,true); assert.ok(ticks.at(-1)<-3.3);
  await p.apply({...start,levels:{lead_vocals:.5}},clockOffset());
  assert.deepEqual(p.sources,sources); assert.equal(p.audibleWhen,audible);
  p.context.currentTime=audible-.01; frame(); assert.equal(p.video.paused,true);
  p.context.currentTime=audible; frame(); assert.equal(p.video.paused,false);
  assert.ok(Math.abs(ticks.at(-1))<1e-9); assert.equal(p.video.currentTime,0);
  await p.apply({...start,started_at:107.},clockOffset());
  const waiting=[...p.sources]; frame(); assert.equal(p.video.paused,true);
  await p.apply({...start,playing:false,started_at:null},clockOffset());
  assert.ok(waiting.every(s=>s.stopped)); assert.equal(p.anchor,null); assert.equal(ticks.at(-1),0);
  await p.apply({...state,position:5},clockOffset());
  assert.ok(p.sources.every(s=>Math.abs(s.started[1]-5)<.01));
  await p.load({...song,id:'two'});
  assert.equal(p.anchor,null); assert.equal(p.video.paused,true);
  p.clear();
});

test('seek and pause stop all previous sources; end notification fires once', async () => {
  const ended=[];const p=setup(id=>ended.push(id));await p.unlock();await p.load(song);
  await p.apply(state,clockOffset());const previous=[...p.sources];
  await p.apply({...state,position:12},clockOffset());
  assert.ok(previous.every(s=>s.stopped));assert.ok(p.sources.every(s=>Math.abs(s.started[1]-12)<.01));
  const seeked=[...p.sources];await p.apply({...state,playing:false,started_at:null,position:14},clockOffset());
  assert.ok(seeked.every(s=>s.stopped));assert.equal(p.sources.length,0);assert.equal(p.video.currentTime,14);
  p.video.seeking=true;
  await p.apply({...state,playing:false,started_at:null,position:15},clockOffset());
  assert.equal(p.video.currentTime,15); // A new explicit seek supersedes the old request.
  p.video.seeking=false;
  await p.apply({...state,position:19},clockOffset());p.context.currentTime+=2;
  frame();frame();assert.deepEqual(ended,['one']);assert.equal(p.sources.length,0);
});

test('an idle mobile audio context resumes between songs without a second play gesture', async () => {
  const ended = [], p = setup(id => ended.push(id));
  try {
    await p.unlock(); await p.load(song);
    await p.apply({...state,position:19},clockOffset());
    p.context.currentTime += 2; frame();
    assert.deepEqual(ended,['one']); assert.equal(p.unlocked,true);
    p.context.state = 'suspended'; p.context.onstatechange();
    let resumed = 0;
    p.context.resume = async () => {resumed++; p.context.state='running';};
    const next = {...song,id:'two',job_id:'two'};
    await p.load(next);
    await p.apply({...state,current_id:'two',position:0},clockOffset());
    assert.equal(resumed,1); assert.equal(p.unlocked,true);
    assert.notEqual(p.anchor,null); assert.equal(p.sources.length,3);
    p.context.currentTime += 1; frame();
    assert.equal(p.video.paused,false);
    await p.apply({...state,current_id:'two',playing:false,started_at:null},clockOffset());
    assert.equal(p.anchor,null); assert.equal(p.sources.length,0);
    assert.equal(resumed,1);
  } finally {p.clear();}
});

test('a late download from the previous selection cannot replace current audio', async () => {
  const p=setup();await p.unlock();
  const originalFetch=globalThis.fetch;const pending=[];
  globalThis.fetch=url=>new Promise(resolve=>pending.push(()=>resolve({ok:true,json:async()=>metadata,arrayBuffer:async()=>url})));
  const oldLoad=p.load(song);
  globalThis.fetch=originalFetch;
  await p.load({...song,id:'two',job_id:'two'});
  pending.forEach(resolve=>resolve());await oldLoad;
  assert.equal(p.entry.id,'two');assert.equal(p.stream.at(0)[2].tag,'/v1/jobs/two/playback/lead_vocals/0?sample_rate=48000');
  p.clear();assert.equal(p.entry,null);assert.equal(p.ready,false);
});

test('a repaired asset reloads the same song; metadata updates keep the current media', async () => {
  const p=setup(); await p.unlock(); await p.load(song); await p.apply(state,clockOffset());
  try {
    const initialStream=p.stream, initialSources=[...p.sources];
    const renamed={...song,title:'Updated title',artifacts:{...song.artifacts,poster:'new-cover.jpg'}};
    assert.equal(p.matches(renamed),true);
    await p.load(renamed,3);
    assert.equal(p.stream,initialStream); assert.deepEqual(p.sources,initialSources);
    for (const artifact of ['mv','lead_vocals']) {
      const repaired={...p.entry,artifacts:{...p.entry.artifacts,[artifact]:`${artifact}?v=repaired`}};
      const previous=p.stream, playing=[...p.sources];
      assert.equal(p.matches(repaired),false);
      await p.load(repaired,3);
      assert.ok(previous.signal.aborted); assert.notEqual(p.stream,previous);
      assert.ok(playing.every(source=>source.stopped));
      assert.equal(p.video.src,repaired.artifacts.mv);
      assert.equal(p.matches(repaired),true);
      await p.apply({...state,playing:false,started_at:null},clockOffset());
      assert.equal(p.video.currentTime,3); assert.equal(p.video.paused,true);
      await p.apply(state,clockOffset());
      assert.deepEqual(p.gains.map(g=>g.gain.value),[1,1,0]);
    }
  } finally { p.clear(); }
});

test('manifest and every stem window load the room version, including after a gain-only update', async t => {
  const urls=[];
  t.mock.method(globalThis,'fetch',async url=>{urls.push(new URL(url,'http://localhost'));return fetchAudio(url);});
  const p=setup(); await p.unlock();
  try {
    for (const version of ['first','new-gain']) {
      urls.length=0;
      await p.load({...song,playback_version:version});
      const requested=urls.filter(url=>url.pathname.includes('/playback'));
      assert.equal(requested.length,4);
      assert.ok(requested.every(url=>url.searchParams.get('v')===version && url.searchParams.get('sample_rate')==='48000'));
    }
  } finally { p.clear(); }
});

test('late loading of an old file version cannot replace a repaired version of the same song', async () => {
  const p=setup(), pending=[], originalFetch=globalThis.fetch;
  await p.unlock();
  globalThis.fetch=url=>new Promise(resolve=>pending.push(()=>resolve({ok:true,json:async()=>metadata,arrayBuffer:async()=>url})));
  const old=p.load(song);
  try {
    const stale=p.stream;
    globalThis.fetch=originalFetch;
    const repaired={...song,artifacts:{...song.artifacts,mv:'video.mp4?v=repaired'}};
    await p.load(repaired,3);
    pending.forEach(resolve=>resolve()); await old;
    assert.ok(stale.signal.aborted);
    assert.equal(p.matches(song),false); assert.equal(p.matches(repaired),true);
    assert.equal(p.video.src,repaired.artifacts.mv); assert.equal(p.ready,true);
  } finally { globalThis.fetch=originalFetch; pending.forEach(resolve=>resolve()); p.clear(); }
});

test('live key changes affect the common mix without restarting; video follows audible time', async () => {
  const p=setup(), shifts=[], starts=[];
  p.pitchFactory=async () => ({input:{},latency:.12,setPitch(value){shifts.push(value);},start(when){starts.push(when);},stop(){}});
  await p.unlock();await p.load(song);await p.apply(state,clockOffset());
  const sources=[...p.sources], anchor=p.anchor, initial=p.video.currentTime;
  assert.ok(p.gains.every(g=>g.target===p.pitchChain.input));
  assert.ok(Math.abs(starts[0]-sources[0].started[0]-.12)<1e-9);
  await p.apply({...state,pitch_semitones:3},clockOffset());
  await p.apply({...state,pitch_semitones:-2,levels:{instrumental:.7,backing_vocals:.5,lead_vocals:.3}},clockOffset());
  assert.deepEqual(p.sources,sources);assert.equal(p.anchor,anchor);
  assert.ok(sources.every(s=>s.playbackRate.value===1));
  assert.deepEqual(shifts.slice(-2),[3,-2]);
  frame();assert.equal(p.video.currentTime,initial); // Wait through processing latency.
  p.context.currentTime=starts[0]; frame();
  p.context.currentTime=starts[0]+2;
  frame();assert.ok(Math.abs(p.video.currentTime-initial-2)<1e-6);
  await p.apply({...state,position:8,pitch_semitones:-2},clockOffset());
  assert.ok(sources.every(s=>s.stopped));assert.equal(p.pitch,-2);
  await p.apply({...state,position:8,pitch_semitones:0},clockOffset());
  assert.equal(p.pitch,0);
});

test('video, progress and song end follow device output rather than the ahead-of-time render clock', async t => {
  t.mock.method(performance,'now',()=>100_000);
  for (const timestamp of ['available','starting','unsupported']) {
    const ended=[], ticks=[], p=setup(id=>ended.push(id));
    p.onTick=position=>ticks.push(position);
    p.pitchFactory=async()=>({input:{},latency:.12,setPitch(){},start(){},stop(){}});
    await p.unlock(); await p.load(song);
    p.context.baseLatency=.02; p.context.outputLatency=.16;
    if (timestamp==='available') p.context.getOutputTimestamp=()=>({contextTime:p.context.currentTime-.20,performanceTime:99_980});
    if (timestamp==='starting') p.context.getOutputTimestamp=()=>({contextTime:0,performanceTime:0});
    try {
      await p.apply({...state,position:0},clockOffset());
      const sources=[...p.sources], outputStart=p.audibleWhen;
      p.context.currentTime=outputStart+.1; frame();
      assert.equal(p.video.paused,true,timestamp);
      p.context.currentTime=outputStart+.18; frame();
      assert.equal(p.video.paused,false,timestamp);
      assert.ok(Math.abs(ticks.at(-1))<1e-8,timestamp);
      p.context.currentTime=outputStart+2.18; p.video.currentTime=2; frame();
      assert.equal(p.video.playbackRate,1,timestamp);
      assert.ok(Math.abs(ticks.at(-1)-2)<1e-8,timestamp);
      assert.deepEqual(p.sources,sources);
      p.context.currentTime=outputStart+song.duration; frame();
      assert.deepEqual(ended,[],timestamp);
      p.context.currentTime+=.18; frame(); frame();
      assert.deepEqual(ended,['one'],timestamp);
    } finally { p.clear(); }
  }
});

test('an output timestamp that barely advances cannot hold video behind playing audio', async t => {
  const p=setup(), ticks=[], waiting=[];
  p.onTick=position=>ticks.push(position);
  p.onBuffering=(...args)=>waiting.push(args);
  await p.unlock(); await p.load(song);
  // Actual iPad trace: render time 5.83 -> 19.83 s, timestamp .00983 -> .01015 s.
  p.context.currentTime=5.831111111111111;
  p.context.baseLatency=.0029024943310657597;
  const initial=p.context.currentTime;
  t.mock.method(performance,'now',()=>8089+(p.context.currentTime-initial)*1000);
  p.context.getOutputTimestamp=()=>({
    contextTime:.009834585383662157+(p.context.currentTime-initial)/44100,
    performanceTime:performance.now()-2,
  });
  try {
    await p.apply(state,clockOffset());
    const sources=[...p.sources], start=p.audibleWhen+p.context.baseLatency;
    p.context.currentTime=start; frame();
    assert.equal(p.video.paused,false);
    for (let i=1;i<=840;i++) { p.context.currentTime=start+i/60; frame(); }
    assert.ok(Math.abs(ticks.at(-1)-17)<1e-8);
    assert.ok(Math.abs(p.video.currentTime-17)<1e-8);
    assert.deepEqual(waiting,[]);
    assert.deepEqual(p.sources,sources);
    assert.ok(sources.every(source=>!source.stopped));
  } finally { p.clear(); }
});

test('a brief video readyState drop does not interrupt already scheduled audio', async () => {
  const p=setup(), waiting=[];
  p.onBuffering=(...args)=>waiting.push(args);
  try {
    await p.unlock(); await p.load(song); await p.apply(state,clockOffset());
    p.context.currentTime=p.audibleWhen; frame();
    const sources=[...p.sources];
    p.video.readyState=2;
    for (let i=0;i<15;i++) { p.context.currentTime+=.02; frame(); }
    p.video.readyState=4; p.context.currentTime+=.02; frame();
    assert.deepEqual(waiting,[]);
    assert.notEqual(p.anchor,null);
    assert.ok(sources.every(source=>!source.stopped));
  } finally { p.clear(); }
});

test('a stalled video freezes the shared clock instead of chasing it with seeks', async () => {
  const p=setup(), waiting=[];
  p.onBuffering=(...args)=>waiting.push(args);
  await p.unlock(); await p.load(song); await p.apply(state,clockOffset());
  p.context.currentTime=p.audibleWhen; frame();
  const sources=[...p.sources];
  let seeks=0, videoTime=p.video.currentTime;
  Object.defineProperty(p.video,'currentTime',{configurable:true,get:()=>videoTime,set:value=>{videoTime=value;seeks++;p.video.seeking=true;}});
  p.video.seeking=true;
  for (let i=0;i<120;i++) { p.context.currentTime+=1/60; frame(); }
  assert.equal(seeks,0);
  assert.equal(waiting.length,1); assert.equal(p.anchor,null);
  assert.ok(sources.every(s=>s.stopped));
  const loading=p.load(song,waiting[0][0]);
  await settled(); assert.equal(seeks,1);
  assert.equal(p.sources.length,0);
  p.video.seeking=false; p.video.dispatchEvent(new Event('seeked'));
  await loading;
  await p.apply({...state,position:videoTime,started_at:101},clockOffset());
  assert.equal(p.sources.length,3);
  p.clear();
});

test('only suspicious video clocks request a frame; healthy playback and off-screen clocks need no observer', async () => {
  const p=setup(), waiting=[], callbacks=new Map(); let request=0;
  p.video.requestVideoFrameCallback=callback=>{callbacks.set(++request,callback);return request;};
  p.video.cancelVideoFrameCallback=id=>callbacks.delete(id);
  const present=time=>{const next=callbacks.entries().next().value;if(next){const [id,callback]=next;callbacks.delete(id);callback(0,{mediaTime:time});}};
  p.onBuffering=(...args)=>waiting.push(args);
  try {
    await p.unlock(); await p.load(song); await p.apply(state,clockOffset());
    p.context.currentTime=p.audibleWhen; frame();
    const sources=[...p.sources];
    for(let i=0;i<20;i++) {p.context.currentTime+=.1;frame();}
    assert.equal(request,0);
    // Frames keep advancing, but the media element periodically reports a
    // stale startup timestamp, as seen in the physical iPad trace.
    Object.defineProperty(p.video,'currentTime',{configurable:true,get:()=>.011,set(){}});
    for(let i=0;i<20;i++) {
      p.context.currentTime+=.1;
      frame();
      assert.ok(callbacks.size<=1);
      present(p.outputTime()-p.anchor);
      assert.equal(callbacks.size,0,'a frame sample must not subscribe to the next frame');
    }
    assert.deepEqual(waiting,[]); assert.deepEqual(p.sources,sources);
    assert.ok(sources.every(source=>!source.stopped));
    // Browsing away from the picture may suspend presentation callbacks while
    // the media clock keeps advancing. This must not interrupt the audio.
    Object.defineProperty(p.video,'currentTime',{configurable:true,get:()=>p.outputTime()-p.anchor,set(){}});
    for(let i=0;i<120;i++) {p.context.currentTime+=1/60;frame();}
    assert.deepEqual(waiting,[]); assert.deepEqual(p.sources,sources);
    Object.defineProperty(p.video,'currentTime',{configurable:true,get:()=>.011,set(){}});
    p.context.currentTime+=.3;frame();
    assert.equal(callbacks.size,1);
    // If the native clock recovers before an off-screen callback arrives,
    // cancel that probe instead of reusing its expired deadline later.
    Object.defineProperty(p.video,'currentTime',{configurable:true,get:()=>p.outputTime()-p.anchor,set(){}});
    p.context.currentTime+=.1;frame();
    assert.equal(callbacks.size,0);
    const stalledAt=p.video.currentTime;
    Object.defineProperty(p.video,'currentTime',{configurable:true,get:()=>stalledAt,set(){}});
    for(let i=0;i<16;i++) {p.context.currentTime+=.1;frame();}
    assert.equal(waiting.length,1); assert.equal(p.anchor,null);
    assert.ok(sources.every(source=>source.stopped)); assert.equal(callbacks.size,0);
  } finally {p.clear();}
});

test('video frame callbacks from before a seek or song change cannot replace the current presentation', async () => {
  const p=setup(), callbacks=new Map(); let request=0;
  p.video.requestVideoFrameCallback=callback=>{callbacks.set(++request,callback);return request;};
  p.video.cancelVideoFrameCallback=id=>callbacks.delete(id);
  try {
    await p.unlock(); await p.load(song); await p.apply(state,clockOffset());
    p.context.currentTime=p.audibleWhen; frame();
    p.video.currentTime=.011; frame();
    const stale=callbacks.values().next().value;
    assert.equal(typeof stale,'function');
    await p.apply({...state,position:12},clockOffset());
    p.context.currentTime=p.audibleWhen; frame();
    p.video.currentTime=.011; frame();
    const latest=callbacks.values().next().value;
    assert.equal(typeof latest,'function');
    latest?.(0,{mediaTime:12});
    stale?.(0,{mediaTime:3});
    p.video.currentTime=.011;
    p.context.currentTime=p.audibleWhen; frame();
    assert.notEqual(p.anchor,null); assert.equal(p.video.paused,false);
    await p.load({...song,id:'two',job_id:'two'});
    await p.apply({...state,current_id:'two',position:0},clockOffset());
    latest?.(0,{mediaTime:19});
    p.context.currentTime=p.audibleWhen; frame();
    assert.notEqual(p.anchor,null); assert.equal(p.video.paused,false);
  } finally {p.clear();}
});

test('small video drift leaves native playback uninterrupted; genuine desync still buffers', async () => {
  const p=setup(); await p.unlock(); await p.load(song); await p.apply(state,clockOffset());
  p.context.currentTime=p.audibleWhen; frame();
  const sources=[...p.sources], anchor=p.anchor, waiting=[];
  p.onBuffering=(...args)=>waiting.push(args);
  for(const drift of [.05,-.05,.12,-.12]) {
    p.context.currentTime+=1;
    p.video.currentTime=p.outputTime()-p.anchor-drift;
    const before=p.video.currentTime;
    frame();
    assert.equal(p.video.currentTime,before); assert.equal(p.video.playbackRate,1);
    assert.equal(p.anchor,anchor); assert.deepEqual(p.sources,sources);
  }
  p.video.currentTime=p.outputTime()-p.anchor-1.2; frame();
  assert.equal(waiting.length,1); assert.equal(p.anchor,null);
  assert.ok(sources.every(source=>source.stopped));
  p.clear();
});

test('a WebKit rate-change clock setback cannot cause a repeating video stall', async () => {
  const p=setup(); await p.unlock(); await p.load(song); await p.apply(state,clockOffset());
  p.context.currentTime=p.audibleWhen; frame();
  const sources=[...p.sources];
  // The device trace has ~52 ms stable native skew. A rate change then
  // stalls BOTH presented frames and the video clock by about 250 ms.
  let position=p.video.currentTime-.052, last=p.context.currentTime, rate=1;
  let blockedUntil=last, changes=0;
  const advance=()=>{
    const now=p.context.currentTime;
    if(!p.video.paused) position+=Math.max(0,now-Math.max(last,blockedUntil))*rate;
    last=now;
  };
  Object.defineProperty(p.video,'currentTime',{configurable:true,
    get(){advance();return position;},set(value){advance();position=value;}});
  Object.defineProperty(p.video,'playbackRate',{configurable:true,
    get(){return rate;},set(value){
      advance();
      if(value!==rate){blockedUntil=p.context.currentTime+.25;changes++;}
      rate=value;
    }});
  try {
    let previous=position;
    for(let i=0;i<720;i++) {
      p.context.currentTime+=1/60; frame();
      assert.ok(p.video.currentTime>previous,'buffered video must keep presenting frames');
      assert.ok(Math.abs(p.video.currentTime-(p.outputTime()-p.anchor))<.06);
      previous=p.video.currentTime;
    }
    assert.equal(changes,0);
    assert.ok(sources.every(source=>!source.stopped));
    assert.deepEqual(p.sources,sources);
  } finally {p.clear();}
});

test('an unopened playback tab does not seek through another device\'s playing clock', async () => {
  const p=setup(); await p.load(song);
  let seeks=0, videoTime=0;
  Object.defineProperty(p.video,'currentTime',{get:()=>videoTime,set:value=>{videoTime=value;seeks++;}});
  await p.apply(state,clockOffset());
  for (let i=1;i<=20;i++) await p.apply(state,clockOffset()+i);
  assert.equal(seeks,1); assert.equal(videoTime,state.position); assert.equal(p.sources.length,0);
  await p.apply({...state,position:12},clockOffset()); assert.equal(videoTime,12);
  p.clear();
});

const settled = () => new Promise(resolve => setImmediate(resolve));
function streamingFetch(intercept = () => null) {
  const info = {...metadata, frames:48000*80, chunk_frames:48000*8};
  return async (url, options) => intercept(url.split('?')[0], options) || {
    ok:true, json:async()=>info, arrayBuffer:async()=>url,
  };
}

test('audio lookahead survives a ten-second delayed segment without pausing', async () => {
  let elapsed=0;
  const pending=[], waiting=[];
  globalThis.fetch=streamingFetch(url=>url.endsWith('/lead_vocals/2') ? new Promise(resolve=>{
    pending.push({due:elapsed+10,resolve:()=>resolve({ok:true,arrayBuffer:async()=>url})});
  }) : null);
  const p=setup(); p.onBuffering=(...args)=>waiting.push(args);
  try {
    await p.unlock(); await p.load({...song,duration:80}); await settled();
    await p.apply({...state,position:0},clockOffset());
    const anchor=p.anchor;
    for (elapsed=0;elapsed<32;elapsed+=.25) {
      for (const item of pending.splice(0)) {
        if (item.due<=elapsed) item.resolve(); else pending.push(item);
      }
      await settled();
      p.context.currentTime=anchor+elapsed;
      for (const source of [...p.sources]) if (source.started[0]+source.length<=p.context.currentTime) source.onended();
      frame(); await settled();
      if (p.anchor===null) break;
    }
    assert.deepEqual(waiting,[]);
    assert.notEqual(p.anchor,null);
  } finally { for (const item of pending) item.resolve(); p.clear(); globalThis.fetch=fetchAudio; }
});

test('prefetch prioritizes the current window and bounds concurrent network requests', async () => {
  const pending=[];
  globalThis.fetch=streamingFetch(url=>/\/(instrumental|backing_vocals|lead_vocals)\/\d+$/.test(url) ?
    new Promise(resolve=>pending.push({url,resolve:()=>resolve({ok:true,arrayBuffer:async()=>url})})) : null);
  const p=setup();
  try {
    const loading=p.load({...song,duration:80}); await settled();
    assert.equal(pending.length,3);
    assert.ok(pending.every(item=>item.url.endsWith('/0')));
    for (const item of pending.splice(0)) item.resolve();
    await loading;
    assert.equal(pending.length,3);
    assert.ok(pending.every(item=>item.url.endsWith('/1')));
    for (const item of pending.splice(0)) item.resolve();
    await settled();
    assert.equal(pending.length,3);
    assert.ok(pending.every(item=>item.url.endsWith('/2')));
  } finally { p.clear(); for (const item of pending) item.resolve(); globalThis.fetch=fetchAudio; }
});

test('audio downloads stay near playback and fetched audio is reused on rewind', async () => {
  const requests=[];
  globalThis.fetch=streamingFetch(url=>{requests.push(url);return null;});
  const p=setup();
  try {
    await p.unlock(); await p.load({...song,duration:80}); await settled();
    assert.equal(requests.filter(url=>/\/(instrumental|backing_vocals|lead_vocals)\/\d+$/.test(url)).length,12);
    assert.ok(!requests.includes('/v1/jobs/one/playback/lead_vocals/9'));
    assert.equal(p.sources.length,0);
    await p.apply({...state,position:0},clockOffset());
    assert.equal(p.sources.length,12);
    const first=p.sources.slice(0,3), next=p.sources.slice(3,6);
    assert.ok(first.every(s=>s.length===8 && s.started[1]===0));
    assert.ok(next.every(s=>Math.abs(s.started[0]-first[0].started[0]-8)<1e-9));
    assert.ok(next.every(s=>Math.abs(s.started[1]-256/48000)<1e-9));
    p.context.currentTime=p.audibleWhen; frame();
    for (let position=1;position<79;position++) {
      if (position===8) {
        // A live mix update's UI clock can cross the boundary first.
        p.context.currentTime=p.anchor+7.95;
        await p.load({...song,duration:80},8.1);
        assert.ok(p.hasAudio(7.95));
      }
      p.context.currentTime=p.anchor+position;
      for (const source of [...p.sources]) {
        if (source.started[0]+source.length<=p.context.currentTime) source.onended();
      }
      frame(); await settled();
      assert.notEqual(p.anchor,null);
      assert.ok(p.stream.windows.size<=4);
      assert.ok(p.sources.length<=12);
      assert.ok([...p.stream.windows.keys()].every(i=>i>=Math.floor(position/8)));
    }
    const fetched=requests.length;
    p.stop();
    await p.load({...song,duration:80},0); await settled();
    await p.apply({...state,position:0},clockOffset());
    assert.ok(p.hasAudio(0));
    assert.equal(requests.length,fetched);
    assert.ok(p.stream.windows.size<=4);
  } finally { p.clear(); globalThis.fetch=fetchAudio; }
});

test('pausing cancels media transfers and retry timers; resume reuses completed audio', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  const requests=[], pending=[];
  let attempts=0;
  globalThis.fetch=streamingFetch((url,{signal})=>{
    requests.push(url);
    if (url.endsWith('/lead_vocals/4')) return new Promise((resolve,reject)=>{
      pending.push({signal,resolve});
      signal.addEventListener('abort',()=>reject(new Error('cancelled')),{once:true});
    });
    if (url.endsWith('/backing_vocals/4')) {
      attempts++;
      return {ok:false,status:503,headers:{get:()=> '2'}};
    }
    return null;
  });
  const p=setup();
  try {
    await p.unlock(); await p.load({...song,duration:80}); await settled();
    await p.apply({...state,position:0},clockOffset());
    p.context.currentTime=p.anchor+8; frame(); await settled();
    assert.equal(pending.length,1); assert.equal(attempts,1);
    const previous=p.stream;
    const draws=[], canvas={hidden:true,getContext:()=>({drawImage:(...args)=>draws.push(args)})};
    Object.assign(p.video,{videoWidth:1280,videoHeight:720});
    p.suspend(canvas,8); await settled();
    assert.deepEqual(draws,[[p.video,0,0]]);
    assert.deepEqual([canvas.width,canvas.height,canvas.hidden],[1280,720,false]);
    p.suspend(canvas,8); assert.equal(draws.length,1);
    assert.equal(pending[0].signal.aborted,true);
    assert.equal(p.video.src,undefined); assert.equal(p.video.paused,true);
    assert.equal(p.ready,false); assert.equal(p.anchor,null);
    const count=requests.length;
    t.mock.timers.tick(10000); await settled();
    assert.equal(requests.length,count); assert.equal(attempts,1);
    globalThis.fetch=streamingFetch(url=>{requests.push(url);return null;});
    await p.load({...song,duration:80},8); await settled();
    assert.equal(canvas.hidden,true); assert.equal(p.frame,null);
    await p.apply({...state,position:8},clockOffset());
    assert.notEqual(p.stream,previous); assert.equal(p.ready,true);
    assert.equal(p.video.src,song.artifacts.mv);
    assert.ok(p.sources.length>0);
    assert.ok(requests.slice(count).every(url=>url.endsWith('/4')));
    assert.equal(p.stream.at(8),previous.at(8));
  } finally { p.clear(); globalThis.fetch=fetchAudio; }
});

test('discard a paused frame on seek or song change even when capturing fails', async () => {
  const p=setup(), canvas={hidden:true,getContext:()=>({drawImage(){}})};
  try {
    await p.unlock(); await p.load(song,3);
    Object.assign(p.video,{videoWidth:640,videoHeight:360});
    p.suspend(canvas,3); assert.equal(canvas.hidden,false);
    p.suspend(canvas,7); assert.equal(canvas.hidden,true); assert.equal(p.frame,null);
    await p.load(song,7);
    canvas.getContext=()=>{throw new Error('capture failed');};
    p.suspend(canvas,7); assert.equal(p.video.src,undefined); assert.equal(p.abort.signal.aborted,true);
    canvas.getContext=()=>({drawImage(){}});
    await p.load(song,7); p.suspend(canvas,7);
    await p.load({...song,id:'two',job_id:'two'},0);
    assert.equal(canvas.hidden,true); assert.equal(p.frame,null);
  } finally {p.clear();}
});

test('failed audio loading releases the native video transfer too', async () => {
  const p=setup();
  globalThis.fetch=async()=>{throw new Error('Audio metadata failed');};
  try {
    await assert.rejects(p.load(song), /Audio metadata failed/);
    assert.equal(p.abort.signal.aborted,true);
    assert.equal(p.video.src,undefined);
    assert.equal(p.ready,false);
    p.clear();
    assert.equal(p.video.src,undefined);
  } finally { p.clear();globalThis.fetch=fetchAudio; }
});

test('one delayed stem freezes all audio at the last common boundary and a seek can resume', async () => {
  let release;
  globalThis.fetch=streamingFetch(url=>url.endsWith('/lead_vocals/1') ? new Promise(resolve=>{release=()=>resolve({ok:true,arrayBuffer:async()=>url});}) : null);
  const p=setup(), waiting=[];
  p.onBuffering=(...args)=>waiting.push(args);
  try {
    await p.unlock(); await p.load({...song,duration:80}); await settled();
    await p.apply({...state,position:0},clockOffset());
    assert.equal(p.sources.length,3);
    const previous=[...p.sources];
    p.context.currentTime=p.anchor+8.1; frame(); frame();
    assert.equal(p.anchor,null); assert.deepEqual(waiting,[[8,100]]);
    assert.ok(previous.every(s=>s.stopped));
    await p.load({...song,duration:80},60);
    await p.apply({...state,position:60},clockOffset());
    const resumed=p.sources.slice(0,3);
    assert.ok(resumed.every(s=>Math.abs(s.started[1]-(4+256/48000))<1e-8));
    release(); await settled();
    assert.deepEqual([...p.stream.windows.keys()],[7,8,9]);
    assert.ok(p.sources.every(s=>!s.buffer.tag.endsWith('/1')));
  } finally { release?.(); p.clear(); globalThis.fetch=fetchAudio; }
});

test('a missing window drains already rendered audio before reporting buffering', async () => {
  let release;
  globalThis.fetch=streamingFetch(url=>url.endsWith('/lead_vocals/1') ? new Promise(resolve=>{release=()=>resolve({ok:true,arrayBuffer:async()=>url});}) : null);
  const p=setup(), waiting=[];
  p.onBuffering=(...args)=>waiting.push(args);
  try {
    await p.unlock(); await p.load({...song,duration:80}); await settled();
    p.context.baseLatency=.02; p.context.outputLatency=.16;
    await p.apply({...state,position:0},clockOffset());
    const anchor=p.anchor;
    p.context.currentTime=p.audibleWhen+.18; frame();
    p.context.currentTime=anchor+8.1; frame();
    // The input is in window 1, but the listener and any room update are
    // still in window 0. A mix change must not cause an early rebuffer.
    assert.ok(p.hasAudio(p.position()));
    await p.load({...song,duration:80},p.position());
    await p.apply({...state,position:0,levels:{...state.levels,lead_vocals:1}},clockOffset());
    assert.deepEqual(waiting,[]);
    assert.equal(p.anchor,anchor);
    p.context.currentTime=anchor+8.19; frame(); frame();
    assert.deepEqual(waiting,[[8,100]]);
    assert.equal(p.anchor,null);
  } finally { release?.(); p.clear(); globalThis.fetch=fetchAudio; }
});

test('a failed prefetch does not retry in a loop or interrupt the buffered window', async () => {
  let failures=0;
  globalThis.fetch=streamingFetch(url=>url.endsWith('/lead_vocals/1') ? (failures++, {ok:false}) : null);
  const p=setup(), waiting=[];
  p.onBuffering=(...args)=>waiting.push(args);
  try {
    await p.unlock(); await p.load({...song,duration:80}); await settled();
    await p.apply({...state,position:0},clockOffset());
    for (let i=0;i<10;i++) { p.context.currentTime+=.1; frame(); }
    assert.equal(failures,1); assert.equal(waiting.length,0);
    p.context.currentTime=p.anchor+8.01; frame();
    assert.deepEqual(waiting,[[8,100]]);
    await assert.rejects(p.load({...song,duration:80},8),/音轨加载失败/);
    assert.equal(p.key,null);
    globalThis.fetch=streamingFetch();
    await p.load({...song,duration:80},8);
    assert.ok(p.hasAudio(8));
  } finally { p.clear(); globalThis.fetch=fetchAudio; }
});

test('transient HTTP and body failures recover inside the audio reserve', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  let attempts=0;
  globalThis.fetch=streamingFetch(url=>{
    if (!url.endsWith('/lead_vocals/1')) return null;
    attempts++;
    if (attempts===1) return {ok:false,status:503};
    return {ok:true,arrayBuffer:async()=>{
      if (attempts===2) throw new TypeError('network connection lost while reading body');
      return url;
    }};
  });
  const p=setup(), waiting=[]; p.onBuffering=(...args)=>waiting.push(args);
  try {
    await p.unlock(); await p.load({...song,duration:80}); await settled();
    await p.apply({...state,position:0},clockOffset());
    const first=[...p.sources];
    p.context.currentTime=p.audibleWhen; frame();
    assert.equal(attempts,1);
    t.mock.timers.tick(250); await settled(); assert.equal(attempts,2);
    t.mock.timers.tick(1000); await settled(); assert.equal(attempts,3);
    assert.ok(p.stream.windows.get(1).audio);
    p.context.currentTime=p.anchor+8.1; frame();
    assert.deepEqual(waiting,[]);
    assert.ok(first.every(source=>!source.stopped));
  } finally { p.clear(); globalThis.fetch=fetchAudio; }
});

test('audio retry respects Retry-After and changing songs cancels the obsolete retry', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  let attempts=0;
  globalThis.fetch=streamingFetch(url=>url==='/v1/jobs/one/playback/lead_vocals/1' ?
    (attempts++, {ok:false,status:429,headers:{get:()=> '2'}}) : null);
  const p=setup();
  try {
    await p.load({...song,duration:80}); await settled();
    t.mock.timers.tick(1999); await settled(); assert.equal(attempts,1);
    t.mock.timers.tick(1); await settled(); assert.equal(attempts,2);
    await p.load({...song,id:'two',job_id:'two',duration:80},60);
    t.mock.timers.tick(2000); await settled(); assert.equal(attempts,2);
    assert.ok(p.hasAudio(60));
  } finally { p.clear(); globalThis.fetch=fetchAudio; }
});

test('persistent server failures exhaust a bounded retry without a request storm', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  let attempts=0;
  globalThis.fetch=streamingFetch(url=>url.endsWith('/lead_vocals/1') ?
    (attempts++, {ok:false,status:503}) : null);
  const p=setup();
  try {
    await p.unlock(); await p.load({...song,duration:80}); await settled();
    await p.apply({...state,position:0},clockOffset());
    t.mock.timers.tick(250); await settled();
    t.mock.timers.tick(1000); await settled();
    for(let i=0;i<30;i++) {p.context.currentTime+=.1;frame();}
    t.mock.timers.tick(10000); await settled();
    assert.equal(attempts,3); assert.ok(p.stream.windows.get(1).error);
  } finally { p.clear(); globalThis.fetch=fetchAudio; }
});

test('an audio fetch that never finishes times out and retries without stopping buffered audio', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  let attempts=0;
  globalThis.fetch=streamingFetch((url,{signal})=>{
    if (!url.endsWith('/lead_vocals/3') || ++attempts>1) return null;
    return new Promise((resolve,reject)=>signal.addEventListener('abort',()=>reject(signal.reason),{once:true}));
  });
  const p=setup(), waiting=[]; p.onBuffering=(...args)=>waiting.push(args);
  try {
    await p.unlock(); await p.load({...song,duration:80}); await settled();
    await p.apply({...state,position:0},clockOffset());
    t.mock.timers.tick(20000); await settled();
    t.mock.timers.tick(250); await settled();
    assert.equal(attempts,2);
    assert.ok(await p.stream.encoded.get(3));
    assert.deepEqual(waiting,[]);
    assert.notEqual(p.anchor,null);
  } finally { p.clear(); globalThis.fetch=fetchAudio; }
});

for (const outcome of ['recovers', 'stays stuck', 'cancelled']) {
  test(`a stalled audio decoder ${outcome} without hanging the stream`, async t => {
    t.mock.timers.enable({apis:['setTimeout']});
    const pending=[], requests=[];
    let attempts=0;
    globalThis.fetch=streamingFetch(url=>{requests.push(url);return null;});
    const p=setup(), waiting=[];
    p.onBuffering=(...args)=>waiting.push(args);
    p.ensureContext();
    p.context.decodeAudioData=data=>{
      if (data.includes('/lead_vocals/3?') && (++attempts===1 || outcome!=='recovers'))
        return new Promise(resolve=>pending.push(()=>resolve({duration:8,tag:data})));
      return Promise.resolve({duration:8,tag:data});
    };
    try {
      await p.unlock(); await p.load({...song,duration:80}); await settled();
      await p.apply({...state,position:0},clockOffset());
      const item=p.stream.windows.get(3);
      let settledDecode=false;
      item.loading.finally(()=>{settledDecode=true;}).catch(()=>{});
      if (outcome==='cancelled') p.suspend();
      else t.mock.timers.tick(20000);
      await settled();
      if (outcome==='stays stuck') {
        t.mock.timers.tick(20000); await settled();
        assert.match(item.error?.message || '',/超时/);
      } else if (outcome==='recovers') {
        assert.ok(p.hasAudio(24));
        assert.deepEqual(waiting,[]);
        assert.notEqual(p.anchor,null);
      }
      assert.equal(attempts,outcome==='cancelled'?1:2);
      assert.equal(settledDecode,true);
      assert.equal(requests.filter(url=>url.endsWith('/lead_vocals/3')).length,1);
      for (const resolve of pending) resolve();
      await settled();
      if (outcome!=='recovers') assert.equal(item.audio,undefined);
    } finally { p.clear(); for (const resolve of pending) resolve(); globalThis.fetch=fetchAudio; }
  });
}

function remoteDisplay({post = async () => {}} = {}) {
  const ran=[], sent=[], left=[], live={entry:'a', locked:false, noPitch:false, position:0, started_at:null, server:100};
  let opened=0;
  const ids=new Map(), inbox=[];
  const display=new RemoteDisplay('secret-key', async (path,body) => {
    if (path.endsWith('/leave')) { left.push(body); return {left:true}; }
    if (path.endsWith('/claim')) return inbox.splice(0);
    sent.push({path,...body}); return post(body);
  }, {
    nextGeneration:()=>++opened, owns:()=>true,
    state:() => ({phase:'playing',entry_id:live.entry,selection:1,position:live.position,started_at:live.started_at}),
    locked:() => live.locked, pitchUnavailable:() => live.noPitch,
    run:action => { ran.push(action); if (action==='next') live.entry='b'; return true; },
  }, () => live.server - Date.now()/1000);
  display.start('tab'); display.resync();
  const receive=(command_id,action,extra={}) => {
    if (!ids.has(command_id)) ids.set(command_id,ids.size+1);
    const item={command_id,session:display.session,order:ids.get(command_id),action,entry_id:'a',
      selection:1,revision:0,remaining_ms:5000,...extra};
    inbox.push(item);
    return display.receive({session:item.session,through:ids.size});
  };
  const results=() => Object.fromEntries(sent.flatMap(body=>body.results || []).map(item=>[item.command_id,item.status]));
  return {display,ran,sent,left,live,receive,results};
}
test('a display runs each remote command once, for the right song, in time, and only for its own session', async () => {
  const {display,ran,live,receive,results}=remoteDisplay();
  await Promise.all([receive('n1','next'), receive('n2','next'), receive('n1','next')]);
  assert.deepEqual(ran,['next']); // A double tap must not skip two songs.
  await receive('late','pause',{entry_id:'b',remaining_ms:0});
  await receive('old-tab','pause',{entry_id:'b',session:'other'});
  await receive('pitch-old','pitch',{pitch_semitones:2});
  live.noPitch=true; await receive('pitch','pitch',{entry_id:'b',pitch_semitones:2});
  await receive('lead-old','lead',{level:.5}); // A late lead for the last song must not touch this one.
  await receive('lead','lead',{entry_id:'b',level:.5});
  assert.deepEqual(ran,['next','lead']);
  live.entry=null; await receive('waiting','lead',{entry_id:undefined,level:.4}); // Both empty: waiting to sing.
  assert.deepEqual(ran,['next','lead','lead']);
  await settled();
  assert.deepEqual(results(),{n1:'applied',n2:'stale',late:'expired','pitch-old':'stale',pitch:'unavailable','lead-old':'stale',lead:'applied',waiting:'applied'});
  display.stop();
  await receive('closed','pause',{entry_id:null});
  assert.deepEqual(ran,['next','lead','lead']);
});

test('a delayed claim cannot override a newer local action in the same group', async () => {
  const {display,ran,live,receive,results}=remoteDisplay();
  const seek=receive('seek','seek',{position:18});
  display.local('seek'); await seek;
  const play=receive('play','play',{revision:1});
  display.local('pause'); await play;
  const later=receive('later','seek',{position:52,revision:2});
  display.local('lead'); live.server+=3600; await later;
  const other=receive('other','restart',{revision:2});
  live.entry='b'; await other; await settled();
  assert.deepEqual(ran,['seek']);
  assert.deepEqual(results(),{seek:'stale',play:'stale',later:'applied',other:'stale'});
});

test('claim time consumes the remaining lifetime even if a room timestamp is also delayed', async t => {
  const {display,live,receive,results,ran}=remoteDisplay();
  let elapsed=0;
  t.mock.method(performance,'now',()=>elapsed);
  t.mock.method(Date,'now',()=>3600000+elapsed);
  const late=receive('late','next');
  elapsed+=5500; live.server-=3600;
  await late; await receive('pause','pause'); await settled();
  assert.deepEqual(ran,['pause']);
  assert.deepEqual(results(),{late:'expired',pause:'applied'});
  display.stop();
});

test('a claim cannot hold up pause after timeout, wake or a new session', async () => {
  const {display,ran,receive,results}=remoteDisplay();
  const send=display.send, blocked=[];
  display.send=async (...args)=>{
    const response=await send(...args);
    if (args[0].endsWith('/claim')) await new Promise(resolve=>blocked.push(resolve));
    return response;
  };
  const seek=receive('old','seek',{position:18}); await settled();
  display.stop(); display.start('tab'); display.resync();
  const woke=receive('woke','restart'); await settled(); display.cancelClaims();
  const timedOut=receive('delayed','next'); await settled(); display.claiming.abort();
  const press=receive('pause','pause'); await settled();
  blocked.pop()(); await press;
  for (const release of blocked) release();
  await Promise.all([seek,woke,timedOut]); await settled();
  assert.deepEqual(ran,['pause']);
  assert.deepEqual(results(),{pause:'applied'});
});

test('a display without sound permission refuses to start but still pauses, removes and adjusts levels', async () => {
  const {ran,live,receive,results}=remoteDisplay(); live.locked=true;
  for (const action of ['play','restart','next','seek']) await receive(action,action);
  for (const action of ['pause','lead','pitch','remove']) await receive(action,action);
  await settled();
  assert.deepEqual(ran,['pause','lead','pitch','remove']);
  assert.deepEqual(['play','restart','next','seek'].map(id=>results()[id]),Array(4).fill('locked'));
});

test('a display reports only changes, one request at a time, and recovers a dropped report', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  let fail=false, release;
  const {display,sent,live,receive}=remoteDisplay({post:() => fail ? Promise.reject(new Error('offline')) : new Promise(done => { release=done; })});
  display.report(); display.report(); live.position=5; display.report();
  assert.equal(sent.length,1);
  release(); await settled();
  assert.deepEqual(sent.map(body=>body.position),[0,5]); // Only the latest waiting state.
  release(); await settled();
  display.report(); assert.equal(sent.length,2);
  live.started_at=Date.now()/1000; display.report(); release(); await settled();
  assert.ok(Math.abs(sent[2].started_at-100)<1); // Remotes share the server's clock.
  live.server+=.004; display.report(); assert.equal(sent.length,3); // A refined offset is not news.
  fail=true; live.position=9; await receive('p','pause'); await settled();
  assert.equal(sent.length,4);
  display.report(); assert.equal(sent.length,4);
  fail=false; t.mock.timers.tick(1000);
  assert.deepEqual(sent[4].results,[{command_id:'p',status:'applied'}]);
  release(); await settled();
  // A reopened connection may have lost this display; it reports again, and
  // toggling the same session off and on must not restart the sequence.
  display.resync(); release(); await settled();
  display.stop(); display.start('tab'); display.report();
  assert.equal(sent.length,6); // A new session waits for its stream before reporting.
  display.resync(); release(); await settled();
  assert.deepEqual(sent.map(body=>body.seq),sent.map((_,index)=>index));
  assert.equal(sent.length,7);
  fail=true; display.resync(); await settled();
  for (let i=0;i<60;i++) { display.report(); t.mock.timers.tick(500); await settled(); }
  assert.equal(sent.length,12); // Back off at 1, 2, 4 and 8 s, however often playback ticks.
  assert.equal(display.delayed,true);
  assert.deepEqual(display.role(),{});
  fail=false; display.resync();
  assert.equal(sent.length,12); // Reopening SSE doesn't reset the backoff or prove a POST succeeded.
  assert.deepEqual(display.role(),{});
  t.mock.timers.tick(1000); assert.equal(sent.length,13); release(); await settled();
  assert.deepEqual(display.role(),{display_session:display.session});
});

function remoteControl(options={}) {
  const sent=[], room={entries:[{id:'a',job_id:'ja',title:'A',status:'completed',duration:100}],library:[{id:'L',job_id:'jb',title:'B',status:'completed',duration:50}]};
  const tv=(state={},extra={}) => ({id:'tv',name:'Mac',session:'s1',results:[],...extra,
    state:{playing:true,phase:'playing',entry_id:'a',selection:1,revisions:{transport:0,pitch:0,lead:0},job_id:'ja',position:10,started_at:null,lead:0,lead_restore:.6,pitch:0,intro_start:null,...state}});
  let ids=0;
  const control=new RemoteControl({send:async (path,body) => { sent.push({path,...body}); }, changed:() => control.reconcile(room), newId:() => `c${++ids}`, ...options});
  const receive=(...displays) => control.receive({displays});
  return {control,room,sent,tv,receive};
}

test('a remote shows the display clock and songs that already left the queue', t => {
  t.mock.timers.enable({apis:['Date'],now:1_000_000});
  const {control,room,receive,tv}=remoteControl({clockOffset:() => 50});
  assert.equal(control.phase,'offline'); assert.equal(control.entry,null);
  receive(tv({started_at:1045}));
  assert.equal(control.entry.title,'A'); assert.equal(control.state.playing,true);
  assert.equal(control.position(),15); // 10 + (1000 + 50 - 1045)
  t.mock.timers.tick(2000); assert.equal(control.position(),17);
  receive(tv({phase:'paused',entry_id:'gone',job_id:'jb'}));
  assert.equal(control.reconcile(room).current_id,'gone'); assert.equal(control.entry.title,'B'); assert.equal(control.position(),10);
  // Intent, not sound: a display that lost sound still means to play and can be paused.
  receive(tv({phase:'locked',started_at:1045}));
  assert.equal(control.state.playing,true); assert.equal(control.toggleAction(),'pause'); assert.equal(control.position(),10);
  receive(tv({phase:'paused',playing:false})); assert.equal(control.state.playing,false); assert.equal(control.toggleAction(),'play');
});

test('losing the remote stream freezes the reported song and invalidates queued and held controls', async t => {
  t.mock.timers.enable({apis:['Date'],now:100000});
  const {control,receive,tv,sent}=remoteControl();
  receive(tv({started_at:98,lead:.6}));
  const held=control.target();
  const lead=control.command('lead',{level:.8}), seek=control.command('seek',{position:90});
  control.receive(null);
  assert.deepEqual(await Promise.all([lead,seek]),['offline','offline']);
  assert.equal(control.phase,'reconnecting');
  assert.equal(control.entry.id,'a');
  assert.equal(control.state.levels.lead_vocals,.6);
  t.mock.timers.tick(4000);
  assert.equal(control.position(),12);
  assert.equal(await control.command('remove',{entry_id:'a'}),'offline');
  receive(tv({started_at:98}));
  assert.equal(control.position(),16);
  assert.equal(control.toggleAction(),'pause');
  assert.equal(await control.command('pause',{target:held}),'stale');
  assert.deepEqual(sent,[]);
});

test('a remote keeps its chosen display and never switches to another one by itself', async () => {
  const chosen=[];
  const {control,receive,tv,sent}=remoteControl({choose:id => chosen.push(id)});
  receive(tv({},{id:'one'}),tv({},{id:'two'}));
  assert.equal(control.phase,'choose'); assert.equal(await control.command('pause'),'offline');
  control.select('two'); receive(tv({},{id:'one'}));
  assert.equal(control.phase,'offline'); assert.equal(control.entry.id,'a');
  assert.equal(await control.command('next'),'offline'); assert.deepEqual(sent,[]);
  receive(tv({},{id:'one'}),tv({},{id:'two'})); assert.equal(control.phase,'playing'); assert.deepEqual(chosen,['two']);
});

test('a remote sends absolute values, shows them while waiting, and restores reality without an answer', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  const {control,receive,tv,sent}=remoteControl();
  receive(tv());
  const lead=control.command('lead',{level:leadLevel(control.state)});
  assert.equal(control.state.levels.lead_vocals,.6); await settled();
  assert.deepEqual(sent[0],{path:'/v1/remote/displays/tv/commands',command_id:'c1',session:'s1',selection:1,revision:0,action:'lead',entry_id:'a',level:.6});
  receive(tv({lead:.6},{results:[{command_id:'c1',status:'applied'}]}));
  assert.equal(await lead,'applied'); assert.equal(control.state.levels.lead_vocals,.6);
  const seek=control.command('seek',{position:90}); assert.equal(control.position(),90);
  t.mock.timers.tick(3000);
  assert.equal(await seek,'timeout'); assert.equal(control.position(),10);
  const pitch=control.command('pitch',{pitch_semitones:2}); assert.equal(control.state.pitch_semitones,2); await settled();
  receive(tv({},{results:[{command_id:'c3',status:'unavailable'}]}));
  assert.equal(await pitch,'unavailable'); assert.equal(control.state.pitch_semitones,0);
  // A value requested for one song is not shown once the display moved on.
  const lead2=control.command('lead',{level:1}); assert.equal(control.state.levels.lead_vocals,1);
  receive(tv({entry_id:'L',job_id:'jb'})); assert.equal(control.state.levels.lead_vocals,0);
  receive(tv({},{results:[{command_id:'c4',status:'stale'}]})); assert.equal(await lead2,'stale');
  // The wait ends on time even when the request itself hangs.
  const {control:slow,receive:hear}=remoteControl({send:() => new Promise(() => {})});
  hear(tv()); const hung=slow.command('seek',{position:90}); assert.equal(slow.position(),90);
  t.mock.timers.tick(3000); assert.equal(await hung,'timeout'); assert.equal(slow.position(),10);
  const {control:broken,receive:get}=remoteControl({send:async () => { throw new Error('播放屏已断开'); }});
  get(tv()); assert.equal(await broken.command('pause'),'播放屏已断开'); assert.equal(broken.state.playing,true);
});

test('a remote sends its commands one at a time, in the order they were pressed', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  const answers=[];
  const {control,receive,tv,sent}=remoteControl();
  control.send=async (path,body) => { sent.push(body.command_id); await new Promise((resolve,reject) => answers.push({resolve,reject})); };
  receive(tv({lead:1}));
  void control.command('lead',{level:.95}); void control.command('lead',{level:.9}); void control.command('pause');
  await settled();
  assert.deepEqual(sent,['c1']); // A slow first request is not overtaken.
  answers.shift().reject(new Error('网络错误')); await settled();
  assert.deepEqual(sent,['c1','c2']); // A failed one does not hold the rest back.
  answers.shift().resolve(); await settled();
  assert.deepEqual(sent,['c1','c2','c3']);
  // A command whose display was switched away by its turn stays home, even
  // if the same display is chosen back before then.
  receive(tv(),tv({},{id:'other'}));
  const away=control.command('pause'); control.select('other'); control.select('tv');
  assert.equal(await away,'stale'); answers.shift().resolve(); await settled();
  assert.deepEqual(sent,['c1','c2','c3']);
  // So does one whose wait ran out behind slow requests: the phone already
  // showed it unconfirmed, and pressing again is what sends it.
  void control.command('pitch',{pitch_semitones:1}); void control.command('pitch',{pitch_semitones:2}); await settled();
  t.mock.timers.tick(2000); const late=control.command('next');
  answers.shift().resolve(); await settled();
  assert.deepEqual(sent,['c1','c2','c3','c5','c6']);
  t.mock.timers.tick(3000); assert.equal(await late,'timeout');
  answers.shift().resolve(); await settled();
  assert.deepEqual(sent,['c1','c2','c3','c5','c6']); assert.equal(answers.length,0);
  void control.command('next'); await settled();
  assert.deepEqual(sent,['c1','c2','c3','c5','c6','c8']);
  t.mock.timers.tick(3000);
});

test('a matching receipt unblocks the next POST even when the first HTTP response has not arrived', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  for (const late of [false,true]) {
    const {control,receive,tv,sent}=remoteControl();
    let reject;
    control.send=(path,body)=>{
      sent.push(body.action);
      if (body.action==='play') return new Promise((_,fail)=>{reject=fail;});
    };
    receive(tv({playing:false,phase:'paused'}));
    const play=control.command('play');
    await settled();
    if (late) t.mock.timers.tick(3000);
    const pause=control.command('pause');
    receive(tv({},{results:[{command_id:'other',status:'applied'}]}));
    await settled();
    assert.deepEqual(sent,['play']);
    receive(tv({},{results:[{command_id:'c1',status:'applied'}]}));
    assert.equal(await play,late?'timeout':'applied');
    await settled();
    assert.deepEqual(sent,['play','pause']);
    reject(new Error('lost HTTP reply'));
    receive(tv({playing:false,phase:'paused'},{results:[{command_id:'c2',status:'applied'}]}));
    assert.equal(await pause,'applied');
    assert.equal(control.toggleAction(),'play');
  }
});

test('two play button taps reverse each other even while the first display report is in flight', async t => {
  t.mock.timers.enable({apis:['Date','setTimeout'],now:1_000_000});
  for (const playing of [false,true]) {
    const {control,receive,tv,sent}=remoteControl(), button={};
    const start={phase:playing?'playing':'paused',playing,position:37};
    receive(tv(start));
    bindAimedButton(button,(_, target, action) => control.command(action,{target}),() => control.target(),() => control.toggleAction());
    button.onpointerdown(); button.onclick({detail:1});
    t.mock.timers.tick(200);
    assert.equal(control.position(),37);
    assert.equal(control.state.playing,!playing);
    button.onclick({detail:0}); // the same control from the keyboard
    await settled();
    assert.deepEqual(sent.map(c => c.action),playing?['pause','play']:['play','pause']);
    receive(tv({phase:playing?'paused':'loading',playing:!playing,position:37},{results:[{command_id:'c1',status:'applied'}]}));
    assert.equal(control.state.playing,playing);
    receive(tv({...start,position:37.4},{results:[{command_id:'c2',status:'applied'}]}));
    assert.equal(control.state.playing,playing);
    assert.equal(control.position(),37.4);
  }
});

test('releasing a held pause cannot resume the display after another phone paused it', async () => {
  const {control,receive,tv,sent}=remoteControl(), button={};
  receive(tv());
  bindAimedButton(button,(_,target,action) => control.command(action,{target}),
    () => control.target(),() => control.toggleAction());
  button.onpointerdown();
  receive(tv({phase:'paused',playing:false}));
  button.onclick({detail:1});
  await settled();
  assert.deepEqual(sent.map(c=>c.action),['pause']);
  receive(tv({phase:'paused',playing:false},{results:[{command_id:'c1',status:'applied'}]}));
});

test('local transport changes retract an obsolete seek but keep a pending lead adjustment', async () => {
  const {control,receive,tv,sent}=remoteControl();
  receive(tv());
  const old=control.target();
  const seek=control.command('seek',{position:18}), lead=control.command('lead',{level:.4});
  const state={position:52,revisions:{transport:1,pitch:0,lead:0}};
  receive(tv(state));
  assert.equal(control.position(),52);
  assert.equal(control.state.levels.lead_vocals,.4);
  assert.equal(await control.command('remove',{target:old,remove_id:'b'}),'stale');
  assert.equal(await seek,'stale');
  await settled();
  assert.deepEqual(sent.map(c=>c.action),['lead']);
  receive(tv({...state,lead:.4},{results:[{command_id:'c2',status:'applied'}]}));
  assert.equal(await lead,'applied');
});

test('a missing earlier result cannot override a later display report or count as success', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  const {control,receive,tv}=remoteControl();
  const paused={phase:'paused',playing:false};
  receive(tv(paused));
  const play=control.command(control.toggleAction()), pause=control.command(control.toggleAction());
  await settled();
  receive(tv(paused,{results:[{command_id:'c2',status:'applied'}]}));
  assert.equal(await pause,'applied');
  assert.equal(control.toggleAction(),'play');
  t.mock.timers.tick(3000); assert.equal(await play,'timeout');
});

test('a remote can preview a position but only the display can start its clock', async t => {
  t.mock.timers.enable({apis:['Date','setTimeout'],now:1_000_000});
  const {control,receive,tv,sent}=remoteControl();
  const playing={started_at:1_000,intro_start:18};
  receive(tv(playing));
  for (const [action,extra,target] of [['seek',{position:30},30],['restart',{},0],['skip_intro',{},18]]) {
    const pending=control.command(action,extra); await settled();
    t.mock.timers.tick(500);
    assert.equal(control.position(),target);
    assert.equal(control.introSkipTarget(),null);
    receive(tv(playing,{results:[{command_id:sent.at(-1).command_id,status:'failed'}]}));
    assert.equal(await pending,'failed');
    assert.equal(control.introSkipTarget(),18);
  }
  const seek=control.command('seek',{position:90}), pause=control.command('pause'); await settled();
  assert.equal(control.position(),90);
  receive(tv(playing,{results:[{command_id:'c4',status:'failed'}]}));
  assert.equal(await seek,'failed');
  t.mock.timers.tick(500);
  assert.equal(control.position(),11.5); // the pause must not keep a rejected seek
  assert.equal(control.introSkipTarget(),null);
  receive(tv({phase:'paused',playing:false,position:12},{results:[{command_id:'c5',status:'applied'}]}));
  assert.equal(await pause,'applied'); assert.equal(control.position(),12);
});

test('returning to a song never revives old gestures or queued commands, but a sent next can finish', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  const {control,receive,tv,sent}=remoteControl();
  let release;
  control.send=(path,body) => { sent.push(body); return new Promise(done => { release=done; }); };
  receive(tv());
  const held=control.target(), next=control.command('next'), queued=control.command('pitch',{pitch_semitones:2});
  await settled();
  receive(tv({entry_id:'L',job_id:'jb'}));
  receive(tv({entry_id:'L',job_id:'jb'},{results:[{command_id:'c1',status:'applied'}]}));
  assert.equal(await next,'applied');
  receive(tv()); release(); await settled();
  assert.equal(control.state.pitch_semitones,0);
  assert.deepEqual(sent.map(c => c.action),['next']);
  assert.equal(await queued,'stale');
  assert.equal(await control.command('pause',{target:held}),'stale');
});

test('a command already on its way cannot affect a new selection of the same song', async () => {
  const {control,receive,room,tv,sent}=remoteControl();
  const {display,ran,results,receive:deliver}=remoteDisplay();
  const local=new LocalPlayback();
  local.reconcile(room);
  display.host.state=() => ({entry_id:local.entry?.id,selection:local.selection});
  const report=() => receive(tv(display.host.state(),{session:display.session}));
  report();
  const held=control.target(), answer=control.command('seek',{position:90}); await settled();
  const running=deliver(sent[0].command_id,'seek',sent[0]);
  local.reconcile({entries:[]}); local.reconcile(room);
  report(); // No report of the intervening empty queue reached the phone.
  assert.equal(control.position(),10);
  assert.equal(await control.command('pause',{target:held}),'stale');
  await running; await settled();
  assert.deepEqual(ran,[]);
  assert.equal(results().c1,'stale');
  receive(tv(display.host.state(),{session:display.session,results:[{command_id:'c1',status:results().c1}]}));
  assert.equal(await answer,'stale');
});

test('only the addressed display session can acknowledge an operation', async () => {
  const {control,receive,tv}=remoteControl();
  receive(tv());
  const result=control.command('pitch',{pitch_semitones:1}); await settled();
  const results=[{command_id:'c1',status:'applied'}];
  receive(tv(),tv({},{id:'other',results}));
  assert.equal(control.state.pitch_semitones,1);
  receive(tv({},{session:'s2',results}));
  assert.equal(await result,'stale');
  assert.equal(control.state.pitch_semitones,0);
});

test('remote pitch taps step from what is shown and keep their place before a later press', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  const {control,receive,tv,sent}=remoteControl();
  const up={}, down={};
  for (const [button,step] of [[up,1],[down,-1]])
    bindAimedButton(button,(_,target,pitch_semitones) => control.command('pitch',{pitch_semitones,target}),
      () => control.target('pitch'),() => stepPitch(control.state,step));
  const tap=button => { button.onpointerdown(); button.onclick({detail:1}); };
  const sends=() => sent.splice(0).map(body => body.pitch_semitones ?? body.action);
  receive(tv());
  // The display answers none of these in time, and still every tap counts.
  tap(up); tap(down); await settled();
  assert.deepEqual(sends(),[1,0]);
  t.mock.timers.tick(3000); await settled();
  assert.deepEqual(sends(),[]);
  tap(up); tap(up); void control.command('pause'); await settled();
  assert.deepEqual(sends(),[1,2,'pause']);
  t.mock.timers.tick(3000); await settled(); // Unanswered, so the real pitch is shown again,
  tap(down); await settled(); assert.deepEqual(sends(),[-1]); // and is what the next tap steps from.
  t.mock.timers.tick(3000); await settled();
  for (let i=0; i<8; i++) tap(up);
  await settled(); assert.deepEqual(sends(),[1,2,3,4,5,6,6,6]);
  t.mock.timers.tick(3000); await settled();
  // A song change during the press leaves the next song alone.
  up.onpointerdown(); receive(tv({entry_id:'L',job_id:'jb'})); up.onclick({detail:1}); await settled();
  assert.deepEqual(sends(),[]);
});

test('adjustments leave a failed player alone and can return to the original key without a pitch processor', async () => {
  const {display,live,receive,ran,results}=remoteDisplay();
  display.host.prepare=()=>assert.fail('commands must never wait for media');
  await receive('level','lead',{level:.5});
  await receive('preset','pitch',{pitch_semitones:3});
  live.noPitch=true;
  await receive('shift','pitch',{pitch_semitones:2});
  await receive('reset','pitch',{pitch_semitones:0});
  await settled();
  assert.deepEqual(ran,['lead','pitch','pitch']);
  assert.deepEqual(results(),{level:'applied',preset:'applied',shift:'unavailable',reset:'applied'});
  await receive('retry','play');
  assert.equal(ran.at(-1),'play');
});

test('a remote command waiting its turn is dropped when its song or tab is gone by then', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  for (const [displays,status] of [[tv => [tv({entry_id:'L',job_id:'jb'})],'stale'],[tv => [tv({},{session:'s2'})],'stale'],[() => [],'offline']]) {
    const {control,receive,tv,sent}=remoteControl();
    let arrive; control.send=(path,body) => { sent.push(body.action); return new Promise(resolve => { arrive=resolve; }); };
    receive(tv()); void control.command('pause'); const waiting=control.command('pitch',{pitch_semitones:1});
    await settled(); receive(...displays(tv)); arrive();
    assert.equal(await waiting,status); assert.deepEqual(sent,['pause']);
  }
});

test('a remote lead switch turned off and on brings back the level just set, before the display reports it', async () => {
  const {control,receive,tv,sent}=remoteControl();
  receive(tv({lead:1,lead_restore:1}));
  void control.command('lead',{level:.95}); void control.command('lead',{level:leadLevel(control.state)}); void control.command('lead',{level:leadLevel(control.state)});
  await settled();
  assert.deepEqual(sent.map(body => body.level),[.95,0,.95]);
  // A level set for another song is not remembered for this one.
  void control.command('lead',{level:.5}); receive(tv({entry_id:'L',job_id:'jb',lead:0,lead_restore:.8}));
  void control.command('lead',{level:leadLevel(control.state)}); await settled();
  assert.equal(sent.at(-1).level,.8);
});

test('a remote skip of a song still preparing stays a skip when it becomes ready before the display acts', async () => {
  const entries=[{id:'first',job_id:'one',status:'queued'},{id:'second',job_id:'two',status:'completed'}];
  const local=new LocalPlayback(); local.reconcile({entries}); local.command('play',{},entries);
  const {display,receive:deliver}=remoteDisplay();
  display.host.state=()=>({entry_id:local.entry?.id,selection:local.selection});
  display.host.run=(action,extra)=>local.command(action,extra,entries);
  const {control,receive,tv,sent}=remoteControl();
  receive(tv({entry_id:'first',selection:local.selection,job_id:'one',phase:'waiting'},{session:display.session}));
  void control.command('next',{entry_id:'first',waiting:true}); await settled();
  entries[0].status='completed'; // Preparation finished while the command was in flight.
  await deliver(sent[0].command_id, 'next', sent[0]); await settled();
  assert.equal(local.entry.id,'second'); assert.deepEqual(local.pendingFinishes,[]); // Not recorded as sung.
});

test('the phone uses screen readiness for next even when its own room is ahead or behind', async () => {
  for (const playable of [false,true]) {
    const {control,room,receive,tv,sent}=remoteControl();
    room.entries[0].status=playable ? 'running' : 'completed';
    receive(tv({entry_status:playable ? 'completed' : 'queued',phase:playable ? 'playing' : 'waiting'}));
    const button={};
    bindSongButton(button,()=>control.entry,(entry,target)=>
      control.command('next',{target,entry_id:entry.id,waiting:entry.status!=='completed'}),()=>control.target());
    button.onpointerdown();
    receive(tv({entry_status:'completed',phase:'playing'}));
    button.onclick({detail:1,timeStamp:1});
    await settled();
    assert.equal(sent[0].entry_id,'a');
    assert.equal(Boolean(sent[0].waiting),!playable);
    control.receive(null);
  }
});

test('turning remote control off withdraws at once, and turning it on again ignores anything sent meanwhile', async () => {
  const {display,ran,left,receive}=remoteDisplay();
  const first=display.session;
  display.start('tab'); assert.equal(display.session,first); // A reconnection keeps its session.
  display.stop(); display.stop(); await settled();
  assert.deepEqual(left,[{session:first}]); // The cookie names the display; the key stays home.
  display.start('tab');
  assert.notEqual(display.session,first);
  await display.receive({session:first,through:1});
  await receive('now','pause');
  assert.deepEqual(ran,['pause']);
});

test('a display proves its key only in a registration body, then reopens its stream', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  let fail=true, reconnects=0; const stuck=[];
  const {display,sent}=remoteDisplay({post:async body => { if (body.key && fail) throw new Error('offline'); }});
  display.host.name=() => 'Mac'; display.host.reconnect=() => reconnects++; display.host.stuck=reason => stuck.push(reason);
  assert.deepEqual(display.role(),{display_session:display.session});
  display.register(); display.register(); await settled();
  const registrations=() => sent.filter(body=>body.path.endsWith('/register'));
  assert.equal(registrations().length,1); assert.equal(reconnects,0);
  fail=false; t.mock.timers.tick(2000); await settled(); // Retry after a failed registration.
  assert.deepEqual(registrations().map(({path,...body})=>body),Array(2).fill({key:'secret-key',session:display.session,name:'Mac',generation:display.generation,instance:display.instance}));
  assert.equal(reconnects,1);
  display.resync(); await settled(); // The reopened stream knows the display, and a report got through.
  display.register(); await settled(); // A restarted server forgot it: prove the key again at once.
  assert.equal(registrations().length,3); assert.equal(reconnects,2);
  assert.ok(sent.filter(body=>!body.path.endsWith('/register')).every(body=>!('key' in body))); // Reports carry no key.
  // The browser keeps no cookie, so the stream asks again after every success:
  // each registration waits longer, and the display stops after a few.
  for (const wait of [2000,4000,8000]) {
    display.register(); await settled();
    t.mock.timers.tick(wait-1); await settled();
    const before=registrations().length;
    t.mock.timers.tick(1); await settled();
    assert.equal(registrations().length,before+1);
  }
  assert.deepEqual(stuck,[]);
  display.register(); display.register(); t.mock.timers.tick(60000); await settled();
  assert.equal(registrations().length,6); assert.equal(stuck.length,1); assert.match(display.stuck,/Cookie/);
  display.resync(); await settled(); // Connected after all: no longer shown as stuck.
  assert.equal(display.stuck,false); assert.deepEqual(stuck.slice(1),[null]);
  display.stop(); display.start('tab'); assert.equal(display.stuck,false); // Turning it off and on tries again.
  display.register(); await settled();
  assert.equal(registrations().length,7);
  // A registration the server refuses is not retried; a server error is.
  display.stop(); display.start('tab');
  const failing={status:500};
  display.send=async (path,body) => { sent.push({path,...body}); throw Object.assign(new Error('服务暂时不可用'),failing); };
  display.register(); await settled(); t.mock.timers.tick(2000); await settled();
  assert.equal(registrations().length,9); assert.equal(display.stuck,false);
  failing.status=422; t.mock.timers.tick(2000); await settled();
  assert.equal(registrations().length,10); assert.equal(display.stuck,'服务暂时不可用');
  t.mock.timers.tick(60000); await settled();
  assert.equal(registrations().length,10);
  display.stop(); assert.deepEqual(display.role(),{});
});

test('a display the server forgot while its stream stayed open registers again at once', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  let forgotten=true, reconnects=0;
  const {display,sent,receive}=remoteDisplay({post:async body => {
    if (!body.key && forgotten) throw Object.assign(new Error('播放屏已断开'),{status:404});
  }});
  display.host.name=() => 'Mac'; display.host.reconnect=() => reconnects++;
  await receive('kept','pause'); await settled();
  const registrations=() => sent.filter(body=>body.path.endsWith('/register'));
  assert.equal(registrations().length,1); assert.equal(reconnects,1); assert.equal(display.connected,false);
  const reports=sent.filter(body=>body.path.endsWith('/state')).length;
  display.report(); await settled();
  assert.equal(sent.filter(body=>body.path.endsWith('/state')).length,reports); // Silent until the stream is back.
  forgotten=false; display.resync(); await settled();
  assert.deepEqual(sent.at(-1).results,[]); // Old receipts cannot be attributed to the replacement session.
  // That report confirmed the session, so a later restart registers at once again.
  forgotten=true; await receive('later','pause'); await settled();
  assert.equal(registrations().length,2);
});

test('a failed request keeps its status whatever its body, so callers can tell a refusal from an outage', async t => {
  const fetchJSON=globalThis.fetch;
  t.after(() => { globalThis.fetch=fetchJSON; });
  const reply=(body,status,type='application/json') => { globalThis.fetch=async () => new Response(body,{status,headers:{'Content-Type':type}}); };
  reply('Forbidden',403,'text/plain');
  await assert.rejects(request('/v1/remote/display/register',{session:'s'}),{status:403,message:'请求没有成功，请检查输入后重试'});
  reply(JSON.stringify({detail:'播放屏已断开'}),404);
  await assert.rejects(request('/v1/remote/display/state',{}),{status:404,message:'播放屏已断开'});
  reply('<html>',200,'text/html'); // A success must still be readable.
  await assert.rejects(request('/v1/room'),error => error.status === undefined);
  reply(JSON.stringify({ok:true}),200);
  assert.deepEqual(await request('/v1/room'),{ok:true});
  // The display stops for the plain refusal, as for one with a JSON reason.
  reply('Forbidden',403,'text/plain');
  const stuck=[];
  const display=new RemoteDisplay('secret-key',request,{name:() => 'Mac',owns:()=>true,nextGeneration:()=>1,stuck:reason => stuck.push(reason)});
  display.start('tab'); display.register(); await settled();
  assert.deepEqual(stuck,['请求没有成功，请检查输入后重试']);
});

test('a display whose reports keep missing its cookie waits longer each time, then stops and says so', async t => {
  // The stream knows the session, yet every report is turned away: only a
  // report that gets through may reset the waits.
  t.mock.timers.enable({apis:['setTimeout']});
  const stuck=[];
  const {display,sent}=remoteDisplay({post:async body => {
    if (!body.key) throw Object.assign(new Error('播放屏已断开'),{status:404});
  }});
  display.host.name=() => 'Mac'; display.host.stuck=reason => stuck.push(reason);
  display.host.reconnect=() => display.resync(); // Each reopened stream says it is ready.
  await settled(); // The first report already failed.
  const registrations=() => sent.filter(body=>body.path.endsWith('/register')).length;
  assert.equal(registrations(),1);
  for (const wait of [2000,4000,8000]) {
    t.mock.timers.tick(wait-1); await settled();
    const before=registrations();
    t.mock.timers.tick(1); await settled();
    assert.equal(registrations(),before+1);
  }
  t.mock.timers.tick(60000); await settled();
  assert.equal(registrations(),4); assert.equal(stuck.length,1); assert.match(display.stuck,/Cookie/);
  display.report(); await settled(); // Playback ticks must not restart a refused registration.
  assert.equal(sent.filter(body=>body.path.endsWith('/state')).length,5); // One report per reconnection, no more.
});

test('a late registration for an older opt-in never replaces the newer one', async () => {
  const answers=[];
  const {display,sent,left}=remoteDisplay({post:body => body.key ? new Promise(resolve => answers.push(resolve)) : undefined});
  let reconnects=0;
  display.host.name=() => 'Mac'; display.host.reconnect=() => reconnects++;
  const registered=()=>sent.filter(body=>body.path.endsWith('/register')).map(body=>body.session);
  display.register(); await settled();
  const first=display.session;
  display.stop(); display.start('tab'); display.register(); await settled();
  assert.deepEqual(left,[{session:first}]);
  assert.deepEqual(registered(),[first,display.session]);
  answers.pop()(); await settled();
  assert.equal(reconnects,1);
  answers.pop()(); await settled();
  assert.equal(reconnects,1); // Late response cannot reopen the old stream.
  // A registration still waiting when remote control is turned off is never sent.
  display.stop(); display.start('tab'); const third=display.session;
  display.register(); display.stop(); await settled();
  assert.ok(!registered().includes(third));
});

test('a display judges skipping the intro itself and reports when it has already passed', async () => {
  const {ran,live,receive,results,display}=remoteDisplay();
  display.host.run=action => { ran.push(action); return live.passed ? 'passed' : true; };
  await receive('early','skip_intro');
  live.passed=true; await receive('late','skip_intro');
  live.locked=true; await receive('silent','skip_intro');
  await settled();
  assert.deepEqual(ran,['skip_intro','skip_intro']);
  assert.deepEqual(results(),{early:'applied',late:'passed',silent:'locked'});
});

test('a queued remote step still aims at the display, tab and song it was pressed for', async () => {
  const {control,receive,tv,sent}=remoteControl();
  receive(tv({},{id:'one'}),tv({},{id:'two'}));
  control.select('one');
  const pressed=control.target('pitch');
  control.select('two');
  assert.equal(await control.command('pitch',{pitch_semitones:1,target:pressed}),'stale');
  control.select('one'); receive(tv({entry_id:'L',job_id:'jb'},{id:'one'}),tv({},{id:'two'}));
  assert.equal(await control.command('pitch',{pitch_semitones:1,target:pressed}),'stale'); // The song changed.
  receive(tv({},{id:'one',session:'s2'}),tv({},{id:'two'}));
  assert.equal(await control.command('pitch',{pitch_semitones:1,target:pressed}),'stale'); // Another tab took over.
  assert.deepEqual(sent,[]);
});

test('a remote pauses a display waiting for the next song, and sees when every song was skipped', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  const {control,receive,tv,sent}=remoteControl();
  receive(tv({phase:'paused',entry_id:null,job_id:null}));
  assert.equal(control.allSkipped,false);
  receive(tv({phase:'waiting',entry_id:null,job_id:null,all_skipped:true}));
  assert.equal(control.allSkipped,true);
  // The button shows pause while the display means to play on, so it pauses.
  assert.equal(control.toggleAction(),'pause');
  void control.command(control.toggleAction()); await settled();
  assert.deepEqual(sent[0],{path:'/v1/remote/displays/tv/commands',command_id:'c1',session:'s1',selection:1,revision:0,action:'pause'});
  receive(tv({phase:'paused',playing:false,entry_id:null,job_id:null,all_skipped:true},{results:[{command_id:'c1',status:'applied'}]}));
  assert.equal(control.toggleAction(),'play');
  // A display whose media failed to load still means to play, but its button retries.
  receive(tv({phase:'error',playing:true}));
  assert.equal(control.state.playing,false); assert.equal(control.toggleAction(),'play');
  receive(tv({intro_start:18}));
  void control.command('skip_intro',{entry_id:'a'}); await settled();
  assert.deepEqual(sent[1],{path:'/v1/remote/displays/tv/commands',command_id:'c2',session:'s1',selection:1,revision:0,action:'skip_intro',entry_id:'a'});
  assert.equal(control.position(),18);
  t.mock.timers.tick(3000);
});

test('changing a remote role reopens the room stream and delivers its extra events', () => {
  const streams=[], got=[]; let role={};
  class Stream extends EventTarget { close() { this.closed=true; } }
  const events=new RoomEvents(()=>{},()=>{},url=>{ const stream=new Stream(); stream.url=url; streams.push(stream); return stream; },()=>0,
    {query:()=>role,events:{remote_command:value=>got.push(value)}});
  try {
    events.connect('job'); events.connect('job'); assert.equal(streams.length,1);
    assert.equal(streams[0].url,'/v1/room/events?job_id=job');
    role={display_session:'tab'}; events.connect('job'); assert.equal(streams.length,2); assert.equal(streams[0].closed,true);
    assert.equal(streams[1].url,'/v1/room/events?display_session=tab&job_id=job');
    const data=JSON.stringify({id:1});
    streams[0].dispatchEvent(new MessageEvent('remote_command',{data}));
    streams[1].dispatchEvent(new MessageEvent('remote_command',{data}));
    streams[1].dispatchEvent(new MessageEvent('room',{data:JSON.stringify({entries:[]})}));
    assert.deepEqual(got,[{id:1}]);
    role={display_session:'next'}; events.connect('job'); assert.equal(streams.length,3);
  } finally { events.close(); }
});
