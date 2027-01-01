"""Force-align lyrics to vocal audio without video or external subtitle times."""

import argparse
import hashlib
import inspect
import json
import time
from collections.abc import Iterable
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import numpy as np
import regex
import soundfile as sf
import stable_whisper
import torch
import whisper
from scipy.ndimage import binary_closing
from stable_whisper import timing as whisper_timing
from whisper.timing import dtw_cpu

from local_asr import alignment_language
from lyric_progress import map_words
from stage_cache import file_digest, keep_in_host
from stage_progress import progress_items, report_progress
from subtitles import lyric_cues, normalized, presentation_cues, write_captions

SCRIPT_BOUNDARY = regex.compile(
    r'(?<=[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}ー])(?=\p{Latin})|'
    r'(?<=\p{Latin})(?=[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}ー])')


def sha(path):
    return file_digest(path)


def json_number(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Cannot serialize {type(value).__name__}')


def align_candidate(align, *args, **kwargs):
    """Treat stable-ts's empty attention window as an unusable candidate."""
    try:
        return align(*args, **kwargs)
    except RuntimeError as error:
        if str(error) != 'selected index k out of range':
            raise  # Resource failures and unexpected model errors stay fatal.
        raise ValueError(f'Unusable alignment window: {error}') from error


def valid_recovery(candidate, lines, duration):
    if candidate is None or [normalized(''.join(w['word'] for w in s['words']))
            for s in candidate['segments']] != [normalized(line) for line in lines]:
        return False
    units = [dict(text=w['word'], start=w['start'], end=w['end'])
             for s in candidate['segments'] for w in s['words'] if normalized(w['word'])]
    if not units or any(not np.isfinite([u['start'], u['end']]).all() or
                       not 0 <= u['start'] < u['end'] <= duration+.001 for u in units):
        return False
    if any(a['start'] >= b['start'] for a, b in zip(units, units[1:])):
        return False
    try:
        presentation_cues(lyric_cues(lines, units, duration), duration, lead=0, tail=0, bridge_gap=0)
    except ValueError:
        return False
    return True


def recover_changed_text(result, lines, duration, realign, *, align=None, language='English'):
    """Retry a malformed alignment, never edit its words to fit the lyrics."""
    expected = [normalized(line) for line in lines]

    def matches(candidate):
        return candidate is not None and [normalized(''.join(w['word'] for w in s['words']))
                for s in candidate['segments']] == expected

    if matches(result):
        return result, None
    original = result
    local = []
    if align is not None and len(result['segments']) == len(lines):
        block = recover_unresolved_lines(dict(range=[0, len(lines)], context=[0, len(lines)],
            source_range=[0., duration], result=result), lines, duration, language, align)
        result, local = block['result'], block.get('line_recoveries', [])
        if matches(result):
            return result, dict(original_result=original, retry_result=result,
                accepted=True, method='local text recovery', local_recoveries=local)
    candidate = realign()
    report = dict(original_result=original, retry_result=candidate, accepted=False,
                  method='dynamic attention heads without inter-line gap padding', local_recoveries=local)
    if valid_recovery(candidate, lines, duration):
        report['accepted'] = True
        return candidate, report
    return result, report


def recover_unresolved_block(block, lines, anchors, duration, align):
    """Retry wholly untimed lines with another neighbour and no speech-duration cap."""
    if block['result']['segments'] and all(any(w['end'] > w['start'] for w in s['words'] if normalized(w['word']))
           for s in block['result']['segments']):
        return block
    left, right = block['context']
    begin, end = block['source_range']
    if anchors:
        if left and anchors[left-1]['status'] == 'candidate':
            left -= 1
            begin = min(begin, max(0., anchors[left]['start']-.6))
        if right < len(lines) and anchors[right]['status'] == 'candidate':
            end = max(end, min(duration, anchors[right]['end']+.6))
            right += 1
    candidate = align(begin, end, '\n'.join(lines[left:right]),
                      max_word_dur=None, word_dur_factor=None, gap_padding=None)
    accepted = valid_recovery(candidate, lines[left:right], end-begin)
    report = dict(original_context=block['context'], original_source_range=block['source_range'],
                  original_result=block['result'], context=[left, right], source_range=[begin, end],
                  retry_result=candidate, accepted=accepted)
    block: dict[str, Any] = dict(block, unresolved_recovery=report)
    if accepted:
        block.update(context=[left, right], source_range=[begin, end], result=candidate)
    return block


def recover_unresolved_lines(block, lines, duration, language, align, max_attempts=8, *, isolated=False, localize=None):
    """Re-align only broken runs inside their measured neighbouring phrases."""
    from lyric_progress import partial_alignment_cues
    first, stop = block['context']
    if len(block['result']['segments']) != stop-first:
        return dict(block, line_recoveries=[dict(accepted=False, reason='segment_count_mismatch')])
    result = deepcopy(block)
    cues = partial_alignment_cues(lines, [result], duration, language)
    bad = [i for i in range(*block['range']) if cues[i]['status'] != 'candidate']
    reports, attempts = [], 0
    while bad:
        begin_line = bad.pop(0)
        end_line = begin_line+1
        while bad and bad[0] == end_line:
            bad.pop(0)
            end_line += 1
        left = begin_line-1 if begin_line > first and cues[begin_line-1]['status'] == 'candidate' else begin_line
        right = end_line+1 if end_line < stop and cues[end_line]['status'] == 'candidate' else end_line
        begin = max(block['source_range'][0], cues[left]['start']-.6) if left < begin_line else block['source_range'][0]
        end = min(block['source_range'][1], cues[right-1]['end']+.6) if right > end_line else block['source_range'][1]
        call_left, call_right = (begin_line, end_line) if isolated else (left, right)
        if isolated:
            begin = cues[left]['end'] if left < begin_line else block['source_range'][0]
            end = cues[right-1]['start'] if right > end_line else block['source_range'][1]
        report: dict[str, Any] = dict(lines=[begin_line+1, end_line], context=[call_left, call_right],
                      source_range=[begin, end], accepted=False, isolated=isolated)
        reports.append(report)
        has_neighbour = left < begin_line or right > end_line
        if isolated and (end-begin > 45 or not has_neighbour):
            # A long intro/outro must not discard localization already paid
            # for. Reuse independent text anchors only as a narrower search
            # window, still inside the preserved neighbouring phrase bounds.
            for localization in reversed(block.get('asr_localizations', [])):
                first_anchor, stop_anchor = localization.get('context', (0, 0))
                if not first_anchor <= begin_line < end_line <= stop_anchor:
                    continue
                anchors = localization.get('anchors', [])[begin_line-first_anchor:end_line-first_anchor]
                if (len(anchors) != end_line-begin_line or
                        any(a['status'] != 'candidate' for a in (anchors[0], anchors[-1]))):
                    continue
                located = [a for a in anchors if a['status'] == 'candidate']
                # Only the edges must be independently located: missing
                # interior anchors are what this bounded realignment repairs.
                if (any(normalized(a['text']) != normalized(line)
                        for a, line in zip(anchors, lines[begin_line:end_line])) or any(
                        not np.isfinite([a['start'], a['end']]).all() or
                        not begin <= a['start'] < a['end'] <= end for a in located) or
                        any(a['start'] >= b['start'] for a, b in zip(located, located[1:]))):
                    continue
                low, high = max(begin, anchors[0]['start']-.6), min(end, max(a['end'] for a in located)+.6)
                if high-low > 45:
                    # A contiguous failure can span several real phrases and
                    # an instrumental. Split at an independently located gap;
                    # each piece still uses the same retry budget and checks.
                    cuts = []
                    for cut in range(1, len(anchors)):
                        if any(a['status'] != 'candidate' for a in anchors[cut-1:cut+1]):
                            continue
                        prefix_end = max(a['end'] for a in anchors[:cut] if a['status'] == 'candidate')
                        gap = anchors[cut]['start']-prefix_end
                        if gap >= 0 and 0 < min(end, prefix_end+.6)-low <= 45:
                            cuts.append((gap, cut, min(end, anchors[cut]['start'], prefix_end+.6)))
                    if cuts:
                        _, cut, high = max(cuts)
                        original_stop = end_line
                        end_line = call_right = right = begin_line+cut
                        bad[:0] = range(end_line, original_stop)
                        anchors = anchors[:cut]
                        report.update(lines=[begin_line+1, end_line], context=[call_left, call_right],
                                      split_from_lines=[begin_line+1, original_stop])
                if 0 < high-low <= 45:
                    report.update(unlocalized_range=[begin, end], search_anchors=deepcopy(anchors))
                    begin, end = low, high
                    report['source_range'] = [begin, end]
                    break
        if not has_neighbour and 'search_anchors' not in report:
            report['reason'] = 'no_measured_neighbour'
            continue
        if not 0 <= begin < end <= duration+.001 or end-begin > 45:
            report['reason'] = 'requires_coarse_localization'
            continue
        if attempts >= max_attempts:
            report['reason'] = 'local_retry_budget_exhausted'
            continue
        attempts += 1
        try:
            candidate = align_candidate(align, begin, end, '\n'.join(lines[call_left:call_right]),
                              gap_padding=None, dynamic_heads=True,
                              max_word_dur=None, word_dur_factor=None, detect_language=not isolated)
        except ValueError as error:
            report.update(reason='local_alignment_failed', error=str(error))
            continue
        report['result'] = candidate
        if isolated and localize is not None and not valid_recovery(candidate, lines[call_left:call_right], end-begin):
            # Repeated syllables can collapse the attention path even in an
            # isolated crop. Use a different acoustic decoder on the same text
            # and bounds, preferring the original mix over a separated view.
            try:
                evidence = localize(begin, end, '\n'.join(lines[call_left:call_right]))
                report['acoustic_fallback'] = evidence
                for view_index in reversed(range(len(evidence['views']))):
                    view = evidence['views'][view_index]
                    alternate = acoustic_segments(lines[call_left:call_right], view, begin, end)
                    if alternate is not None:
                        report['acoustic_result'] = candidate = alternate
                        report['acoustic_selected_view'] = view_index
                        break
            except ValueError as error:
                report['acoustic_error'] = str(error)
        if not valid_recovery(candidate, lines[call_left:call_right], end-begin):
            report['reason'] = 'invalid_acoustic_result'
            continue
        replacement = deepcopy(candidate['segments'][begin_line-call_left:end_line-call_left])
        for segment in replacement:
            for word in segment['words']:
                for key in ('start', 'end'):
                    word[key] = round(word[key]+begin-block['source_range'][0], 3)
            segment.update(start=segment['words'][0]['start'], end=segment['words'][-1]['end'])
        updated = deepcopy(result)
        updated['result']['segments'][begin_line-first:end_line-first] = replacement
        proposed = partial_alignment_cues(lines, [updated], duration, language)
        try:
            # Context is read-only. A retry must fit the original neighbouring
            # timings rather than moving an already usable phrase out of its way.
            presentation_cues(proposed[left:right], duration, lead=0, tail=0, bridge_gap=0)
            words = [w for cue in proposed[left:right] for w in cue['units']]
            if any(a['start'] >= b['start'] for a, b in zip(words, words[1:])):
                raise ValueError('word_order_conflict')
        except (KeyError, ValueError):
            report['reason'] = 'conflicts_with_preserved_neighbours'
            continue
        report.update(accepted=True, original_segments=result['result']['segments'][begin_line-first:end_line-first])
        result, cues = updated, proposed
    if reports:
        result['line_recoveries'] = result.get('line_recoveries', [])+reports
    return result


def acoustic_segments(lines, units, begin, end):
    """Adapt measured acoustic units to the shared, text-preserving contract."""
    text = '\n'.join(lines)
    if any(u['text'] != text[u['first']:u['stop']] for u in units):
        return None
    segments, offset = [], 0
    for line in lines:
        words = [dict(word=u['text'], start=u['start']-begin, end=u['end']-begin, probability=None)
                 for u in units if offset <= u['first'] < u['stop'] <= offset+len(line)]
        segments.append(dict(text=line, words=words))
        offset += len(line)+1
    candidate = dict(segments=segments)
    return candidate if valid_recovery(candidate, lines, end-begin) else None


def recover_with_local_asr(block, lines, audio, language, recognize, align, *,
                          force_global=False, max_alignment_attempts=24, recovery_contexts=None, localize=None,
                          align_original=None, recognize_original=None, _revisited_conflicts: Iterable[int]=()):
    """Use recognition only to locate failed lyrics, never as replacement text."""
    from anchors_from_asr import (
        anchors_from_words,
        combine_anchor_views,
        observed_context,
        phrase_conflict,
    )
    from lyric_progress import partial_alignment_cues
    if localize is not None:
        acoustic_cache, acoustic_request = {}, localize
        def localize(begin, end, text):
            key = (begin, end, text)
            if key not in acoustic_cache:
                try:
                    acoustic_cache[key] = acoustic_request(begin, end, text)
                except ValueError as error:
                    acoustic_cache[key] = error
            result = acoustic_cache[key]
            if isinstance(result, ValueError):
                raise result
            return result
    duration = len(audio)/16000
    cues = partial_alignment_cues(lines, [block], duration, language)
    bad = {i for i in range(*block['range']) if cues[i]['status'] != 'candidate'}
    unanchored = set(bad)
    first, stop = block['context']
    if len(block['result']['segments']) != stop-first:
        return block
    for i in range(*block['range']):
        # Merging a zero-duration word makes a drawable fallback, not evidence
        # that the sentence is in the right passage. Check the raw alignment
        # before that merge can hide a partial collapse into spoken dialogue.
        segment = block['result']['segments'][i-first]
        words = [w for w in segment['words'] if normalized(w['word'])]
        compressed = len(words) >= 4 and sum(w['end']-w['start'] < .015 for w in words) > len(words)/2
        if compressed:
            unanchored.add(i)
        if compressed or not valid_recovery(dict(segments=[segment]), [lines[i]],
                                            block['source_range'][1]-block['source_range'][0]):
            bad.add(i)
        if i > block['range'][0] and all(cues[j]['status'] == 'candidate' for j in (i-1, i)):
            try:
                presentation_cues(cues[i-1:i+1], duration, lead=0, tail=0, bridge_gap=0)
            except ValueError:
                bad.update((i-1, i))  # Complete words can still occupy the wrong repeated passage.
                unanchored.update((i-1, i))
    # Attention can place a perfectly complete sentence inside an instrumental
    # gap. Reuse the aligner's own activity map to request localization; silence
    # alone neither invalidates lyrics nor supplies replacement timestamps.
    quiet = set()
    gaps = [(g['start']+block['source_range'][0], g['end']+block['source_range'][0])
            for g in (block['result'].get('nonspeech_sections') or []) if g['end']-g['start'] >= 1.]
    for i in range(*block['range']):
        cue = cues[i]
        if cue['status'] == 'candidate' and cue['end']-cue['start'] >= 1.:
            overlap = sum(max(0., min(end, cue['end'])-max(begin, cue['start'])) for begin,end in gaps)
            if overlap >= .8*(cue['end']-cue['start']):
                quiet.add(i)
    if not bad and not quiet:
        return block
    # Widespread collapse makes the old neighbouring times unsafe as anchors.
    # Otherwise recognize just the failed run plus its two neighbouring lines.
    windows, remaining = [], sorted(bad | quiet)
    while remaining:
        left = remaining.pop(0)
        right = left+1
        while remaining and remaining[0] == right:
            remaining.pop(0)
            right += 1
        left = left-1 if left > first else left
        right = right+1 if right < stop else right
        begin = max(0., cues[left]['start']-.6) if cues[left]['status'] == 'candidate' else 0.
        end = min(duration, cues[right-1]['end']+.6) if cues[right-1]['status'] == 'candidate' else duration
        windows.append((left, right, begin, end))
    # Scattered partial word failures do not invalidate the song's anchors.
    # Keep them local even when many lines contain a missing token.
    global_recovery = force_global or bool(quiet) or len(unanchored) >= max(4, (stop-first+4)//5)
    def supports_anchor(cue, anchor):
        return (cue['status'] == 'candidate' and
                not phrase_conflict(cue, anchor, fragments=not global_recovery) and
                cue['end'] >= anchor['start']-2 and cue['start'] <= anchor['end']+2)
    untimed = {i for i in bad if cues[i]['status'] == 'unresolved_timing'}
    if global_recovery:
        windows = [(first, stop, block['source_range'][0], block['source_range'][1])]
    else:
        windows.sort(key=lambda window: not untimed.intersection(range(window[0], window[1])))
    result, reports, budget = deepcopy(block), [], max_alignment_attempts
    contexts = [] if recovery_contexts is None else recovery_contexts
    needs_relocation = False
    newly_conflicting = set()
    revisited = set(_revisited_conflicts)
    for left, right, begin, end in windows[:8]:
        report: dict[str, Any] = dict(context=[left, right], source_range=[begin, end], global_localization=global_recovery,
                      accepted_lines=[], attempts=[], activity_screened_lines=sorted(i+1 for i in quiet))
        reports.append(report)
        if needs_relocation and not untimed.intersection(range(left, right)):
            report['reason'] = 'deferred_until_missing_lines_are_located'
            continue
        # A long interlude does not invalidate neighbouring lyric anchors.
        # recognize_audio covers the recording in bounded overlapping chunks;
        # its full duration is not a single model window. Recovered phrase
        # bounds still narrow the separately budgeted acoustic alignment.
        if not 0 <= begin < end <= duration:
            report['reason'] = 'invalid_localization_range'
            continue
        try:
            response = recognize(begin, end)
        except ValueError as error:
            report.update(reason='recognition_failed', error=str(error))
            continue
        report['recognition'] = response
        words = recognized_words(begin, response, end)
        if not global_recovery:
            # The old time window may actually contain earlier/later lyrics.
            # Include those independently heard full phrases before deciding
            # which neighbours can safely remain untouched.
            cf, cs = observed_context(lines[first:stop], words, language, left-first, right-first)
            left, right = first+cf, first+cs
            report['context'] = [left, right]
        anchors = anchors_from_words(lines[left:right], words, language, allow_missing=True)
        if recognize_original is not None and budget > 0 and any(
                a['status'] != 'candidate' and cues[left+i]['status'] == 'candidate'
                for i,a in enumerate(anchors)):
            # A separated voice can erase another singer or a language switch.
            # Compare the original recording before spending alignment retries
            # around plausible but unverified times. Truly untimed lines still
            # use the cheaper bounded recovery below. Keep both observations.
            budget -= 1
            try:
                alternate = recognize_original(begin, end)
                alternate_words = recognized_words(begin, alternate, end)
                if not global_recovery:
                    cf, cs = observed_context(lines[first:stop], alternate_words, language, left-first, right-first)
                    left, right = first+cf, first+cs
                    report['context'] = [left,right]
                    anchors = anchors_from_words(lines[left:right], words, language, allow_missing=True)
                alternate_anchors = anchors_from_words(lines[left:right], alternate_words, language, allow_missing=True)
                combined = combine_anchor_views([anchors, alternate_anchors])
                support = lambda rows: sum(a['matched_fraction']*len(a['text']) for a in rows)
                other = alternate
                if support(alternate_anchors) > support(anchors):
                    other, response, words, anchors = response, alternate, alternate_words, alternate_anchors
                    report.update(recognition=response, recognition_source='original')
                anchors = combined
                report['anchor_view_sources'] = ['vocals', 'original']
                reports.append(dict(context=[left,right], source_range=[begin,end], recognition=other,
                    reason='alternate_recognition_observation', accepted_lines=[], attempts=[]))
            except ValueError as error:
                report['original_recognition_error'] = str(error)
        if global_recovery:
            report['recognition_anchors'] = anchors
            anchors = recovery_anchors(anchors)
        report['anchors'] = anchors
        if not any(a['status'] == 'candidate' for a in anchors):
            report['reason'] = 'insufficient_recognition_support'
            if not global_recovery and untimed.intersection(range(left, right)):
                needs_relocation = True
            continue
        targets = bad.intersection(range(left, right))
        # A local crop also observes its neighbouring phrases. A superficially
        # valid neighbour is not read-only when the complete phrase was heard
        # elsewhere in that same crop. Partial/ambiguous text is not evidence
        # against it, and recognition never supplies the replacement timing.
        mislocalized = {i+left for i, a in enumerate(anchors)
            if cues[i+left]['status'] == 'candidate' and phrase_conflict(cues[i+left], a, fragments=not global_recovery)}
        if global_recovery:
            # Only independently matched phrases can contradict existing
            # timing, directly or through their neighbours. An ambiguous
            # short match may help find an untimed line, but cannot crop away
            # already aligned singing on either side.
            independent = lambda a: a['status'] == 'candidate' and a.get('match_basis') in (
                'complete_phrase', 'complete_clause')
            for i, anchor in enumerate(anchors):
                if anchor['status'] == 'candidate' or cues[i+left]['status'] != 'candidate':
                    continue
                before = [a for a in anchors[:i] if independent(a)]
                after = [a for a in anchors[i+1:] if independent(a)]
                if before and after and (cues[i+left]['start'] < before[-1]['start']-2 or
                                         cues[i+left]['end'] > after[0]['end']+2):
                    mislocalized.add(i+left)
        targets.update(mislocalized)
        bad.update(mislocalized)
        # A localized phrase with a missing token still has usable neighbours.
        # Leave those times to phonetic refinement instead of realigning the
        # whole sentence just because its display fallback merged one word.
        located_partial = {i for i in targets-unanchored-mislocalized
            if anchors[i-left]['status']=='candidate' and cues[i]['status']=='candidate'
            and max(cues[i]['start'],anchors[i-left]['start']) <
                min(cues[i]['end'],anchors[i-left]['end'])}
        targets.difference_update(located_partial)
        bad.difference_update(located_partial)
        revisited.update(targets)
        report['contradicted_lines'] = sorted(i+1 for i in mislocalized)
        proposed, replaced = deepcopy(result), []
        try:
            blocks = alignment_blocks(anchors, audio)
        except ValueError:
            report['reason'] = 'invalid_recognition_anchors'
            continue
        priority = lambda b: not untimed.intersection(range(b[0]+left, b[1]+left))
        blocks.sort(key=priority)
        relocalized = set()
        primary_predictions, tried_cores = {}, set()
        for block_index, (start, stop_line, cf, cs, ab, ae) in enumerate(blocks):
            selected = targets.intersection(range(start+left, stop_line+left))
            # The recognizer only observed this crop. Missing edge anchors
            # must not turn a local repair into a search through other verses.
            ab, ae = max(ab, begin), min(ae, end)
            if selected and global_recovery:
                # An unrecognized run can drift together while every old line
                # remains superficially valid. Repair its shared acoustic core;
                # independently recognized neighbouring lines stay read-only.
                selected.update(i+left for i in range(start, stop_line) if anchors[i]['status'] != 'candidate')
            if ae-ab > 45 and all(anchors[i]['status'] == 'candidate' for i in (start, stop_line-1)):
                # A long neighbouring intro must not suppress an otherwise
                # well-localized verse. Its core still needs acoustic alignment.
                cf, cs = start, stop_line
                ab, ae = max(0., anchors[cf]['start']-.6), min(duration, anchors[cs-1]['end']+.6)
            if ae-ab > 90 and anchors[start]['status'] != 'candidate' and anchors[stop_line-1]['status'] != 'candidate':
                # Search an untimed opening/ending near its one measured
                # neighbour, with the same budget as internal runs. A shorter
                # edge-only cap can crop away a verse after an instrumental.
                # The crop is a search bound, never a lyric time.
                if cf == start and cs > stop_line:
                    ab = max(ab, ae-90)
                elif cf < start and cs == stop_line:
                    ae = min(ae, ab+90)
            if not selected:
                continue
            region = (start, stop_line, cf, cs, ab, ae)
            attempt: dict[str, Any] = dict(lines=[start+left+1, stop_line+left], context=[cf+left, cs+left], source_range=[ab, ae])
            report['attempts'].append(attempt)
            # Independent anchors can enclose a verse plus an instrumental
            # gap. Charge longer windows to the same total work budget instead
            # of silently skipping every unresolved verse longer than 45 s.
            cost = 2 if ae-ab > 45 else 1
            cached_primary = region in primary_predictions
            if not 0 < ae-ab <= 90 or (budget < cost and not cached_primary):
                attempt['reason'] = 'window_exceeds_limit' if not 0 < ae-ab <= 90 else 'local_retry_budget_exhausted'
                continue
            if cached_primary:
                candidate = primary_predictions.pop(region)
                attempt['reused_primary_prediction'] = True
            else:
                budget -= cost
                tried_cores.add((start, stop_line))
                try:
                    candidate = align_candidate(align, ab, ae, '\n'.join(lines[cf+left:cs+left]), gap_padding=None,
                                      dynamic_heads=True, max_word_dur=None, word_dur_factor=None, detect_language=True)
                except ValueError as error:
                    attempt['error'] = str(error)
                    candidate = None
            attempt['result'] = candidate
            if (localize is not None and budget >= 2 and
                    any(anchors[i]['status'] != 'candidate' for i in range(start, stop_line)) and
                    not valid_recovery(candidate, lines[cf+left:cs+left], ae-ab)):
                # Missing recognition is not missing singing. Locate the known
                # text in both audio views before repeated attention retries
                # spend the budget. These bounds only schedule new alignment.
                budget -= 2
                try:
                    evidence = localize(ab, ae, '\n'.join(lines[cf+left:cs+left]))
                    attempt['acoustic_search'] = evidence
                    located = acoustic_line_anchors(lines[cf+left:cs+left], evidence['views'], ab, ae)
                    recovered = [i for i in range(start, stop_line)
                        if anchors[i]['status'] != 'candidate' and located[i-cf]['status'] == 'candidate']
                    if recovered:
                        refined = list(anchors)
                        for i in recovered:
                            refined[i] = located[i-cf]
                        narrowed = [b for b in alignment_blocks(refined, audio)
                                    if b[0] < stop_line and b[1] > start]
                        anchors[:] = refined
                        blocks[block_index+1:] = sorted(narrowed+blocks[block_index+1:], key=priority)
                        continue
                except ValueError as error:
                    attempt['acoustic_search_error'] = str(error)
            if (not valid_recovery(candidate, lines[cf+left:cs+left], ae-ab) and
                    any((a,b) not in tried_cores and targets.intersection(range(a+left,b+left))
                        and any(anchors[i]['status'] == 'candidate' for i in range(a,b))
                        for a,b,*_ in blocks[block_index+1:])):
                # Give other located regions their basic attempt before one
                # hard passage consumes the budget. Already narrowed searches
                # still take priority over other wholly unlocated regions.
                primary_predictions[region] = candidate
                blocks.append(region)
                attempt['fallbacks_deferred'] = True
                continue
            if (align_original is not None and budget >= cost and
                    not valid_recovery(candidate, lines[cf+left:cs+left], ae-ab)):
                # Separation can suppress a real choir/quiet voice. Change the
                # audio view within the same known bounds, not the lyric text.
                budget -= cost
                try:
                    alternate = align_candidate(align_original, ab, ae, '\n'.join(lines[cf+left:cs+left]),
                        gap_padding=None, dynamic_heads=True, max_word_dur=None, word_dur_factor=None, detect_language=True)
                    accepted = valid_recovery(alternate, lines[cf+left:cs+left], ae-ab)
                    attempt['original_mix_alignment'] = dict(result=alternate, accepted=accepted)
                    if accepted:
                        candidate = alternate
                except ValueError as error:
                    attempt['original_mix_alignment'] = dict(error=str(error), accepted=False)
            if (localize is not None and budget >= 2 and
                    all(anchors[i]['status'] == 'candidate' for i in range(start, stop_line)) and
                    not valid_recovery(candidate, lines[cf+left:cs+left], ae-ab)):
                # Recognition already located this passage. A second acoustic
                # decoder can recover collapsed attention without rediscovering
                # the lyrics or searching through another repetition.
                budget -= 2
                try:
                    evidence = localize(ab, ae, '\n'.join(lines[cf+left:cs+left]))
                    attempt['acoustic_fallback'] = evidence
                    best_support = 0
                    for view_index in reversed(range(len(evidence['views']))):
                        alternate = acoustic_segments(lines[cf+left:cs+left], evidence['views'][view_index], ab, ae)
                        if alternate is not None:
                            part = dict(range=[cf+left, cs+left], context=[cf+left, cs+left],
                                        source_range=[ab, ae], result=alternate)
                            alternate_cues = partial_alignment_cues(lines, [part], duration, language)
                            supported = {i for i in selected if supports_anchor(alternate_cues[i], anchors[i-left])}
                            attempt.setdefault('acoustic_view_support', []).append(
                                dict(view=view_index, lines=sorted(i+1 for i in supported)))
                            # A complete word sequence can still occupy the wrong
                            # phrase. Check location before discarding another view.
                            if len(supported) > best_support:
                                candidate, best_support = alternate, len(supported)
                                attempt['acoustic_selected_view'] = view_index
                            if best_support == len(selected):
                                break
                except ValueError as error:
                    attempt['acoustic_error'] = str(error)
            if (budget >= cost+1 and
                    region not in relocalized and
                    all(anchors[i]['status'] != 'candidate' for i in range(start, stop_line)) and
                    (not global_recovery or ab > begin+.001 or ae < end-.001) and
                    not valid_recovery(candidate, lines[cf+left:cs+left], ae-ab)):
                # A recognition pass can skip a quiet verse. Revisit
                # only its independently bounded region before forcing text
                # through the same failed attention path again.
                relocalized.add(region)
                budget -= 1
                regional: dict[str, Any] = dict(context=[cf+left, cs+left], source_range=[ab, ae])
                attempt['regional_localization'] = regional
                try:
                    response = report['recognition'] if (ab, ae) == (begin, end) else recognize(ab, ae)
                    local = recovery_anchors(anchors_from_words(lines[cf+left:cs+left],
                        recognized_words(ab, response, ae), language, allow_missing=True))
                    regional.update(recognition=response, anchors=local)
                    missing = [i for i in range(start, stop_line) if local[i-cf]['status'] != 'candidate']
                    if missing and localize is not None and budget >= cost+2:
                        # Recognition may omit real words. A second aligner can
                        # locate the supplied text without inventing a transcript.
                        # Its two audio views only narrow the next search window.
                        budget -= 2
                        try:
                            evidence = localize(ab, ae, '\n'.join(lines[cf+left:cs+left]))
                            regional['acoustic_localization'] = evidence
                            located = acoustic_line_anchors(lines[cf+left:cs+left], evidence['views'], ab, ae)
                            regional['acoustic_anchors'] = located
                            local = list(local)
                            for i in missing:
                                if located[i-cf]['status'] == 'candidate':
                                    local[i-cf] = located[i-cf]
                        except ValueError as error:
                            regional['acoustic_error'] = str(error)
                    chunks = int(np.ceil((ae-ab)/20))
                    if (ae-ab > 30 and budget >= chunks+cost and
                            any(local[i-cf]['status']!='candidate' for i in range(start, stop_line))):
                        # Revisit only an incompletely located region. Keep
                        # existing anchors when short recognition misses them.
                        budget -= chunks
                        words, views = recognize_in_windows(recognize, ab, ae, chunks)
                        narrowed = recovery_anchors(anchors_from_words(lines[cf+left:cs+left],
                            words, language, allow_missing=True))
                        local = [new if new['status']=='candidate' else old for old,new in zip(local,narrowed)]
                        regional.update(overlapping_recognition=views, anchors=local)
                    if (recognize_original is not None and budget >= chunks+cost and
                            any(local[i-cf]['status']!='candidate' for i in range(start, stop_line))):
                        # A separated view can hide quiet singing or favour
                        # introductory speech. Search the same bounded region
                        # in the original mix, keeping already measured anchors.
                        budget -= chunks
                        words, views = recognize_in_windows(recognize_original, ab, ae, chunks)
                        narrowed = recovery_anchors(anchors_from_words(lines[cf+left:cs+left],
                            words, language, allow_missing=True))
                        local = [new if old['status']!='candidate' and new['status']=='candidate' else old
                                 for old,new in zip(local,narrowed)]
                        regional.update(original_mix_recognition=views, anchors=local)
                    recovered = [i for i in range(start, stop_line) if local[i-cf]['status'] == 'candidate']
                    if recovered:
                        refined = list(anchors)
                        for i in recovered:
                            refined[i] = local[i-cf]
                        refined_blocks = alignment_blocks(refined, audio)
                        anchors[:] = refined
                        targets.update(range(start+left, stop_line+left))
                        # Preserve missing-line priority after splitting too.
                        # Other refinements follow regions already waiting.
                        narrowed = [b for b in refined_blocks
                            if b[0] < stop_line and b[1] > start]
                        pending = ([b for b in narrowed if not priority(b)]+blocks[block_index+1:]
                                   +[b for b in narrowed if priority(b)])
                        blocks[block_index+1:] = sorted(pending, key=priority)
                        continue
                except ValueError as error:
                    regional['error'] = str(error)
            if candidate is None:
                continue
            if any(not np.isfinite([w['start'], w['end']]).all() or
                   not 0 <= w['start'] <= w['end'] <= ae-ab+.001
                   for s in candidate['segments'] for w in s['words']):
                continue
            part = dict(range=[start+left, stop_line+left], context=[cf+left, cs+left],
                        source_range=[ab, ae], result=candidate)
            fresh = partial_alignment_cues(lines, [dict(part, range=part['context'])], duration, language)
            supported = set()
            for i in range(cf+left, cs+left):
                cue, anchor = fresh[i], anchors[i-left]
                if cue['status'] != 'candidate':
                    continue
                if anchor['status'] == 'candidate':
                    if not supports_anchor(cue, anchor):
                        continue
                else:
                    before = [a for a in anchors[cf:i-left] if a['status'] == 'candidate']
                    after = [a for a in anchors[i-left+1:cs] if a['status'] == 'candidate']
                    low, high = before[-1]['start'] if before else ab, after[0]['end'] if after else ae
                    if not (before or after) or not low <= cue['start'] < cue['end'] <= high:
                        continue
                supported.add(i)
            if len(supported) == cs-cf and valid_recovery(candidate, lines[cf+left:cs+left], ae-ab):
                # A reusable context must meet the same independent location
                # checks as a direct replacement, not merely contain all text.
                contexts.append(dict(part, range=[start+left, start+left]))
            for i in sorted(selected & supported):
                segment = deepcopy(candidate['segments'][i-cf-left])
                for word in segment['words']:
                    for key in ('start', 'end'):
                        word[key] = round(word[key]+ab-block['source_range'][0], 3)
                segment.update(start=segment['words'][0]['start'], end=segment['words'][-1]['end'])
                proposed['result']['segments'][i-first] = segment
                replaced.append(i)
        def ordered(candidate):
            fresh = partial_alignment_cues(lines, [candidate], duration, language)
            usable = [c for c in fresh if c['status'] == 'candidate']
            try:
                presentation_cues(usable, duration, lead=0, tail=0, bridge_gap=0)
                units = [w for c in usable for w in c['units']]
                if any(a['start'] >= b['start'] for a, b in zip(units, units[1:])):
                    return None
            except ValueError:
                return None
            return fresh

        fresh = ordered(proposed)
        if fresh is None or any(fresh[i]['status'] != 'candidate' for i in range(*block['range'])):
            def reconcile(begin, end, text, **options):
                nonlocal budget
                if budget <= 0:
                    return None
                budget -= 1
                return align(begin, end, text, **options)
            try:
                _, selected, repairs = stitch_blocks(lines, [proposed, *contexts], duration, language,
                                                      reconcile if fresh is None else None)
                report['boundary_reconciliations'] = repairs
                for selected_block in selected:
                    for i in range(*selected_block['range']):
                        segment = deepcopy(selected_block['result']['segments'][i-selected_block['context'][0]])
                        if not segment['words']:
                            continue
                        offset = selected_block['source_range'][0]-block['source_range'][0]
                        for word in segment['words']:
                            for key in ('start', 'end'):
                                word[key] = round(word[key]+offset, 3)
                        segment.update(start=segment['words'][0]['start'], end=segment['words'][-1]['end'])
                        if segment['words'] != proposed['result']['segments'][i-first]['words']:
                            proposed['result']['segments'][i-first] = segment
                            replaced.append(i)
                fresh = ordered(proposed)
            except ValueError as error:
                report['boundary_error'] = str(error)
        if fresh is None:
            # Preserve recoveries elsewhere when a boundary cannot be repaired.
            # Conflicting candidates stay in diagnostics, not in playable cues.
            rejected = {}
            while fresh is None:
                candidates = [(i, c) for i, c in enumerate(partial_alignment_cues(lines, [proposed], duration, language))
                              if c['status'] == 'candidate']
                conflicts = {i for i, c in candidates if any(a['start'] >= b['start']
                             for a, b in zip(c['units'], c['units'][1:]))}
                for (i, a), (j, b) in zip(candidates, candidates[1:]):
                    try:
                        presentation_cues([a, b], duration, lead=0, tail=0, bridge_gap=0)
                        if a['units'][-1]['start'] >= b['units'][0]['start']:
                            raise ValueError('word_order_conflict')
                    except ValueError:
                        conflicts.update({i, j}-set(replaced) or {i, j})
                if not conflicts:
                    break
                discovered = conflicts-bad-revisited
                newly_conflicting.update(discovered)
                # Moving a phrase can reveal a previously invisible task.
                # Reserve a primary and alternate attempt for each new target;
                # a failed old target cannot replenish its own budget.
                budget += 2*len(discovered)
                for i in conflicts:
                    segment = proposed['result']['segments'][i-first]
                    rejected[i+1] = deepcopy(segment)
                    segment['words'] = []
                replaced = [i for i in replaced if i not in conflicts]
                bad.update(conflicts)
                fresh = ordered(proposed)
            report.update(reason='partial_recovery_with_unresolved_conflicts', unresolved_segments=rejected)
            if fresh is None:
                continue
        report.update(accepted_lines=sorted({i+1 for i in replaced}),
                      original_segments={i+1: result['result']['segments'][i-first] for i in replaced})
        result, cues = proposed, fresh
        bad.difference_update(replaced)
    if bad.intersection(unanchored | newly_conflicting) and (not global_recovery or newly_conflicting) and budget > 0:
        # Apparently valid neighbours can squeeze missing lyrics into a window
        # that never contained them. Broaden once, sharing the remaining budget.
        # A repaired phrase can also expose a new conflict with an old neighbour.
        # Revisit that changed context rather than ending with discarded lyrics.
        # Seeing a neighbour as context is not the same as selecting its repair.
        # Each newly invalidated line can trigger this only once. Its reserved
        # work cannot be consumed by the earlier, already completed targets.
        followup = recover_with_local_asr(result, lines, audio, language, recognize, align,
                                       force_global=True, max_alignment_attempts=budget, recovery_contexts=contexts,
                                       localize=localize, align_original=align_original,
                                       recognize_original=recognize_original,
                                       _revisited_conflicts=revisited | bad | newly_conflicting)
        reports.extend(followup.get('asr_localizations', []))
        # Correcting an already drawable phrase need not add a lyric line.
        # Keep validated timing repairs when every previously usable line
        # survives; equal counts must not hide losing a different line either.
        usable = lambda value: {i for i, c in enumerate(
            partial_alignment_cues(lines, [value], duration, language)) if c['status'] == 'candidate'}
        if not global_recovery or usable(followup) >= usable(result):
            result = followup
        else:
            reports.append(dict(reason='followup_lost_coverage', accepted_lines=[]))
    result['asr_localizations'] = reports
    result['recovery_contexts'] = contexts
    return result


def recover_recognition_timing(response, duration, recognize):
    """Re-decode damaged localization; final alignment still times each word."""
    def words(result):
        return [w for s in result.get('segments', []) for w in s.get('words') or []
                if normalized(w['word'])]

    if not any(not np.isfinite([w['start'], w['end']]).all() or
               not 0 <= w['start'] < w['end'] <= duration+.001 for w in words(response)):
        return response
    recovery = dict(reason='incomplete_word_timeline', original=response)
    try:
        alternative = recognize()
        observed = words(alternative)
        # ASR only supplies rough localization. Preserve residual zero-duration
        # words for the subsequent acoustic alignment; never fill their times.
        usable = (any(w['start'] < w['end'] for w in observed) and
                  all(np.isfinite([w['start'], w['end']]).all() and
                      0 <= w['start'] <= w['end'] <= duration+.001 for w in observed) and
                  all(a['start'] <= b['start'] for a,b in zip(observed, observed[1:])))
        recovery.update(alternative=alternative, accepted=usable,
                        untimed_words=sum(w['start']==w['end'] for w in observed))
    except ValueError as error:
        recovery.update(error=str(error), accepted=False)
    return dict(alternative if recovery['accepted'] else response, word_timing_recovery=recovery)


def recognized_words(begin, response, end):
    # Compression ratio measures repeated text, not whether singing occurred.
    # Real refrains can exceed speech-ASR's repetition threshold. These words
    # only locate supplied lyrics; acoustic alignment still supplies timings.
    words = [dict(w, start=w['start']+begin, end=w['end']+begin)
             for s in response.get('segments', [])
             if s.get('no_speech_prob', 0) < .6
             for w in s.get('words') or [] if np.isfinite([w['start'], w['end']]).all()
             and 0 <= w['start'] < w['end'] <= end-begin+.001]
    return words


def review_uncovered_lyrics(cues, word_views, language, duration, recognize):
    """Recheck a caption gap when observed words resemble substantial lyrics."""
    from anchors_from_asr import anchors_from_words, text_units
    lines = [c['text'] for c in cues]
    timed = [c for c in cues if c.get('status') == 'candidate']
    edges = [dict(start=0., end=0.), *timed, dict(start=duration, end=duration)]
    reviews = []
    for left, right in zip(edges, edges[1:]):
        begin, end = left['end'], right['start']
        low, high = max(0.,left['start']-.6), min(duration,right['end']+.6)
        if not begin < end or not 0 < high-low <= 90 or len(reviews) >= 8:
            continue
        supported = 0
        for words in word_views:
            inside = [w for w in words if w['end'] > begin+.001 and w['start'] < end-.001]
            if sum(len(text_units(w['word'],language)) for w in inside) < 24:
                continue
            anchors = anchors_from_words(lines,inside,language,allow_missing=True)
            supported = max(supported,sum(len(text_units(a['text'],language))*a['matched_fraction']
                for a in anchors if a['status']=='candidate' and a['matched_density']>=.8))
        if supported < 24:
            continue
        review = dict(context=[0,len(lines)],source_range=[low,high],gap=[begin,end],
                      reason='uncovered_lyric_review',matched_reference_units=supported,
                      accepted_lines=[],attempts=[])
        try:
            review['recognition'] = recognize(low,high)
        except ValueError as error:
            review['error'] = str(error)
        reviews.append(review)
    return reviews


def recognize_in_windows(recognize, begin, end, chunks):
    """Keep overlapping recognition context without interleaving its words."""
    words, reports = [], []
    edges = np.linspace(begin, end, chunks+1)
    for left, right in zip(edges, edges[1:]):
        start, stop = max(begin, left-5), min(end, right+5)
        report: dict[str, Any] = dict(source_range=[start, stop], retained_range=[left, right])
        reports.append(report)
        try:
            response = recognize(start, stop)
            report['recognition'] = response
            # A stretched boundary token from this window must not be sorted
            # back into the preceding window's already recognized phrase.
            previous_start = words[-1]['start'] if words else begin-1.
            observed = sorted(recognized_words(start, response, stop), key=lambda w: (w['start'], w['end']))
            words.extend(w for w in observed if left <= (w['start']+w['end'])/2 < right
                         and w['start'] > previous_start)
        except ValueError as error:
            report['error'] = str(error)
    return words, reports


def acoustic_line_anchors(lines, views, begin, end):
    """Use agreeing original/vocal phrase bounds as search hints, not captions."""
    text = '\n'.join(lines)
    if (len(views) != 2 or any(u['text'] != text[u['first']:u['stop']] or
                   not np.isfinite([u['start'], u['end']]).all() or
                   not begin <= u['start'] < u['end'] <= end for v in views for u in v)
            or any(a['start'] >= b['start'] for v in views for a,b in zip(v,v[1:]))):
        raise ValueError('Invalid acoustic localization evidence')
    anchors, offset = [], 0
    for line in lines:
        # Missing pronunciation coverage invalidates this line, not every
        # independently measured neighbouring phrase in the same model call.
        spans = [[u for u in v if offset <= u['first'] < u['stop'] <= offset+len(line)] for v in views]
        anchor = dict(text=line, start=None, end=None, status='unresolved_text')
        if all(s and normalized(''.join(u['text'] for u in s)) == normalized(line) for s in spans):
            starts, ends = [s[0]['start'] for s in spans], [s[-1]['end'] for s in spans]
            # One agreed first token cannot validate a phrase whose interior
            # drifts through unrelated speech. Compare corresponding onsets;
            # a sustained tail may differ between mixture and separated audio.
            # Keep its full union as search room,
            # never use either endpoint as a published word/phrase timing.
            if ([(u['first'],u['stop']) for u in spans[0]] == [(u['first'],u['stop']) for u in spans[1]] and
                    all(abs(a['start']-b['start']) <= .4 for a,b in zip(*spans))):
                anchor.update(start=min(starts), end=max(ends), status='candidate', source='dual_audio_acoustic_search')
        anchors.append(anchor)
        offset += len(line)+1
    return anchors


def recovery_anchors(recognized):
    """An omitted refrain makes its text match ambiguous, not its old time wrong."""
    anchors = deepcopy(recognized)
    repeats = {}
    for i, anchor in enumerate(anchors):
        repeats.setdefault(normalized(anchor['text']).casefold(), []).append(i)
    for indexes in repeats.values():
        if 0 < sum(anchors[i]['status'] == 'candidate' for i in indexes) < len(indexes):
            for i in indexes:
                anchors[i] = dict(anchors[i], status='ambiguous_repeat', start=None, end=None)
                anchors[i].pop('search_start', None)
    # Old alignment predictions remain available for reuse, but must never
    # become independent evidence for narrowing another line's search window.
    return anchors


def recover_skipped_repeats(result, duration, align):
    """Check a skipped repetition using both its gap and neighbouring phrases.

    Attention can skip an interior refrain and leave the last copy untimed.
    A gap is only a search window: accepted times come from acoustic alignment.
    """
    result = deepcopy(result)
    segments, reports = result['segments'], []
    first = 0
    while first < len(segments):
        stop = first+1
        while stop < len(segments) and normalized(segments[stop]['text']) == normalized(segments[first]['text']):
            stop += 1
        run = segments[first:stop]
        first = stop
        # Keep this bounded to one missing copy in an otherwise timed run.
        if len(run) < 3 or run[-1]['start'] != run[-1]['end'] or any(
                s['start'] >= s['end'] for s in run[:-1]):
            continue
        index = max(range(len(run)-2), key=lambda i: run[i+1]['start']-run[i]['end'])
        left, right = run[index:index+2]
        if left['end'] >= right['start'] or right['end']-left['start']+1.2 > 45:
            continue
        report: dict[str, Any] = dict(lines=[stop-len(run)+1, stop], gap=[left['end'], right['start']], accepted=False)
        reports.append(report)
        predictions = []
        for name, begin, end, count in (
                ('context', max(0., left['start']-.6), min(duration, right['end']+.6), 3),
                ('gap', max(0., left['end']-.3), min(duration, right['start']+.3), 1)):
            prediction = align(begin, end, '\n'.join([left['text'].strip()]*count))
            report[name] = dict(window=[begin, end], result=prediction)
            if prediction is None or len(prediction['segments']) != count or not prediction['segments'][count//2]['words']:
                break
            segment = deepcopy(prediction['segments'][count//2])
            for word in segment['words']:
                word['start'], word['end'] = round(word['start']+begin, 3), round(word['end']+begin, 3)
            segment['start'], segment['end'] = segment['words'][0]['start'], segment['words'][-1]['end']
            predictions.append(segment)
        if len(predictions) != 2:
            continue
        candidate, isolated = predictions
        words, evidence = candidate['words'], isolated['words']
        if (not words or len(words) != len(evidence) or
                normalized(''.join(w['word'] for w in words)) != normalized(left['text']) or
                [normalized(w['word']) for w in words] != [normalized(w['word']) for w in evidence] or
                any(not left['end'] < w['start'] < w['end'] < right['start'] for w in words) or
                any(b['start']-a['start'] < .015 for a, b in zip(words, words[1:]))):
            continue
        begin, end = report['gap']['window']
        agreement = [begin+.015 < b['start'] < b['end'] < end-.015 and
                     abs(a['start']-b['start']) <= .2 for a, b in zip(words, evidence)]
        # A boundary-clipped word cannot corroborate its own onset. Require
        # adjacent interior words and at least half of the phrase to agree.
        if sum(agreement) < max(2, (len(words)+1)//2) or not any(
                a and b for a, b in zip(agreement, agreement[1:])):
            continue
        report.update(accepted=True, corroborated_words=sum(agreement), original_segments=run)
        run = run[:-1]
        run.insert(index+1, candidate)
        segments[stop-len(run):stop] = run
    return result, reports


def alignment_blocks(anchors, audio):
    """Keep ASR-supported verses apart; unresolved runs share adjacent context."""
    count = len(anchors)
    valid = lambda i: anchors[i]['status'] == 'candidate'
    first = 0
    blocks = []
    while first < count:
        stop = first+1
        if not valid(first):
            while stop < count and not valid(stop):
                stop += 1
        else:
            while stop < count and valid(stop):
                if anchors[stop]['end']-anchors[first]['start'] > 18 or anchors[stop]['start']-anchors[stop-1]['end'] > 4:
                    break
                stop += 1
        context_first = first-1 if first and valid(first-1) else first
        context_stop = stop+1 if stop < count and valid(stop) else stop
        if valid(first) and context_first < first and anchors[first]['start']-anchors[context_first]['end'] > 4:
            context_first = first
        if valid(stop-1) and context_stop > stop and anchors[stop]['start']-anchors[stop-1]['end'] > 4:
            context_stop = stop
        begin = max(0., anchors[context_first]['start']-.6) if valid(context_first) else 0.
        hint = anchors[first].get('search_start')
        if (not valid(first) and context_first < first and stop < count and valid(stop)
                and hint is not None and anchors[context_first]['end']+4 < hint < anchors[stop]['start']):
            # Do not drag a partially recognized phrase back across a long
            # instrumental gap just to retain the previous line as context.
            context_first, begin = first, max(0., hint-.6)
        # ASR often stops before a held final syllable; retain its acoustic tail.
        tail_padding = 3.0 if context_stop == count else .6
        end = min(len(audio)/16000, anchors[context_stop-1]['end']+tail_padding) if valid(context_stop-1) else len(audio)/16000
        # A global loudness threshold can miss quiet opening/closing lyrics.
        # Keep the anchor context; never trim it to estimated voice bounds.
        if not np.isfinite([begin, end]).all() or round(begin*16000) >= round(end*16000):
            raise ValueError(f'Empty alignment audio for lyric lines {first+1}-{stop}: {begin}-{end}s')
        blocks.append((first, stop, context_first, context_stop, begin, end))
        first = stop
    return blocks


def stitch_blocks(lines, raw_blocks, duration, language, align=None):
    """Use existing predictions, then bounded joint inference; never move times."""
    if any(not any(c.isalnum() for c in line) for line in lines):
        raise ValueError('Lyric lines must contain alignable text')
    raw_blocks = list(raw_blocks)

    def prediction_for(block):
        from lyric_progress import partial_alignment_cues
        first, stop = block['context']
        offset = block['source_range'][0]
        segments = block['result']['segments']
        if len(segments) != stop-first:
            raise ValueError('Alignment segments do not match their lyric context')
        # Use the same per-line text, timing and collapsed-phrase checks as
        # localization; missing lines may be repaired, not silently accepted.
        cues = partial_alignment_cues(lines, [dict(block, range=[first,stop])], duration, language)[first:stop]
        prediction = {}
        for index, (cue, segment) in enumerate(zip(cues, segments), first):
            try:
                words = map_words(cue, segment['words'], offset, language) if cue['status'] == 'candidate' else []
            except ValueError:
                words = []  # Retain the failure for the normal word-mapping gate.
            prediction[index] = (cue, words)
        return prediction

    predictions = []
    assigned: list[int | None] = [None]*len(lines)
    for block_index, block in enumerate(raw_blocks):
        predictions.append(prediction_for(block))
        for index in range(*block['range']):
            if assigned[index] is not None:
                raise ValueError(f'Duplicate core lyric line: {index}')
            assigned[index] = block_index
    if None in assigned:
        raise ValueError('Raw alignment does not cover exactly the displayed lyrics')
    owners = cast(list[int], assigned)  # Every lyric line has an owner after the coverage check.
    original_owners = owners.copy()

    def conflicts(selection):
        selected = [predictions[owner][i] for i, owner in enumerate(selection)]
        bad = set()
        for i, ((left, left_words), (right, right_words)) in enumerate(zip(selected, selected[1:]), 1):
            if left['status'] != 'candidate' or right['status'] != 'candidate':
                bad.add(i)
            if left_words and right_words and right_words[0]['start']-left_words[-1]['start'] < .015-1e-9:
                bad.add(i)
            try:
                # Share the display gate while keeping acoustic word ordering
                # above: held tails may overlap, but onsets may not cross.
                presentation_cues([left, right], duration, lead=0, tail=0, bridge_gap=0)
            except ValueError:
                bad.add(i)
        return bad

    repairs, attempted = [], set()

    def select_prediction(owner, first, stop, bad):
        # A coherent local prediction can move a crossing to its edge. Include
        # just that neighbour from the same prediction before accepting it;
        # never splice half of a repair or discard unrelated valid lines.
        prediction = predictions[owner]
        while all(i in prediction and prediction[i][1] for i in range(first, stop)):
            words = [w for i in range(first, stop) for w in prediction[i][1]]
            if any(b['start']-a['start'] < .015-1e-9 for a, b in zip(words, words[1:])):
                break
            candidate = owners.copy()
            candidate[first:stop] = [owner]*(stop-first)
            remaining = conflicts(candidate)
            if remaining < bad:
                return candidate, first, stop
            introduced = remaining-bad
            if not introduced or not introduced <= {first, stop}:
                break
            first -= first in introduced
            stop += stop in introduced
        return None, first, stop

    while bad := conflicts(owners):
        repaired = False
        for index in sorted(bad):
            # Prefer a joint prediction. If that introduces another crossing,
            # an adjoining window may already have a valid single-line result.
            for first, stop in ((index-1, index+1), (index-1, index), (index, index+1)):
                for owner in dict.fromkeys(owners[index-1:index+1]+list(range(len(predictions)))):
                    candidate, repaired_first, repaired_stop = select_prediction(owner, first, stop, bad)
                    if candidate is None:
                        continue
                    repairs.append(dict(lines=[repaired_first+1, repaired_stop],
                        previous_blocks=owners[repaired_first:repaired_stop], selected_block=owner,
                        context=raw_blocks[owner]['context'], source_range=raw_blocks[owner]['source_range']))
                    owners, repaired = candidate, True
                    break
                if repaired:
                    break
            if repaired:
                break
        if not repaired and align is not None:
            for index in sorted(bad):
                # Keep as much nearby context as fits, but never let a distant
                # verse prevent repairing the pair. The core is never cropped.
                windows = []
                for first in range(max(0, index-3), index):
                    for stop in range(index+1, min(len(lines), index+3)+1):
                        context = [predictions[owners[i]][i][0] for i in range(first, stop)]
                        if context[0]['status'] != 'candidate' or context[-1]['status'] != 'candidate':
                            continue
                        measured = [c for c in context if c['status'] == 'candidate']
                        span = min(duration, max(c['end'] for c in measured)+.6)-max(0., min(c['start'] for c in measured)-.6)
                        if 0 < span <= 45:
                            windows.append((first-stop, span, first, stop))
                if not windows:
                    continue
                _, _, first, stop = min(windows)
                while len(attempted) < 24:
                    context = [predictions[owners[i]][i][0] for i in range(first, stop)]
                    if context[0]['status'] != 'candidate' or context[-1]['status'] != 'candidate':
                        break
                    measured = [c for c in context if c['status'] == 'candidate']
                    begin = max(0., min(c['start'] for c in measured)-.6)
                    end = min(duration, max(c['end'] for c in measured)+.6)
                    request = (first, stop, begin, end)
                    if not 0 < end-begin <= 45 or request in attempted:
                        break
                    attempted.add(request)
                    try:
                        result = align_candidate(align, begin, end, '\n'.join(lines[first:stop]),
                            gap_padding=None, dynamic_heads=True, max_word_dur=None, word_dur_factor=None,
                            detect_language=True)
                    except ValueError as error:
                        repairs.append(dict(method='joint_context_retry', accepted=False,
                            range=[index-1, index+1], context=[first, stop],
                            source_range=[begin, end], error=str(error)))
                        break
                    block = dict(range=[index-1, index+1], context=[first, stop],
                                 source_range=[begin, end], result=result)
                    report = dict(method='joint_context_retry', accepted=False, **block)
                    repairs.append(report)
                    if result is None or [normalized(''.join(w['word'] for w in s['words']))
                            for s in result['segments']] != [normalized(line) for line in lines[first:stop]]:
                        break
                    if any(not np.isfinite([w['start'], w['end']]).all() or
                           not 0 <= w['start'] <= w['end'] <= end-begin+.001
                           for s in result['segments'] for w in s['words']):
                        break
                    owner = len(predictions)
                    predictions.append(prediction_for(block))
                    candidate, repaired_first, repaired_stop = select_prediction(owner, index-1, index+1, bad)
                    if candidate is None:
                        predictions.pop()
                        # Only grow for an actual crossing beyond this crop.
                        # Internal failures need a different method, not retries.
                        expanded = (max(0, min(first, repaired_first)), min(len(lines), max(stop, repaired_stop)))
                        if expanded == (first, stop):
                            break
                        report['required_context'] = list(expanded)
                        first, stop = expanded
                        continue
                    report['range'] = block['range'] = [repaired_first, repaired_stop]
                    report['accepted'] = True
                    raw_blocks.append(block)
                    owners, repaired = candidate, True
                    break
                if repaired:
                    break
        if not repaired:
            break  # Never invent times or relax the downstream quality gate.

    # Preserve the selected raw prediction as well as the line timing: word and
    # phoneme stages must not accidentally read the old window for this line.
    stitched = []
    for index, owner in enumerate(owners):
        if index and owners[index-1] == owner:
            stitched[-1]['range'][1] = index+1
        else:
            stitched.append({**raw_blocks[owner], 'range': [index, index+1]})
            if 'stitch_recovered_lines' in stitched[-1]:
                stitched[-1]['stitch_recovered_lines'] = list(stitched[-1]['stitch_recovered_lines'])
        if owner != original_owners[index]:
            stitched[-1].setdefault('stitch_recovered_lines', []).append(index+1)
    return [predictions[owner][i][0] for i, owner in enumerate(owners)], stitched, repairs


def refine_chinese_onsets(cues, raw_blocks, audio, language):
    """Remove a preceding held note absorbed by a single initial syllable.

    Only a long, single-character Chinese word with an internal quiet gap is
    eligible. Multi-syllable Japanese/English tokens need a phonetic model.
    """
    if language not in ('zh', 'Chinese'):
        return []
    frames = audio[:len(audio)//320*320].reshape(-1, 320)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    threshold = max(.008, np.quantile(rms, .9)*.12)
    active = binary_closing(rms > threshold, structure=np.ones(5, dtype=bool))
    changes = []
    for block in raw_blocks:
        offset = block['source_range'][0]
        context = block['context'][0]
        segments = block['result']['segments']
        if len(segments) != block['context'][1]-context:
            raise ValueError('Alignment segment count differs from its lyric context')
        for i in range(*block['range']):
            segment = segments[i-context]
            if normalized(segment['text']) != normalized(cues[i]['text']):
                raise ValueError('Alignment refinement changed the supplied lyric text')
            if cues[i]['status'] != 'candidate':
                continue
            word = next((w for w in segment['words'] if w['word'].strip()), None)
            if word is None:
                continue
            char = word['word'].strip()
            if len(char) != 1 or not '\u4e00' <= char <= '\u9fff' or word['end']-word['start'] < 1.15:
                continue
            begin = round((offset+word['start'])/.02)
            end = round((offset+word['end'])/.02)
            edges = np.diff(np.r_[False, ~active[begin:end], False].astype(int))
            gaps = [(a, b) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
                    if b-a >= 8 and b < end-begin-4]
            if not gaps:
                continue
            a, b = gaps[-1]
            onset = round((begin+b)*.02-.04, 3)
            if onset-cues[i]['start'] <= .3:
                continue
            changes.append({'line': i+1, 'forced_start': cues[i]['start'], 'refined_start': onset,
                            'quiet_gap': [(begin+a)*.02, (begin+b)*.02], 'rms_threshold': float(threshold)})
            cues[i]['forced_start'] = cues[i]['start']
            cues[i]['start'] = onset
    return changes


def whisper_weights(name):
    return Path(__file__).resolve().parent/f'models/alignment/whisper/{name}.pt'


def weights_complete(name):
    """Make the same check as load_model(), which downloads any other file again in place."""
    weights = whisper_weights(name)
    return weights.is_file() and sha(weights) == whisper._MODELS[name].split('/')[-2]


@keep_in_host(lambda name: [whisper_weights(name)])
def read_aligner(name):
    """Read weights into main memory, where they can wait without occupying the GPU."""
    weights = whisper_weights(name)
    with ExitStack() as handles:
        # Nothing writes to complete weights, so reading them needs neither a lock nor a
        # writable folder. Otherwise one process downloads, and the next ones check again.
        if not weights_complete(name):
            import fcntl
            weights.parent.mkdir(parents=True, exist_ok=True)
            lock = handles.enter_context(weights.resolve().with_suffix('.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX)
        return stable_whisper.load_model(name, device='cpu', download_root=str(weights.parent))


def preload(name):
    """Read complete weights early; the first download belongs to the stage that needs them."""
    if weights_complete(name):
        read_aligner(name)


def load_aligner(name, device):
    if device == 'mps':
        whisper_timing.dtw = lambda x: dtw_cpu(x.detach().cpu().double().numpy())  # ty: ignore[invalid-assignment] # Replace the third-party DTW function for MPS support.
    model = read_aligner(name)
    # Sparse attention-head indices must stay on the host, including on MPS.
    heads = model._buffers.pop('alignment_heads')
    model.to(device)
    model.register_buffer('alignment_heads', heads, persistent=False)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=Path, required=True)
    parser.add_argument('--model', default='large-v3-turbo')
    parser.add_argument('--device', default='mps', choices=['cpu', 'mps', 'cuda'])
    parser.add_argument('--dynamic-heads', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    jobs = json.loads(args.jobs.read_text())
    model_root = Path(__file__).resolve().parent/'models/alignment/whisper'
    loading_start = time.perf_counter()
    report_progress(detail='加载模型')
    model = load_aligner(args.model, args.device)
    model_hash = sha(model_root/f'{args.model}.pt')
    recognition_config = None
    loading = time.perf_counter()-loading_start
    print(json.dumps({'model_loaded_seconds': loading, 'model': args.model}), flush=True)
    for job in jobs:
        output = Path(job['output'])
        if output.exists():
            raise FileExistsError(output)
        output.mkdir(parents=True)
        lyrics = json.loads(Path(job['lyrics']).read_text())
        audio_info = sf.info(job['audio'])
        duration = audio_info.frames/audio_info.samplerate
        if audio_info.samplerate != 16000 or audio_info.channels != 1:
            raise ValueError('Whisper alignment requires 16000 Hz mono audio')
        audio, _ = sf.read(job['audio'], dtype='float32')
        language = lyrics.get('language')
        blocks = [(0, len(lyrics['lines']), 0, len(lyrics['lines']), 0., duration)]
        anchors = None
        if job.get('anchors'):
            anchors = json.loads(Path(job['anchors']).read_text())
        if anchors:
            if [cue['text'] for cue in anchors] != lyrics['lines']:
                raise ValueError('Alignment anchors do not match the supplied lyric text')
            blocks = alignment_blocks(anchors, audio)
        started = time.perf_counter()
        raw_blocks, units, language_detections = [], [], []
        acoustic = acoustic_audio = acoustic_hash = singing = None
        def localize_audio(start, stop, text):
            nonlocal acoustic, acoustic_audio, acoustic_hash, singing
            from scipy.signal import resample_poly

            from cjk_recovery import AcousticWitness
            if acoustic_audio is None:
                acoustic_audio = resample_poly(audio, 441, 160).astype('float32')
            pronunciation_error = None
            if lyrics['language'] == 'Chinese':
                from align_lyric_phonemes import SingingAligner
                from phoneme_progress import spoken_units
                try:
                    units = spoken_units(text, 'Chinese')
                except ValueError as error:
                    # A song's dominant language is not a decoder vocabulary
                    # guarantee. Keep mixed-language text and try multilingual MMS.
                    pronunciation_error = str(error)
                else:
                    if singing is None:
                        singing = SingingAligner('Chinese', args.device)
                    info = sf.info(job['original_audio'])
                    mixture, rate = sf.read(job['original_audio'], start=round(start*info.samplerate),
                        stop=round(stop*info.samplerate), dtype='float32', always_2d=True)
                    divisor = np.gcd(rate, 44100)
                    mixture = resample_poly(mixture.mean(axis=1), 44100//divisor, rate//divisor)
                    views = [singing.infer(clip, start, units, None, decoder='ctc')['units'] for clip in
                        (acoustic_audio[round(start*44100):round(stop*44100)], mixture)]
                    return dict(model='SOFA_CTC', model_sha256=sha(singing.checkpoint), views=views)
            if acoustic is None:
                acoustic = AcousticWitness(job['original_audio'], args.device)
            cue = dict(text=text, aligned_start=start, aligned_end=stop, audio_bounds=[start, stop])
            views = acoustic(cue, acoustic_audio, language=lyrics['language'])
            if acoustic_hash is None:
                acoustic_hash = sha(Path(__file__).resolve().parent/'models/alignment/mms/model.pt')
            return dict(model='MMS_FA', model_sha256=acoustic_hash, views=views,
                        specialized_pronunciation_error=pronunciation_error)

        for first, stop, context_first, context_stop, begin, end in progress_items(blocks, 'blocks'):
            print(json.dumps({'song': Path(job['lyrics']).stem, 'lines': [first+1, stop],
                              'window': [begin, end]}), flush=True)
            piece = audio[round(begin*16000):round(end*16000)]

            def audio_clip(start, stop, original_mix=False):
                if original_mix:
                    from scipy.signal import resample_poly
                    info = sf.info(job['original_audio'])
                    original, rate = sf.read(job['original_audio'], start=round(start*info.samplerate),
                        stop=round(stop*info.samplerate), dtype='float32', always_2d=True)
                    divisor = np.gcd(rate, 16000)
                    return resample_poly(original.mean(axis=1), 16000//divisor, rate//divisor)
                return audio[round(start*16000):round(stop*16000)]

            def align_audio(start, stop, text, **options):
                clip = audio_clip(start, stop, options.pop('original_mix', False))
                selected_language, probes = alignment_language(model, clip, language,
                    detect=options.pop('detect_language', False))
                if probes:
                    language_detections.append(dict(source_range=[start, stop], language=selected_language, probes=probes))
                # Space-prefixed Latin words have different Whisper tokens.
                # Keep source text intact; only separate scripts in its prompt.
                aligned = model.align(clip, SCRIPT_BOUNDARY.sub(' ', text), language=selected_language,
                    original_split=True, regroup=False, token_step=80, max_word_dur=options.pop('max_word_dur', 4.),
                    word_dur_factor=options.pop('word_dur_factor', 3.), nonspeech_skip=5., suppress_silence=True,
                    dynamic_heads=options.pop('dynamic_heads', args.dynamic_heads), verbose=None, **options)
                return aligned.to_dict() if aligned is not None else None

            def align_piece(start, stop, text, **options):
                return align_audio(begin+start, begin+stop, text, **options)

            def recognize_audio(start, stop, *, original_mix=False):
                nonlocal recognition_config
                import local_asr
                from stage_cache import StageCache
                fallback = None
                if original_mix and local_asr.offline():
                    if recognition_config is None:
                        recognition_config = local_asr.configuration()
                        recognition_config['model_sha256'] = {name:sha(Path(recognition_config['model'])/name)
                            for name in recognition_config['model_files']}
                    fallback = recognition_config
                config = dict(start=start, stop=stop, language=None, model=args.model,
                              model_sha256=model_hash, device=args.device,
                              temperature=0, condition_on_previous_text=False,
                              fallback_recognizer=fallback,
                              implementation=inspect.getsource(recognize_audio), original_mix=original_mix,
                              windowing=inspect.getsource(recognize_in_windows),
                              word_filter=inspect.getsource(recognized_words),
                              word_recovery=inspect.getsource(recover_recognition_timing),
                              audio_reader=inspect.getsource(audio_clip),
                              packages={name: version(name) for name in ('stable-ts', 'openai-whisper')})
                key = 'alignment_localization_'+hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
                path = output.parent/'asr-requests'/(key+'.json')
                path.parent.mkdir(exist_ok=True)
                with StageCache(output.parent).stage(key, inputs=[job['original_audio'] if original_mix else job['audio']], outputs=[path], config=config,
                        code=[Path(inspect.getfile(StageCache)), Path(inspect.getfile(local_asr))]) as reused:
                    if not reused:
                        report_progress(detail='定位未对齐的唱段')
                        clip = audio_clip(start, stop, original_mix)
                        def transcribe_chunk(samples, **options):
                            return model.transcribe(samples,
                                language=None, temperature=0, condition_on_previous_text=False,
                                word_timestamps=True, regroup=False, verbose=None,
                                fp16=args.device == 'cuda', **options).to_dict()
                        # A whole-recording language choice can translate or
                        # erase a later language. Reuse the overlapping-window
                        # recovery path, detecting language in each crop.
                        seconds = len(clip)/16000
                        worker = (local_asr.isolated_recognizer(fallback,
                            'cuda' if args.device == 'cuda' else 'cpu', path.parent)
                            if fallback else nullcontext(transcribe_chunk))
                        with worker as recognize:
                            def transcribe_window(left, right):
                                samples = clip[round(left*16000):round(right*16000)]
                                response = recognize(samples)
                                return recover_recognition_timing(response, len(samples)/16000,
                                    lambda: transcribe_chunk(samples, beam_size=5))
                            if seconds > 30:
                                words, windows = recognize_in_windows(transcribe_window, 0., seconds,
                                                                     int(np.ceil(seconds/20)))
                                response = dict(segments=[dict(words=words)], multilingual_windows=windows)
                            else:
                                response = transcribe_window(0., seconds)
                        path.write_text(json.dumps(response, ensure_ascii=False, default=json_number)+'\n')
                return dict(json.loads(path.read_text()), localization_cache=dict(file=path.name, reused=reused))

            lines = lyrics['lines'][context_first:context_stop]
            result = align_piece(0., len(piece)/16000, '\n'.join(lines))
            if result is None:
                raise ValueError(f'Alignment returned no result for {job["lyrics"]}')
            result, text_recovery = recover_changed_text(result, lines, len(piece)/16000,
                lambda: align_piece(0., len(piece)/16000, '\n'.join(lines), gap_padding=None, dynamic_heads=True),
                align=align_piece, language=lyrics['language'])
            result, repeat_recoveries = recover_skipped_repeats(result, len(piece)/16000, align_piece)
            block: dict[str, Any] = dict(range=[first, stop], context=[context_first, context_stop],
                source_range=[begin, end], result=result, repeat_recoveries=repeat_recoveries,
                text_recovery=text_recovery)
            if anchors:
                block = recover_unresolved_block(block, lyrics['lines'], anchors, duration, align_audio)
            elif text_recovery is None:
                block = recover_unresolved_lines(block, lyrics['lines'], duration, lyrics['language'], align_audio)
            if not anchors and job.get('localize_with_asr', True):
                (output/'before-localization.json').write_text(json.dumps(block, ensure_ascii=False, default=json_number)+'\n')
                block = recover_with_local_asr(block, lyrics['lines'], audio, lyrics['language'],
                                               recognize_audio, align_audio,
                                               localize=localize_audio if job.get('original_audio') else None,
                                               align_original=(lambda a, b, text, **options:
                                                   align_audio(a, b, text, original_mix=True, **options))
                                               if job.get('original_audio') else None,
                                               recognize_original=(lambda a, b: recognize_audio(a, b, original_mix=True))
                                               if job.get('original_audio') else None)
            if job.get('original_audio'):
                # A repeated/quiet phrase can be swallowed by neighbouring
                # attention or by separation. Retry only the remaining bounded
                # gap on the original mix; neither neighbour moves. At a song
                # edge, the recording boundary limits the search, not timing.
                block = recover_unresolved_lines(block, lyrics['lines'], duration, lyrics['language'],
                    lambda a, b, text, **options: align_audio(a, b, text, original_mix=True, **options),
                    isolated=True, localize=localize_audio)
            result, begin = block['result'], block['source_range'][0]
            local_units = [{'text': word['word'], 'start': round(word['start']+begin, 3),
                            'end': round(word['end']+begin, 3), 'probability': word['probability']}
                           for segment in result['segments'] for word in segment['words']]
            units.extend(local_units)
            raw_blocks.append(block)
        # Keep the acoustic evidence even when stitching rejects text or times.
        (output/'raw.json').write_text(json.dumps(raw_blocks, ensure_ascii=False, indent=2, default=json_number)+'\n')
        (output/'units.json').write_text(json.dumps(units, ensure_ascii=False, indent=2, default=json_number)+'\n')
        contexts = [context for block in raw_blocks for context in block.pop('recovery_contexts', [])]
        cues, raw_blocks, boundary_repairs = stitch_blocks(
            lyrics['lines'], [*raw_blocks, *contexts], duration, lyrics['language'], align_audio)
        if job.get('original_audio') and job.get('localize_with_asr', True):
            observed = [o for block in raw_blocks for o in block.get('asr_localizations', []) if o.get('recognition')]
            word_views = [recognized_words(o['source_range'][0],o['recognition'],o['source_range'][1]) for o in observed]
            reviews = review_uncovered_lyrics(cues,word_views,lyrics['language'],duration,
                lambda a,b: recognize_audio(a,b,original_mix=True))
            if reviews:
                raw_blocks[-1].setdefault('asr_localizations', []).extend(reviews)
        (output/'raw.json').write_text(json.dumps(raw_blocks, ensure_ascii=False, indent=2, default=json_number)+'\n')
        # stitch_blocks already rejects mismatched text per line. Preserve its
        # unresolved cues and raw rejected predictions so the caller can try a
        # whole alternate source. Final publication still requires every line.
        if args.device == 'mps':
            torch.mps.synchronize()
        elapsed = time.perf_counter()-started
        refinements = refine_chinese_onsets(cues, raw_blocks, audio, language)
        for cue in cues:
            cue['source'] = 'forced alignment of supplied lyrics to audio'
        summary = write_captions(cues, output)
        summary['zero_duration_units'] = sum(unit['end'] <= unit['start'] for unit in units)
        summary['unit_count'] = len(units)
        report = {'model': args.model, 'device': args.device, 'dtype': 'float32',
            'model_loading_seconds': loading, 'alignment_seconds': elapsed,
            'audio': str(Path(job['audio']).resolve()), 'audio_sha256': sha(job['audio']),
            'original_audio': job.get('original_audio'),
            'original_audio_sha256': sha(job['original_audio']) if job.get('original_audio') else None,
            'lyrics': str(Path(job['lyrics']).resolve()), 'lyrics_sha256': sha(job['lyrics']),
            'model_sha256': model_hash, 'runner_sha256': sha(__file__),
            'dynamic_heads': args.dynamic_heads,
            'local_alignment_languages': language_detections,
            'boundary_reconciliations': boundary_repairs,
            'line_recoveries': [r for block in raw_blocks for r in block.get('line_recoveries', [])],
            'asr_localizations': [r for block in raw_blocks for r in block.get('asr_localizations', [])],
            'onset_refinements': refinements,
            'anchors': job.get('anchors'), 'anchors_sha256': sha(job['anchors']) if job.get('anchors') else None,
            'packages': {name: version(name) for name in ['stable-ts', 'openai-whisper', 'torch']},
            'summary': summary, 'status': 'Audio-only candidate; requires timing review'}
        (output/'run.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=json_number)+'\n')
        print(json.dumps({'lyrics': job['lyrics'], 'seconds': elapsed, **summary}, default=json_number), flush=True)


if __name__ == '__main__':
    main()
