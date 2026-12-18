"""Split a judged failure episode into attempts, regrasps and transitions.

Hand-close edges are used only to place anchors (taxonomy v1: judging/alignment signal,
never a comparison feature). A failure attempt "has a closure" when a debounced rising
edge falls inside its judged log-frame window; the first such edge is its anchor.
Regrasps are rising edges after the last failure attempt, inside the publisher pick phase.
"""

from dataclasses import dataclass, field

import numpy as np

from g1_failure.phase import align as al


@dataclass
class Segment:
    episode: int
    segment_id: str
    kind: str  # "failure_attempt" or "regrasp"
    attempt: int | None
    first_frame: int
    last_frame: int
    anchor_frame: int | None = None
    release_frame: int | None = None
    codes: dict = field(default_factory=dict)

    @property
    def has_closure(self):
        return self.anchor_frame is not None


@dataclass
class Transition:
    episode: int
    after: str
    before: str
    first_frame: int
    last_frame: int


def _span_frames(span, frame):
    rise, release = span
    return int(frame[rise]), (int(frame[release]) if release < len(frame) else None)


def segment_episode(episode, rows, debounce_frames):
    """Return (segments, transitions) for one judged failure episode."""
    frame = episode.frame
    spans = al.closures(al.debounce(episode.hand_closed, debounce_frames))
    rises = [_span_frames(span, frame) for span in spans]
    segments = []
    for row in sorted(rows, key=lambda r: r["attempt"]):
        first, last = row["log_frame_first"], row["log_frame_last"]
        inside = [(r, rel) for r, rel in rises if first <= r <= last]
        anchor, release = inside[0] if inside else (None, None)
        codes = {
            k: row[k]
            for k in ("stage", "manner", "bag_position", "hand_state", "posture", "recovery")
        }
        segments.append(
            Segment(
                episode.episode,
                f"attempt{row['attempt']}",
                "failure_attempt",
                row["attempt"],
                first,
                last,
                anchor,
                release,
                codes,
            )
        )
    last_attempt_end = max(s.last_frame for s in segments)
    regrasp_rises = [
        (r, rel)
        for r, rel in rises
        if r > last_attempt_end and episode.pick_start <= r < episode.pick_end
    ]
    for k, (rise, release) in enumerate(regrasp_rises, start=1):
        end = (release - 1) if release is not None else int(frame[-1])
        segments.append(
            Segment(episode.episode, f"regrasp{k}", "regrasp", None, rise, end, rise, release)
        )
    ordered = sorted(segments, key=lambda s: s.first_frame)
    transitions = []
    for current, following in zip(ordered, ordered[1:], strict=False):
        if current.kind != "failure_attempt":
            continue
        start, stop = current.last_frame + 1, following.first_frame - 1
        if stop >= start:
            transitions.append(
                Transition(episode.episode, current.segment_id, following.segment_id, start, stop)
            )
    return segments, transitions


def representative(segments):
    """The first failed attempt (taxonomy v1 attempt rule)."""
    attempts = [s for s in segments if s.kind == "failure_attempt"]
    return min(attempts, key=lambda s: s.attempt)


def state_before_recovery(segments):
    """Failure-state codes of the last failure attempt (the state the recovery starts from)."""
    attempts = [s for s in segments if s.kind == "failure_attempt"]
    last = max(attempts, key=lambda s: s.attempt)
    return {k: last.codes[k] for k in ("bag_position", "hand_state", "posture")}


def frames_mask(frame, first, last):
    return (np.asarray(frame) >= first) & (np.asarray(frame) <= last)
