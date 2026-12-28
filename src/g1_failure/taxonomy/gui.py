"""review-gui: local judging GUI (standard library http.server + one HTML page).

The judge sees the real clip (primary evidence) next to the kinematic replay (support only)
and writes judgements that pass the same checks as review-validate.

Blinding and independence:
- Only files inside the judge folder (clips, replays and their tile-layout sidecars, the
  normal reference examples, judge_sheet.csv, the stage-1 clip_outcomes.csv of two-stage
  folders, README_JUDGE.md, the GUI's own drafts and
  backups) and the taxonomy file are read. The browser receives only the
  taxonomy parts needed for judging (axes, categories, video criteria, reason codes, operating
  rules); signal descriptions (auxiliary_event), the blinding episode list and the scope text
  are never sent. Clip maps, rerate lists, episode numbers and signals are never read.
- Media are served from an allowlist built at start-up; every other path is refused.
- No category is suggested or pre-filled.
- Folders listed in the GUI config's never_write (the final judge folder 446e80db) are refused.

Save safety: the page polls /api/health. A save that cannot reach the server is kept in the
browser's storage (save_queue.js, keyed by an opaque folder hash and the clip ID) and is sent
again, through the same validation, when the same folder's server answers again.
"""

import hashlib
import json
import re
import shutil
from datetime import UTC, date, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from g1_failure.taxonomy import clips as clip_tools
from g1_failure.taxonomy import outcomes, review
from g1_failure.validation import validator

STATIC = Path(__file__).with_name("gui_static") / "index.html"
SAVE_QUEUE = STATIC.with_name("save_queue.js")
CLIP_ID = re.compile(r"^R-[0-9a-f]{6}$")
MEDIA_CHUNK = 2 * 1024 * 1024  # 끝이 열린 Range 요청에 보내는 최대 바이트
CHOICE_FIELDS = {"confidence": ("H", "M", "L"), "occlusion": ("Y", "N")}


class FolderRefused(Exception):
    pass


def read_layout(path):
    """Replay tile layout sidecar (grid and view labels only); None if absent or malformed."""
    if not path.exists():
        return None
    try:
        layout = json.loads(path.read_text(encoding="utf-8"))
        columns, rows = int(layout["columns"]), int(layout["rows"])
        views = [
            {
                "id": str(v["id"]),
                "label": str(v["label"]),
                "column": int(v["column"]),
                "row": int(v["row"]),
            }
            for v in layout["views"]
        ]
        width, height = int(layout["tile_width"]), int(layout["tile_height"])
    except (ValueError, KeyError, TypeError):
        return None
    if columns < 1 or rows < 1 or width < 1 or height < 1:
        return None
    if any(not (0 <= v["column"] < columns and 0 <= v["row"] < rows) for v in views):
        return None
    return {
        "columns": columns,
        "rows": rows,
        "tile_width": width,
        "tile_height": height,
        "views": views,
    }


def taxonomy_view(taxonomy, gui):
    """Judging-relevant taxonomy parts only (no auxiliary_event, blinding or scope)."""
    axes = []
    for axis in taxonomy["axes"]:
        for field in axis.get("fields", [axis]):
            rule = gui["axes"][field["id"]]
            axes.append(
                {
                    "id": field["id"],
                    "label_ko": field["label_ko"],
                    "group_ko": axis["label_ko"] if field is not axis else None,
                    "observed_at": axis.get("observed_at"),
                    "question": rule["question"],
                    "evidence": gui["evidence_badges"][rule["evidence"]],
                    "evidence_kind": rule["evidence"],
                    "categories": [
                        {
                            "code": c["code"],
                            "label_ko": c["label_ko"],
                            "video_criterion": c["video_criterion"],
                        }
                        for c in field["categories"]
                    ],
                }
            )
    ids = [a["id"] for a in axes]
    if sorted(ids) != sorted(review.CATEGORY_FIELDS) or sorted(gui["axes"]) != sorted(ids):
        raise FolderRefused("GUI config axes differ from the taxonomy fields")
    return {
        "version": taxonomy["version"],
        "axes": axes,
        "unresolved_codes": [
            {"code": c["code"], "label_ko": c["label_ko"]} for c in taxonomy["unresolved_codes"]
        ],
    }


def readme_rules(text):
    """Bullet lines of the README_JUDGE.md "운영 규칙" section."""
    rules, inside = [], False
    for line in text.splitlines():
        if line.startswith("## "):
            inside = line.strip() == "## 운영 규칙"
            continue
        if inside and line.startswith("- "):
            rules.append(line[2:].strip())
    return rules


def compose_evidence(attempt, gui):
    text = (attempt.get("evidence") or "").strip()
    if attempt.get("replay_used"):
        text = f"{gui['replay_token']}: {text}" if text else gui["replay_token"]
    memo = (attempt.get("nr_memo") or "").strip()
    if memo:
        text = f"{text} {gui['not_representable_marker']} {memo}".strip()
    return text


def split_evidence(text, gui):
    text = (text or "").strip()
    memo = ""
    marker = gui["not_representable_marker"]
    if marker in text:
        text, memo = (part.strip() for part in text.split(marker, 1))
    token = gui["replay_token"]
    replay = text == token or text.startswith(f"{token}:")
    if replay:
        text = text[len(token) :].lstrip(":").strip()
    return text, replay, memo


def attempt_from_row(row, gui):
    evidence, replay, memo = split_evidence(row["evidence"], gui)
    codes = [c.strip() for c in (row.get("unresolved_codes") or "").split("|") if c.strip()]
    attempt = {key: (row.get(key) or "").strip() for key in review.SHEET_COLUMNS}
    for key in ("attempt", "clip_frame_first", "clip_frame_last"):
        attempt[key] = int(attempt[key]) if attempt[key].isdigit() else None
    attempt |= {"unresolved_codes": codes, "evidence": evidence, "replay_used": replay}
    attempt["nr_memo"] = memo
    for key in ("clip_id", "taxonomy_sha256", "rater"):
        attempt.pop(key, None)
    return attempt


def is_blank_attempt(attempt):
    """True when nothing was entered: no frames, categories, codes, choices or notes."""
    if any(attempt.get(key) is not None for key in ("clip_frame_first", "clip_frame_last")):
        return False
    texts = (*review.CATEGORY_FIELDS, "confidence", "occlusion", "evidence", "nr_memo")
    if any(str(attempt.get(key) or "").strip() for key in texts):
        return False
    return not attempt.get("unresolved_codes") and not attempt.get("replay_used")


class Session:
    def __init__(self, folder, gui_config_path):
        self.folder = Path(folder).resolve()
        self.gui = json.loads(Path(gui_config_path).read_text(encoding="utf-8"))
        if self.folder.name in self.gui["never_write"]:
            raise FolderRefused(f"{self.folder.name} is the final judge folder; it is never used")
        if not self.folder.is_dir():
            raise FolderRefused(f"{self.folder} is not a folder")
        layout = self.gui["layout"]
        self.fps = self.gui["fps"]
        self.media = {}
        if (self.folder / layout["sheet"]).exists():
            self._judge_mode()
        else:
            self._trial_mode()

    def _pairs(self, folder, prefix):
        """episode_*_ego.mp4 with its episode_*_replay.mp4 (and layout) in one folder."""
        suffix = self.gui["layout"]["replay_layout_suffix"]
        entries = []
        for ego in sorted(folder.glob("episode_*_ego.mp4")):
            stem = ego.name.removesuffix("_ego.mp4")
            replay = folder / f"{stem}_replay.mp4"
            if not replay.exists():
                continue
            self.media[f"{prefix}{ego.name}"] = ego
            self.media[f"{prefix}{replay.name}"] = replay
            entries.append(
                {
                    "clip_id": stem,
                    "video": f"{prefix}{ego.name}",
                    "replay": f"{prefix}{replay.name}",
                    "layout": read_layout(folder / f"{stem}{suffix}"),
                    "frames": clip_tools.frame_count(ego),
                    "replay_frames": clip_tools.frame_count(replay),
                    "status": "trial",
                }
            )
        return entries

    def _trial_mode(self):
        """Replay-trial folder: every episode_*_ego.mp4 with its episode_*_replay.mp4."""
        self.mode = "trial"
        self.clips = self._pairs(self.folder, "")
        if not self.clips:
            raise FolderRefused("neither a judge folder nor a replay-trial folder")

    def _judge_mode(self):
        layout = self.gui["layout"]
        self.mode = "judge"
        self.taxonomy, self.taxonomy_sha = review.load_taxonomy(self.gui["taxonomy"]["path"])
        if self.taxonomy_sha != self.gui["taxonomy"]["sha256"]:
            raise FolderRefused("taxonomy file differs from the pinned SHA-256")
        self.view = taxonomy_view(self.taxonomy, self.gui)
        self.allowed = review.allowed_codes(self.taxonomy)
        self.reasons = {c["code"] for c in self.taxonomy["unresolved_codes"]}
        self.sheet = self.folder / layout["sheet"]
        columns, rows = review.read_csv(self.sheet)
        if columns != review.SHEET_COLUMNS:
            raise FolderRefused("judge sheet columns differ from the review sheet columns")
        if any((r.get("taxonomy_sha256") or "").strip() != self.taxonomy_sha for r in rows):
            raise FolderRefused("judge sheet taxonomy_sha256 differs from the taxonomy file")
        self.order = list(dict.fromkeys(r["clip_id"].strip() for r in rows))
        if not all(CLIP_ID.match(c) for c in self.order):
            raise FolderRefused("judge sheet has clip IDs outside the R-xxxxxx pattern")
        self.rules = readme_rules((self.folder / layout["readme"]).read_text(encoding="utf-8"))
        self.clips = []
        for clip_id in self.order:
            video = self.folder / layout["clips_dir"] / f"{clip_id}.mp4"
            replay = self.folder / layout["replays_dir"] / f"{clip_id}_replay.mp4"
            if not video.exists():
                raise FolderRefused(f"missing clip video for {clip_id}")
            self.media[f"{layout['clips_dir']}/{video.name}"] = video
            entry = {
                "clip_id": clip_id,
                "video": f"{layout['clips_dir']}/{video.name}",
                "replay": None,
                "layout": None,
                "frames": clip_tools.frame_count(video),
            }
            if replay.exists():
                self.media[f"{layout['replays_dir']}/{replay.name}"] = replay
                entry["replay"] = f"{layout['replays_dir']}/{replay.name}"
                sidecar = replay.with_name(f"{clip_id}{layout['replay_layout_suffix']}")
                entry["layout"] = read_layout(sidecar)
            self.clips.append(entry)
        self.frames = {c["clip_id"]: c["frames"] for c in self.clips}
        examples = self.folder / layout["examples_dir"]
        self.examples = (
            self._pairs(examples, f"{layout['examples_dir']}/") if examples.is_dir() else []
        )
        drafts = self.folder / layout["drafts"]
        if drafts.exists():
            self.drafts = json.loads(drafts.read_text(encoding="utf-8"))
        else:
            self.drafts = {"rater": "", "clips": {}}
            judged = [r for r in rows if not review.is_pending(r)]
            for row in judged:
                clip = self.drafts["clips"].setdefault(
                    row["clip_id"].strip(), {"status": "done", "attempts": []}
                )
                clip["attempts"].append(attempt_from_row(row, self.gui))
                self.drafts["rater"] = self.drafts["rater"] or row["rater"].strip()
        # Two-stage folders carry clip_outcomes.csv (stage 1: is there a failure?).
        self.outcomes = None
        outcome_path = self.folder / outcomes.FILE_NAME
        if outcome_path.exists():
            columns, outcome_rows = outcomes.read(outcome_path)
            errors, _ = outcomes.validate_file(
                columns, outcome_rows, self.reasons, self.taxonomy_sha, self.order
            )
            if errors:
                raise FolderRefused(f"clip_outcomes.csv does not validate: {errors[:3]}")
            self.outcomes = {r["clip_id"]: r for r in outcome_rows}
            stray = [
                c
                for c, d in self.drafts["clips"].items()
                if d["attempts"] and self.outcome(c) in outcomes.WITHOUT_ATTEMPTS
            ]
            if stray:
                raise FolderRefused("clips with stage-1 NO/UNDETERMINED also have attempts")

    # ---- state -------------------------------------------------------------------------
    def outcome(self, clip_id):
        if self.outcomes is None:
            return None
        return (self.outcomes[clip_id].get("has_failure") or "").strip()

    def status(self, clip_id):
        if self.outcomes is not None:
            value = self.outcome(clip_id)
            if value in outcomes.WITHOUT_ATTEMPTS:
                return "done"
            if not value:
                return "pending"
        clip = self.drafts["clips"].get(clip_id)
        if not clip or not clip["attempts"]:
            return "pending"
        return clip["status"]

    @property
    def folder_key(self):
        """Opaque folder identity for the browser's temporary save store and the health check.

        A hash, so the judge never sees the folder name (it may say what kind of round it is).
        """
        return hashlib.sha256(self.folder.name.encode("utf-8")).hexdigest()[:16]

    def health(self):
        return {"ok": True, "mode": self.mode, "folder_key": self.folder_key}

    def payload(self):
        common = {"mode": self.mode, "fps": self.fps, "speeds": self.gui["speeds"]}
        common["folder_key"] = self.folder_key
        common["labels"] = self.gui["labels"]
        common["replay_views"] = self.gui["replay_views"]
        if self.mode == "trial":
            return common | {"folder": self.folder.name, "clips": self.clips}
        return common | {
            "clips": [c | {"status": self.status(c["clip_id"])} for c in self.clips],
            "taxonomy": self.view,
            "taxonomy_sha256": self.taxonomy_sha,
            "rules": self.rules,
            "extra_rules": self.gui["extra_rules"],
            "rater": self.drafts.get("rater", ""),
            "drafts": self.drafts["clips"],
            "not_representable": self.not_representable(),
            "examples": self.examples,
            "outcomes": self.outcomes,
        }

    def not_representable(self):
        return sum(
            review.NOT_REPRESENTABLE in a.get("unresolved_codes", [])
            for c in self.drafts["clips"].values()
            if c["status"] == "done"
            for a in c["attempts"]
        )

    # ---- validation --------------------------------------------------------------------
    def row(self, clip_id, attempt, rater):
        row = {key: "" for key in review.SHEET_COLUMNS}
        row |= {
            "clip_id": clip_id,
            "taxonomy_sha256": self.taxonomy_sha,
            "rater": rater.strip(),
            "evidence": compose_evidence(attempt, self.gui),
            "unresolved_codes": "|".join(attempt.get("unresolved_codes") or []),
        }
        for key in ("attempt", "clip_frame_first", "clip_frame_last"):
            value = attempt.get(key)
            row[key] = "" if value is None else str(value)
        for key in (*review.CATEGORY_FIELDS, "confidence", "occlusion", "reviewed_at"):
            row[key] = (attempt.get(key) or "").strip()
        return row

    def attempt_errors(self, clip_id, attempt, rater, others):
        """Field -> message, mirroring review-validate plus GUI-only requirements."""
        errors = {}
        frames = self.frames[clip_id]
        first, last = attempt.get("clip_frame_first"), attempt.get("clip_frame_last")
        for key, value in (("clip_frame_first", first), ("clip_frame_last", last)):
            if not isinstance(value, int) or value < 0:
                errors[key] = "프레임을 기록하세요"
            elif value >= frames:
                errors[key] = f"클립 길이({frames}프레임)를 넘습니다"
        if "clip_frame_first" not in errors and "clip_frame_last" not in errors and first > last:
            errors["clip_frame_last"] = "끝 프레임이 시작 프레임보다 앞입니다"
        for field in review.CATEGORY_FIELDS:
            value = (attempt.get(field) or "").strip()
            if not value:
                errors[field] = "선택하세요"
            elif value not in self.allowed[field]:
                errors[field] = f"taxonomy에 없는 범주: {value}"
        codes = attempt.get("unresolved_codes") or []
        undetermined = [f for f in review.CATEGORY_FIELDS if attempt.get(f) == review.UNDETERMINED]
        if [c for c in codes if c not in self.reasons]:
            errors["unresolved_codes"] = "taxonomy에 없는 사유 코드"
        elif undetermined and not codes:
            errors["unresolved_codes"] = "UNDETERMINED 축이 있으면 사유 코드가 필요합니다"
        elif codes and not undetermined:
            errors["unresolved_codes"] = "UNDETERMINED 축이 없으면 사유 코드를 비웁니다"
        if review.NOT_REPRESENTABLE in codes and not (attempt.get("nr_memo") or "").strip():
            errors["nr_memo"] = "NOT_REPRESENTABLE이면 메모가 필요합니다"
        for key, choices in CHOICE_FIELDS.items():
            if attempt.get(key) not in choices:
                errors[key] = "선택하세요"
        if not compose_evidence(attempt, self.gui):
            errors["evidence"] = "근거 메모를 적으세요"
        if not rater.strip():
            errors["rater"] = "판정자 이름을 적으세요"
        number = attempt.get("attempt")
        if not isinstance(number, int) or number < 1:
            errors["attempt"] = "시도 번호는 1 이상"
        elif number in others:
            errors["attempt"] = "같은 시도 번호가 있습니다"
        if not errors:
            record = review.parse_row(self.row(clip_id, attempt, rater))
            for error in validator("failure-review-row").iter_errors(record):
                key = str(error.absolute_path[0]) if error.absolute_path else "row"
                errors.setdefault(key, error.message)
        return errors

    def clip_errors(self, clip_id, attempts, rater):
        out, seen = [], set()
        for attempt in attempts:
            out.append(self.attempt_errors(clip_id, attempt, rater, seen))
            if isinstance(attempt.get("attempt"), int):
                seen.add(attempt["attempt"])
        return out

    # ---- saving ------------------------------------------------------------------------
    def sheet_rows(self):
        rows = []
        rater = self.drafts.get("rater", "")
        for clip_id in self.order:
            clip = self.drafts["clips"].get(clip_id)
            if clip and clip["status"] == "done" and clip["attempts"]:
                for attempt in sorted(clip["attempts"], key=lambda a: a["attempt"]):
                    rows.append(self.row(clip_id, attempt, rater))
            else:
                blank = {key: "" for key in review.SHEET_COLUMNS}
                rows.append(
                    blank
                    | {"clip_id": clip_id, "attempt": "1", "taxonomy_sha256": self.taxonomy_sha}
                )
        return rows

    def save(self, clip_id, attempts, rater, mark_done):
        if self.mode != "judge":
            raise FolderRefused("saving is disabled in trial mode")
        if clip_id not in self.frames:
            raise FolderRefused(f"unknown clip {clip_id}")
        # A blank attempt (nothing entered) is never saved; with none left the clip stays pending.
        attempts = [a for a in attempts if not is_blank_attempt(a)]
        if attempts and self.outcomes is not None and self.outcome(clip_id) != "YES":
            raise FolderRefused("stage 1 first: attempts are saved only for clips marked YES")
        today = date.today().isoformat()
        for attempt in attempts:
            attempt["reviewed_at"] = attempt.get("reviewed_at") or today
        errors = self.clip_errors(clip_id, attempts, rater)
        valid = bool(attempts) and not any(errors)
        previous = self.drafts["clips"].get(clip_id, {}).get("status")
        status = "done" if valid and (mark_done or previous == "done") else "draft"
        self.drafts["rater"] = rater
        if attempts:
            self.drafts["clips"][clip_id] = {"status": status, "attempts": attempts}
        else:
            self.drafts["clips"].pop(clip_id, None)
        rows = self.sheet_rows()
        sheet_errors, summary = review.validate_sheet(
            review.SHEET_COLUMNS, rows, self.taxonomy, self.taxonomy_sha, set(self.order)
        )
        if sheet_errors:
            raise FolderRefused(f"sheet would not validate: {sheet_errors[:3]}")
        layout = self.gui["layout"]
        backups = self.folder / layout["backups_dir"]
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        if not backups.exists():
            backups.mkdir()
            shutil.copyfile(self.sheet, backups / f"judge_sheet_original_{stamp}.csv")
        review.write_csv(self.sheet, review.SHEET_COLUMNS, rows)
        drafts = self.folder / layout["drafts"]
        drafts.write_text(json.dumps(self.drafts, indent=2, ensure_ascii=False) + "\n", "utf-8")
        shutil.copyfile(self.sheet, backups / f"judge_sheet_{stamp}.csv")
        shutil.copyfile(drafts, backups / f"gui_drafts_{stamp}.json")
        return {
            "status": status if attempts else "pending",
            "errors": errors,
            "mark_done_refused": bool(mark_done and not valid),
            "summary": summary,
            "not_representable": self.not_representable(),
            "clips": [{"clip_id": c, "status": self.status(c)} for c in self.order],
        }

    def save_outcome(self, clip_id, has_failure, unresolved_code, evidence, rater):
        """Stage 1: YES / NO / UNDETERMINED for one clip, written to clip_outcomes.csv."""
        if self.mode != "judge" or self.outcomes is None:
            raise FolderRefused("this folder has no stage-1 outcome file")
        if clip_id not in self.frames:
            raise FolderRefused(f"unknown clip {clip_id}")
        if has_failure not in outcomes.VALUES:
            raise FolderRefused(f"has_failure must be one of {outcomes.VALUES}")
        draft = self.drafts["clips"].get(clip_id)
        if has_failure in outcomes.WITHOUT_ATTEMPTS and draft and draft["attempts"]:
            raise FolderRefused(
                "delete the saved attempts of this clip before choosing NO/UNDETERMINED"
            )
        row = {
            "clip_id": clip_id,
            "has_failure": has_failure,
            "unresolved_code": (unresolved_code or "").strip()
            if has_failure == "UNDETERMINED"
            else "",
            "evidence": (evidence or "").strip(),
            "rater": (rater or "").strip(),
            "reviewed_at": date.today().isoformat(),
            "taxonomy_sha256": self.taxonomy_sha,
        }
        errors = outcomes.row_errors(row, self.reasons, self.taxonomy_sha)
        if errors:
            return {"ok": False, "errors": errors, "row": self.outcomes[clip_id]}
        self.outcomes[clip_id] = row
        if rater:
            self.drafts["rater"] = rater.strip()
        path = self.folder / outcomes.FILE_NAME
        backups = self.folder / self.gui["layout"]["backups_dir"]
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        backups.mkdir(exist_ok=True)
        original = backups / "clip_outcomes_original.csv"
        if not original.exists():
            shutil.copyfile(path, original)
        outcomes.write(path, [self.outcomes[c] for c in sorted(self.outcomes)])
        shutil.copyfile(path, backups / f"clip_outcomes_{stamp}.csv")
        return {
            "ok": True,
            "errors": [],
            "row": row,
            "clips": [{"clip_id": c, "status": self.status(c)} for c in self.order],
        }


def make_handler(session):
    class Handler(BaseHTTPRequestHandler):
        server_version = "g1-review-gui"

        def log_message(self, *args):
            pass

        def _send(self, status, body, content_type, headers=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            if self.command != "HEAD":
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    # 브라우저가 영상 응답을 중간에 끊는 것은 정상 동작이다.
                    self.close_connection = True

        def _json(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def _media(self, name):
            path = session.media.get(name)
            if path is None:
                self._json(HTTPStatus.FORBIDDEN, {"error": "not an allowed file"})
                return
            size = path.stat().st_size
            start, end = 0, size - 1
            ranged = self.headers.get("Range", "")
            match = re.match(r"bytes=(\d*)-(\d*)$", ranged)
            if match and (match.group(1) or match.group(2)):
                if match.group(1):
                    start = int(match.group(1))
                    end = int(match.group(2)) if match.group(2) else start + MEDIA_CHUNK - 1
                else:
                    start = max(0, size - int(match.group(2)))
                end = min(end, size - 1)
                if start > end:
                    self._send(
                        HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                        b"",
                        "video/mp4",
                        {"Content-Range": f"bytes */{size}"},
                    )
                    return
            with path.open("rb") as handle:
                handle.seek(start)
                body = handle.read(end - start + 1)
            status = HTTPStatus.PARTIAL_CONTENT if match else HTTPStatus.OK
            headers = {"Accept-Ranges": "bytes"}
            if match:
                headers["Content-Range"] = f"bytes {start}-{end}/{size}"
            self._send(status, body, "video/mp4", headers)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                self._send(HTTPStatus.OK, STATIC.read_bytes(), "text/html; charset=utf-8")
            elif path == "/save_queue.js":
                body = SAVE_QUEUE.read_bytes()
                self._send(HTTPStatus.OK, body, "text/javascript; charset=utf-8")
            elif path == "/api/session":
                self._json(HTTPStatus.OK, session.payload())
            elif path == "/api/health":
                self._json(HTTPStatus.OK, session.health())
            elif path.startswith("/media/"):
                self._media(unquote(path[len("/media/") :]))
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        do_HEAD = do_GET

        def do_POST(self):
            path = urlparse(self.path).path
            if path not in ("/api/save", "/api/outcome"):
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if path == "/api/outcome":
                    result = session.save_outcome(
                        body["clip_id"], body.get("has_failure"), body.get("unresolved_code"),
                        body.get("evidence"), body.get("rater", ""),
                    )  # fmt: skip
                else:
                    result = session.save(
                        body["clip_id"], body.get("attempts", []), body.get("rater", ""),
                        bool(body.get("mark_done")),
                    )  # fmt: skip
            except (FolderRefused, KeyError, ValueError, TypeError) as error:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                return
            self._json(HTTPStatus.OK, result)

    return Handler


def serve(folder, port, gui_config_path, ready=None):
    session = Session(folder, gui_config_path)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(session))
    if ready is not None:
        ready(server, session)
    else:
        print(f"review-gui ({session.mode}): {session.folder.name}", flush=True)
        port = server.server_port
        print(f"접속 주소(Windows 브라우저): http://localhost:{port}/", flush=True)
        print(f"WSL 안에서: http://127.0.0.1:{port}/", flush=True)
        print("종료: Ctrl+C", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
