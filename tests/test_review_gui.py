"""Judging GUI on a synthetic judge folder only (SYNTHETIC_FIXTURE)."""

import json
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from g1_failure import __main__ as cli
from g1_failure.replay import kinematic as km
from g1_failure.taxonomy import clips as clip_tools
from g1_failure.taxonomy import gui, outcomes, review

ROOT = Path(__file__).resolve().parents[1]
GUI_CONFIG = ROOT / "configs" / "taxonomy" / "review_gui.json"
TAXONOMY = ROOT / "configs" / "taxonomy" / "failure_mode.json"
CLIPS = ["R-0000aa", "R-0000bb"]
LAYOUT = km.layout_sidecar(
    ["front", "side", "top", "head"],
    {"front": "정면", "side": "측면", "top": "위", "head": "머리"},
    2,
    640,
    480,
)
OPENED = []


def _audit(event, args):
    if event == "open" and isinstance(args[0], (str, Path)):
        OPENED.append(str(args[0]))


sys.addaudithook(_audit)


@pytest.fixture(autouse=True)
def frames(monkeypatch):
    monkeypatch.setattr(clip_tools, "frame_count", lambda path: 100)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)  # taxonomy path in the GUI config is repository-relative
    taxonomy, sha = review.load_taxonomy(TAXONOMY)
    judge = tmp_path / "20990101T000000Z-taxonomy-v1-replay-fixture"
    (judge / "clips").mkdir(parents=True)
    (judge / "replays").mkdir()
    for clip in CLIPS:
        (judge / "clips" / f"{clip}.mp4").write_bytes(b"0123456789" * 10)
    (judge / "replays" / f"{CLIPS[0]}_replay.mp4").write_bytes(b"replay" * 10)
    (judge / "replays" / f"{CLIPS[0]}_replay_layout.json").write_text(json.dumps(LAYOUT))
    examples = judge / "reference_examples"
    examples.mkdir()
    (examples / "episode_000001_ego.mp4").write_bytes(b"ego" * 10)
    (examples / "episode_000001_replay.mp4").write_bytes(b"rep" * 10)
    (examples / "episode_000001_replay_layout.json").write_text(json.dumps(LAYOUT))
    review.write_csv(
        judge / "judge_sheet.csv", review.SHEET_COLUMNS, clip_tools.blank_sheet_rows(CLIPS, sha)
    )
    (judge / "README_JUDGE.md").write_text(clip_tools.judge_readme(taxonomy, sha), "utf-8")
    # admin files that must never be read, even when present
    (judge / "clip_map.csv").write_text("clip_id,episode_index\nR-0000aa,81\n")
    (judge / "admin").mkdir()
    (judge / "admin" / "clip_map.csv").write_text("clip_id,episode_index\nR-0000aa,81\n")
    return judge


def valid_attempt(**changes):
    attempt = {
        "attempt": 1,
        "clip_frame_first": 10,
        "clip_frame_last": 40,
        "stage": "CLOSING",
        "manner": "EMPTY_CLOSE",
        "bag_position": "FLOOR",
        "hand_state": "OPEN",
        "posture": "KNEELING",
        "recovery": "REAPPROACH",
        "unresolved_codes": [],
        "confidence": "M",
        "occlusion": "N",
        "evidence": "손가락이 닫혔지만 봉투가 손 밖에 있음",
        "replay_used": False,
        "nr_memo": "",
    }
    return attempt | changes


def test_categories_come_from_taxonomy_and_signals_are_not_sent(folder):
    session = gui.Session(folder, GUI_CONFIG)
    payload = session.payload()
    taxonomy, _ = review.load_taxonomy(TAXONOMY)
    allowed = review.allowed_codes(taxonomy)
    axes = {a["id"]: a for a in payload["taxonomy"]["axes"]}
    assert {k: {c["code"] for c in a["categories"]} for k, a in axes.items()} == allowed
    assert axes["manner"]["evidence"] == "영상만" and axes["hand_state"]["evidence"] == "영상만"
    assert axes["posture"]["evidence"] == "영상 + 재생 보조"
    text = json.dumps(payload, ensure_ascii=False)
    for secret in ("auxiliary_event", "non_blind", "81", "episode_index", "rerat"):
        assert secret not in text
    assert payload["rules"] == taxonomy["review_operations"]
    assert all(c["status"] == "pending" for c in payload["clips"])
    assert payload["clips"][1]["replay"] is None  # no replay -> "재생 없음"
    assert payload["clips"][0]["layout"] == LAYOUT and payload["clips"][1]["layout"] is None
    assert [v["id"] for v in payload["replay_views"]] == ["all", "front", "side", "top", "head"]
    assert [v["key"] for v in payload["replay_views"]] == ["1", "2", "3", "4", "5"]
    assert any("순서대로" in rule for rule in payload["extra_rules"])


def test_saved_sheet_passes_review_validate_and_backs_up(folder, capsys):
    session = gui.Session(folder, GUI_CONFIG)
    replay = valid_attempt(replay_used=True)
    result = session.save(CLIPS[0], [replay], "rater-a", mark_done=True)
    assert result["status"] == "done" and not any(result["errors"])
    columns, rows = review.read_csv(folder / "judge_sheet.csv")
    taxonomy, sha = review.load_taxonomy(TAXONOMY)
    errors, summary = review.validate_sheet(columns, rows, taxonomy, sha, set(CLIPS))
    assert errors == [] and summary["judged"] == 1 and summary["pending"] == 1
    assert rows[0]["evidence"].startswith("replay: ")
    cli.main(["review-validate", str(folder / "judge_sheet.csv")])  # raises SystemExit on errors
    assert "PASS review sheet" in capsys.readouterr().out
    backups = sorted(p.name for p in (folder / "backups").iterdir())
    assert any(n.startswith("judge_sheet_original_") for n in backups)
    assert any(n.startswith("judge_sheet_2") for n in backups)
    assert any(n.startswith("gui_drafts_") for n in backups)
    again = gui.Session(folder, GUI_CONFIG)  # reload from drafts
    assert again.status(CLIPS[0]) == "done"
    assert again.drafts["clips"][CLIPS[0]]["attempts"][0]["replay_used"] is True


def test_invalid_fields_are_reported_and_done_is_refused(folder):
    session = gui.Session(folder, GUI_CONFIG)
    bad = valid_attempt(stage="UNDETERMINED", clip_frame_last=150, confidence="")
    result = session.save(CLIPS[1], [bad], "rater-a", mark_done=True)
    assert result["mark_done_refused"] and result["status"] == "draft"
    errors = result["errors"][0]
    assert {"unresolved_codes", "clip_frame_last", "confidence"} <= set(errors)
    nr = valid_attempt(stage="UNDETERMINED", unresolved_codes=["NOT_REPRESENTABLE"])
    errors = session.save(CLIPS[1], [nr], "rater-a", mark_done=True)["errors"][0]
    assert set(errors) == {"nr_memo"}
    ok = session.save(CLIPS[1], [nr | {"nr_memo": "범주 밖 사례"}], "", mark_done=True)
    assert set(ok["errors"][0]) == {"rater"}
    ok = session.save(CLIPS[1], [nr | {"nr_memo": "범주 밖 사례"}], "rater-a", mark_done=True)
    assert ok["status"] == "done" and ok["not_representable"] == 1
    columns, rows = review.read_csv(folder / "judge_sheet.csv")
    assert "[NOT_REPRESENTABLE] 범주 밖 사례" in rows[1]["evidence"]
    # drafts are never written into the sheet
    session.save(CLIPS[0], [valid_attempt(stage="")], "rater-a", mark_done=False)
    _, rows = review.read_csv(folder / "judge_sheet.csv")
    assert review.is_pending(rows[0])


def test_evidence_round_trip():
    config = json.loads(GUI_CONFIG.read_text())
    attempt = {"evidence": "무릎 확인", "replay_used": True, "nr_memo": "메모"}
    text = gui.compose_evidence(attempt, config)
    assert text == "replay: 무릎 확인 [NOT_REPRESENTABLE] 메모"
    assert gui.split_evidence(text, config) == ("무릎 확인", True, "메모")
    assert gui.split_evidence("replay", config) == ("", True, "")
    assert gui.split_evidence("replaying", config) == ("replaying", False, "")


def get(port, path, headers=None):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers or {})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read(), dict(response.headers)
    except urllib.error.HTTPError as error:
        return error.code, error.read(), dict(error.headers)


def test_server_refuses_files_outside_allowlist_and_never_reads_clip_map(folder):
    OPENED.clear()
    session = gui.Session(folder, GUI_CONFIG)
    server = ThreadingHTTPServer(("127.0.0.1", 0), gui.make_handler(session))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_port
    try:
        assert server.server_address[0] == "127.0.0.1"
        status, body, _ = get(port, "/")
        assert status == 200 and "판정 GUI".encode() in body
        status, body, _ = get(port, "/api/session")
        assert status == 200 and json.loads(body)["mode"] == "judge"
        status, body, headers = get(port, f"/media/clips/{CLIPS[0]}.mp4", {"Range": "bytes=10-19"})
        assert status == 206 and body == b"0123456789" and headers["Content-Range"].endswith("/100")
        # 끝이 열린 요청은 MEDIA_CHUNK 단위로 끊어 보낸다(브라우저가 영상 전체를 한 번에 받지 않게).
        original_chunk = gui.MEDIA_CHUNK
        gui.MEDIA_CHUNK = 30
        try:
            status, body, headers = get(port, f"/media/clips/{CLIPS[0]}.mp4", {"Range": "bytes=0-"})
            assert status == 206 and len(body) == 30
            assert headers["Content-Range"] == "bytes 0-29/100"
            status, body, headers = get(
                port, f"/media/clips/{CLIPS[0]}.mp4", {"Range": "bytes=90-"}
            )
            assert status == 206 and len(body) == 10
            assert headers["Content-Range"] == "bytes 90-99/100"
        finally:
            gui.MEDIA_CHUNK = original_chunk
        for path in (
            "/media/clip_map.csv",
            "/media/admin/clip_map.csv",
            "/media/../judge_sheet.csv",
            "/media/clips/../clip_map.csv",
            "/media/%2e%2e/%2e%2e/etc/passwd",
            "/media/judge_sheet.csv",
            f"/media/{folder}/clips/{CLIPS[0]}.mp4",
        ):
            assert get(port, path)[0] == 403, path
        assert get(port, "/etc/passwd")[0] == 404
        body = json.dumps({"clip_id": CLIPS[0], "attempts": [valid_attempt()], "rater": "a"})
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/save", data=body.encode(), method="POST"
        )
        with urllib.request.urlopen(request) as response:
            assert json.loads(response.read())["status"] == "draft"
    finally:
        server.shutdown()
        server.server_close()
    assert not [p for p in OPENED if "clip_map" in p or "/admin" in p]
    assert any(p.endswith("judge_sheet.csv") for p in OPENED)


def test_final_judge_folder_is_refused(tmp_path):
    folder = tmp_path / "20261218T053415Z-taxonomy-v1-clips-446e80db"
    folder.mkdir()
    with pytest.raises(gui.FolderRefused):
        gui.Session(folder, GUI_CONFIG)


def test_trial_mode_has_no_judging(tmp_path):
    (tmp_path / "episode_000001_ego.mp4").write_bytes(b"e")
    (tmp_path / "episode_000001_replay.mp4").write_bytes(b"r")
    (tmp_path / "episode_000001_replay_layout.json").write_text(json.dumps(LAYOUT))
    (tmp_path / "episode_000002_ego.mp4").write_bytes(b"e")
    (tmp_path / "episode_000002_replay.mp4").write_bytes(b"r")
    (tmp_path / "episode_000003_ego.mp4").write_bytes(b"e")  # no replay: not listed
    session = gui.Session(tmp_path, GUI_CONFIG)
    payload = session.payload()
    assert payload["mode"] == "trial" and "taxonomy" not in payload
    assert [c["clip_id"] for c in payload["clips"]] == ["episode_000001", "episode_000002"]
    assert payload["clips"][0]["layout"] == LAYOUT and payload["clips"][1]["layout"] is None
    assert set(session.media) == {
        f"episode_00000{i}_{kind}.mp4" for i in (1, 2) for kind in ("ego", "replay")
    }
    with pytest.raises(gui.FolderRefused):
        session.save("episode_000001", [], "a", True)


def test_malformed_layout_sidecar_falls_back_to_full_view(tmp_path):
    path = tmp_path / "x_replay_layout.json"
    assert gui.read_layout(path) is None
    path.write_text("not json")
    assert gui.read_layout(path) is None
    path.write_text(json.dumps(LAYOUT | {"columns": 1}))  # views outside the grid
    assert gui.read_layout(path) is None
    path.write_text(json.dumps(LAYOUT))
    assert gui.read_layout(path) == LAYOUT


def test_page_has_clip_list_next_pending_and_view_keys():
    page = gui.STATIC.read_text(encoding="utf-8")
    for marker in ('id="clipList"', 'id="nextPending"', 'id="views"', "function nextPending"):
        assert marker in page
    assert "clipSelect" not in page


def test_normal_example_is_listed_apart_from_judge_clips(folder):
    session = gui.Session(folder, GUI_CONFIG)
    payload = session.payload()
    assert [c["clip_id"] for c in payload["clips"]] == CLIPS  # examples are never judge clips
    assert [e["clip_id"] for e in payload["examples"]] == ["episode_000001"]
    example = payload["examples"][0]
    assert example["video"] == "reference_examples/episode_000001_ego.mp4"
    assert example["layout"] == LAYOUT
    assert "reference_examples/episode_000001_replay.mp4" in session.media
    assert "판정 대상이 아니다" in payload["labels"]["example_notice"]
    with pytest.raises(gui.FolderRefused):
        session.save("episode_000001", [valid_attempt()], "a", True)
    page = gui.STATIC.read_text(encoding="utf-8")
    assert 'id="exampleBtn"' in page and "function enterExample" in page


def test_blank_attempt_is_never_saved_and_clip_stays_pending(folder):
    session = gui.Session(folder, GUI_CONFIG)
    blank = {
        "attempt": 1, "clip_frame_first": None, "clip_frame_last": None, "unresolved_codes": [],
        "confidence": "", "occlusion": "", "evidence": "", "replay_used": False, "nr_memo": "",
        "reviewed_at": "", **{field: "" for field in review.CATEGORY_FIELDS},
    }  # fmt: skip
    assert gui.is_blank_attempt(blank)
    assert not gui.is_blank_attempt(blank | {"clip_frame_first": 0})  # frame 0 is an entry
    assert not gui.is_blank_attempt(blank | {"stage": "CLOSING"})
    result = session.save(CLIPS[0], [blank], "rater-a", mark_done=False)
    assert result["status"] == "pending" and result["errors"] == []
    assert session.status(CLIPS[0]) == "pending" and CLIPS[0] not in session.drafts["clips"]
    _, rows = review.read_csv(folder / "judge_sheet.csv")
    assert review.is_pending(rows[0])
    # a filled attempt next to a blank one: only the filled one is kept
    result = session.save(CLIPS[0], [valid_attempt(), blank | {"attempt": 2}], "a", True)
    assert result["status"] == "done" and len(session.drafts["clips"][CLIPS[0]]["attempts"]) == 1


def two_stage(folder):
    _, sha = review.load_taxonomy(TAXONOMY)
    outcomes.write(folder / outcomes.FILE_NAME, outcomes.blank_rows(CLIPS, sha))
    return gui.Session(folder, GUI_CONFIG)


def test_one_stage_folder_has_no_outcomes(folder):
    assert gui.Session(folder, GUI_CONFIG).payload()["outcomes"] is None


def test_two_stage_no_and_undetermined_complete_without_attempts(folder):
    session = two_stage(folder)
    assert session.payload()["outcomes"][CLIPS[0]]["has_failure"] == ""
    assert session.status(CLIPS[0]) == "pending"
    # attempts are refused before stage 1 says YES
    with pytest.raises(gui.FolderRefused):
        session.save(CLIPS[0], [valid_attempt()], "rater-a", mark_done=True)
    # NO needs evidence; UNDETERMINED needs a taxonomy reason code
    assert not session.save_outcome(CLIPS[0], "NO", "", "", "rater-a")["ok"]
    assert not session.save_outcome(CLIPS[1], "UNDETERMINED", "", "가려짐", "rater-a")["ok"]
    assert not session.save_outcome(CLIPS[1], "UNDETERMINED", "MADE_UP", "가려짐", "r")["ok"]
    assert session.save_outcome(CLIPS[0], "NO", "", "한 번에 쥐고 들어 올림", "rater-a")["ok"]
    out = session.save_outcome(CLIPS[1], "UNDETERMINED", "OUT_OF_FRAME", "손이 화면 밖", "rater-a")
    assert out["ok"] and {c["status"] for c in out["clips"]} == {"done"}
    columns, rows = outcomes.read(folder / outcomes.FILE_NAME)
    _, sha = review.load_taxonomy(TAXONOMY)
    reasons = {c["code"] for c in review.load_taxonomy(TAXONOMY)[0]["unresolved_codes"]}
    errors, summary = outcomes.validate_file(columns, rows, reasons, sha, CLIPS)
    assert not errors and summary == {"YES": 0, "NO": 1, "UNDETERMINED": 1, "pending": 0}
    # the taxonomy sheet is untouched: both rows stay blank, NOT_REPRESENTABLE count unchanged
    _, sheet_rows = review.read_csv(folder / "judge_sheet.csv")
    assert all(review.is_pending(r) for r in sheet_rows)
    assert session.not_representable() == 0
    assert (folder / "backups" / "clip_outcomes_original.csv").exists()
    # reopening keeps the stage-1 answers
    assert gui.Session(folder, GUI_CONFIG).status(CLIPS[0]) == "done"


def test_two_stage_yes_then_attempts_and_switch_guard(folder):
    session = two_stage(folder)
    assert (
        session.save_outcome(CLIPS[0], "YES", "IGNORED", "", "rater-a")["row"]["unresolved_code"]
        == ""
    )
    assert session.status(CLIPS[0]) == "pending"  # YES alone is not complete
    result = session.save(CLIPS[0], [valid_attempt()], "rater-a", mark_done=True)
    assert result["status"] == "done"
    # NO is refused while saved attempts exist
    with pytest.raises(gui.FolderRefused):
        session.save_outcome(CLIPS[0], "NO", "", "없음", "rater-a")
    with pytest.raises(gui.FolderRefused):
        session.save_outcome(CLIPS[0], "MAYBE", "", "", "rater-a")


def test_two_stage_outcome_file_must_match_clips(folder):
    _, sha = review.load_taxonomy(TAXONOMY)
    outcomes.write(folder / outcomes.FILE_NAME, outcomes.blank_rows(CLIPS[:1], sha))
    with pytest.raises(gui.FolderRefused):
        gui.Session(folder, GUI_CONFIG)


def test_page_has_stage_one_buttons():
    page = gui.STATIC.read_text(encoding="utf-8")
    assert 'id="outcomeBox"' in page and 'Q.send("outcome"' in page
    assert 'outcome: "/api/outcome"' in gui.SAVE_QUEUE.read_text(encoding="utf-8")
    assert 'YES: "있음", NO: "없음", UNDETERMINED: "판정 불가"' in page
    assert (
        'for (const id of ["attemptTabs", "attempts", "attemptRow"]) $(id).hidden = !yes;' in page
    )


def test_page_judging_panel_timeline_rules_and_remembered_settings():
    page = gui.STATIC.read_text(encoding="utf-8")
    # judging input on the right from the start, one axis at a time, rules collapsible
    assert '<aside id="judgeArea"' in page and '<details class="rules" id="rulesPanel"' in page
    assert "if (!attempts.length) attempts.push(blankAttempt(1));" in page
    assert 'axisMode = store.get("g1-review-axis-mode", "one")' in page
    # timeline with cursor, start/end marks and click/drag seeking
    assert 'id="timeline"' in page and "function renderMarks" in page
    assert '"pointerdown"' in page and '"pointermove"' in page
    # side view by default, last view remembered; rater name remembered
    assert 'view = store.get("g1-review-view-v2", "side")' in page
    assert 'store.set("g1-review-rater"' in page and 'store.get("g1-review-rater", "")' in page
    # blank attempts are filtered before saving
    assert "attempts.filter((a) => !isBlank(a))" in page


# ---- save safety: server down while judging -> browser stash -> automatic resend --------------
NODE = shutil.which("node")
DRIVER = Path(__file__).with_name("js") / "save_queue_driver.js"


class Server:
    """A review-gui server on a fixed port that can be stopped and started again."""

    def __init__(self, folder, port=0):
        self.session = gui.Session(folder, GUI_CONFIG)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), gui.make_handler(self.session))
        self.port = self.httpd.server_port
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def drive(port, folder_key, storage, steps):
    spec = {
        "queue": str(gui.SAVE_QUEUE),
        "base": f"http://127.0.0.1:{port}",
        "folderKey": folder_key,
        "storageFile": str(storage),
        "steps": steps,
    }
    done = subprocess.run(
        [NODE, str(DRIVER), json.dumps(spec)], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_health_and_folder_key_do_not_show_the_folder_name(folder):
    server = Server(folder)
    try:
        status, body, _ = get(server.port, "/api/health")
        health = json.loads(body)
        assert status == 200 and health["ok"] and health["mode"] == "judge"
        assert health["folder_key"] == server.session.payload()["folder_key"]
        assert folder.name not in body.decode() and "rerat" not in body.decode()
        status, body, headers = get(server.port, "/save_queue.js")
        assert status == 200 and b"createSaveQueue" in body
        assert headers["Content-Type"].startswith("text/javascript")
    finally:
        server.stop()


def test_page_shows_connection_banner_and_save_state_without_browser_popups():
    page = gui.STATIC.read_text(encoding="utf-8")
    assert 'id="netBanner"' in page and "서버 연결 끊김, 저장되지 않음" in page
    assert 'id="saveState"' in page and '"저장됨 " + hms(Q.lastSaved)' in page
    assert 'st.textContent = "저장 안 됨"' in page
    assert '<script src="/save_queue.js"></script>' in page and "setInterval(" in page
    for popup in ("alert(", "confirm(", "prompt(", "beforeunload"):
        assert popup not in page
    assert 'fetch("/api/save"' not in page  # every save goes through the queue


@pytest.mark.skipif(NODE is None, reason="node is needed to run the page's save queue")
def test_save_while_server_down_is_stashed_then_resent_on_reconnect(folder, tmp_path):
    two_stage(folder)  # stage 1 + attempts: the resend order matters (YES before attempts)
    storage = tmp_path / "browser_storage.json"
    server = Server(folder)
    port, key = server.port, server.session.folder_key
    server.stop()  # server goes down while judging
    yes = {"clip_id": CLIPS[0], "has_failure": "YES", "unresolved_code": "", "evidence": "",
           "rater": "rater-a"}  # fmt: skip
    attempt = {"clip_id": CLIPS[0], "attempts": [valid_attempt()], "rater": "rater-a",
               "mark_done": True}  # fmt: skip
    unknown = {"clip_id": "R-ffffff", "attempts": [valid_attempt()], "rater": "rater-a",
               "mark_done": False}  # fmt: skip
    out = drive(port, key, storage, [
        {"op": "send", "kind": "outcome", "clipId": CLIPS[0], "body": yes},
        {"op": "send", "kind": "save", "clipId": CLIPS[0], "body": attempt},
        {"op": "send", "kind": "save", "clipId": "R-ffffff", "body": unknown},
        {"op": "ping"},
    ])  # fmt: skip
    assert [r["status"] for r in out["results"][:3]] == ["stashed"] * 3
    assert out["results"][3] == {"op": "ping", "online": False, "mismatch": False, "flushed": []}
    assert len(out["entries"]) == 3 and not out["online"] and not out["saved"]
    assert not (folder / "backups").exists()  # nothing reached the folder

    # another judge folder's server on the same address: nothing is sent to it
    other = folder.with_name(folder.name + "-other")
    shutil.copytree(folder, other)
    server = Server(other, port)
    try:
        out = drive(port, key, storage, [{"op": "ping"}])
    finally:
        server.stop()
    assert out["results"][0] == {"op": "ping", "online": False, "mismatch": True, "flushed": []}
    assert len(out["entries"]) == 3 and not (other / "backups").exists()

    # the same folder's server is back: stashed saves are sent, oldest first, and removed
    server = Server(folder, port)
    try:
        out = drive(port, key, storage, [{"op": "ping"}, {"op": "ping"}])
        assert server.session.status(CLIPS[0]) == "done"
    finally:
        server.stop()
    first, second = out["results"]
    assert first["online"] and first["flushed"] == [
        {"clip_id": CLIPS[0], "status": "saved"},
        {"clip_id": CLIPS[0], "status": "saved"},
        {"clip_id": "R-ffffff", "status": "refused"},
    ]
    assert second["flushed"] == []  # a refused entry is kept, marked, and not retried
    assert out["entries"] == [
        {"kind": "save", "clip_id": "R-ffffff", "refused": "unknown clip R-ffffff"}
    ]
    assert out["online"] and out["saved"]
    # the resent save passed the usual sheet validation
    columns, rows = review.read_csv(folder / "judge_sheet.csv")
    taxonomy, sha = review.load_taxonomy(TAXONOMY)
    errors, summary = review.validate_sheet(columns, rows, taxonomy, sha, set(CLIPS))
    assert errors == [] and summary["judged"] == 1
    _, outcome_rows = outcomes.read(folder / outcomes.FILE_NAME)
    assert {r["clip_id"]: r["has_failure"] for r in outcome_rows}[CLIPS[0]] == "YES"


@pytest.mark.skipif(NODE is None, reason="node is needed to run the page's save queue")
def test_resent_save_still_follows_the_sheet_rules(folder, tmp_path):
    """A stash refused by the server's validation (stage 1 not YES) stays and is not retried."""
    two_stage(folder)
    storage = tmp_path / "browser_storage.json"
    server = Server(folder)
    port, key = server.port, server.session.folder_key
    server.stop()
    attempt = {"clip_id": CLIPS[1], "attempts": [valid_attempt()], "rater": "rater-a",
               "mark_done": True}  # fmt: skip
    drive(port, key, storage, [{"op": "send", "kind": "save", "clipId": CLIPS[1], "body": attempt}])
    server = Server(folder, port)
    try:
        out = drive(port, key, storage, [{"op": "ping"}])
        assert server.session.status(CLIPS[1]) == "pending"
    finally:
        server.stop()
    assert out["results"][0]["flushed"] == [{"clip_id": CLIPS[1], "status": "refused"}]
    assert out["entries"][0]["refused"].startswith("stage 1 first")
    _, rows = review.read_csv(folder / "judge_sheet.csv")
    assert all(review.is_pending(row) for row in rows)
