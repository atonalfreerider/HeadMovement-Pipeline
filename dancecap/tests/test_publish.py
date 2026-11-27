"""dancecap.publish: the class bundle (keep list, one splat tier, no video/cameras/.meta/location), the content-addressed
shelf (manifest sha, stable version, shelf.json written last), consent as an informational record (never a refusal), and the dir target. Tmp tree only."""
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pipeline_fixtures import make_root  # noqa: E402
from _publish_fixtures import CAPTURE, CONSENT_HALF, make_class  # noqa: E402
from dancecap import publish as pub  # noqa: E402
from dancecap.pipeline import paths, takes  # noqa: E402


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.delenv("DANCECAP_LOCAL_JOB", raising=False)
    r = make_root(tmp_path)
    yield r
    paths.set_root(None)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def plan_for(take="synthclass", tier="quest_10k"):
    t, cap, src = pub.resolve(take)
    return pub.build_plan(t, cap, src, tier)


def test_publication_consent(root):
    make_class(root)
    cfg, _ = takes.load_cfg("synthclass")
    want = {"publication": {"lead": True, "follow": True}, "ok": True, "owner_attested": True}
    assert takes.publication_consent(cfg) == want
    # informational only (owner decision 2026-11-26): an explicit "no" is recorded as written but ok stays True
    make_class(root, "halfclass", consent=CONSENT_HALF)
    cfg, _ = takes.load_cfg("halfclass")
    assert takes.publication_consent(cfg) == {"publication": {"lead": True, "follow": False}, "ok": True,
                                              "owner_attested": True}
    # no [consent] section at all: every scope defaults to the owner's attestation (true)
    assert takes.publication_consent({}) == want


def test_bundle_keep_list_and_exclusions(root):
    make_class(root)
    p = plan_for()
    got = {f["path"] for f in p.files_list()}
    c = CAPTURE
    for want in (f"{c}/capture.json", f"{c}/times.json", f"{c}/audio.wav", f"{c}/smplx_lead.bin",
                 f"{c}/smplx_lead_skin.bin", f"{c}/figure1.json", f"{c}/timing.json", f"{c}/video_meta.json",
                 f"{c}/moves/moves.json", f"{c}/splats/quest_10k/lead.splatav", f"{c}/splats/quest_10k/lead.json",
                 "films/synthclass/direction.json", "films/synthclass/audio/synthclass_mix.wav",
                 "films/synthclass/chapters.json", "thumbs/synthclass.jpg"):
        assert want in got, want
    for path in got:
        low = path.lower()
        assert not low.endswith((".meta", ".hmj", ".mp4", ".txt")), path
        assert "/cameras/" not in low and "quest_8k" not in low, path
        assert path != f"{c}/splats/lead.splatav" and path != f"{c}/splats/lead.json"
        assert not path.startswith("/") and ".." not in path.split("/")
    vm = next(e for e in p.files if e.path.endswith("video_meta.json"))
    assert b"location" not in vm.data and json.loads(vm.data) == {"duration": 9.9, "frame_count": 100}
    # the auto film's mix is the capture's audio: the same blob
    by = {e.path: e.sha256 for e in p.files}
    assert by[f"{c}/audio.wav"] == by["films/synthclass/audio/synthclass_mix.wav"]
    le = p.library_entry
    assert le["direction"] == "films/synthclass/direction.json" and le["chaptersFile"] == "films/synthclass/chapters.json"
    assert le["thumbnail"] == "thumbs/synthclass.jpg" and le["available"] is True and le["capture"] == c
    assert {"id", "title", "subtitle", "capture", "thumbnail", "direction", "chaptersFile", "durationS", "available",
            "dialogue", "slowmoAudio"} <= set(le)
    d = json.loads(next(e for e in p.files if e.path.endswith("direction.json")).data)
    assert d["capture"] == c and d["segments"] and d["timeline"]["film_duration_s"] == le["durationS"]
    ch = json.loads(next(e for e in p.files if e.path.endswith("chapters.json")).data)["chapters"]
    assert len(ch) == 1 and ch[0]["startS"] == 0.0


def test_other_tier_and_version_stable(root):
    make_class(root)
    a, b = plan_for(), plan_for()
    assert a.version == b.version and len(a.version) == 12
    canon = json.dumps(a.files_list(), sort_keys=True, separators=(",", ":"))
    assert a.version == sha(canon.encode())[:12]
    q8 = plan_for(tier="quest_8k")
    assert q8.version != a.version
    assert any("splats/quest_8k/" in f["path"] for f in q8.files_list())
    assert not any("splats/quest_10k/" in f["path"] for f in q8.files_list())


def test_shelf_written_last_and_manifest_sha(root, monkeypatch):
    make_class(root)
    p = plan_for()
    order = []
    real = pub._write_json_atomic

    def spy(path, obj):
        order.append(Path(path).name)
        if Path(path).name == "shelf.json":   # everything the shelf points at exists by now
            m = pub.manifest_path("synthclass", "quest_10k", p.version)
            assert m.is_file()
            for f in json.loads(m.read_bytes())["files"]:
                assert pub.blob_path(f["sha256"]).is_file()
        real(path, obj)
    monkeypatch.setattr(pub, "_write_json_atomic", spy)
    ent = pub.to_shelf(p, "quest3", want=True)
    assert order[0] == "shelf.json" and "quest3.json" in order
    mb = pub.manifest_path("synthclass", "quest_10k", p.version).read_bytes()
    assert ent["manifest_sha256"] == sha(mb)
    man = json.loads(mb)
    assert man["version"] == p.version == pub.canonical_version(man["files"])
    assert man["tier"] == "quest_10k" and man["class_id"] == "synthclass" and man["schema"] == 1
    for f in man["files"]:
        assert sha(pub.blob_path(f["sha256"]).read_bytes()) == f["sha256"]
    shelf = json.loads(pub.shelf_path().read_text())
    assert shelf["synthclass"]["quest_10k"]["version"] == p.version
    assert shelf["synthclass"]["quest_10k"]["bytes"] == sum(f["size"] for f in man["files"])
    assert pub.read_wanted("quest3") == {"synthclass": True}


def test_consent_never_refuses_publish(root, capsys):
    """Owner decision 2026-11-26: consent is an informational record, never a gate."""
    make_class(root, "halfclass", consent=CONSENT_HALF)
    rc = pub.main(["halfclass", "--headset", "quest3", "--want"])
    err = capsys.readouterr().err
    assert rc == 0, err
    assert "consent" not in err
    assert "halfclass" in json.loads(pub.shelf_path().read_text())
    c = next(c for c in pub.discover() if c["class_id"] == "halfclass")
    assert c["blockers"] == [] and c["consent"]["follow"]["publication"] is False


def test_cli_dir_target_and_local_job(root, tmp_path):
    make_class(root)
    out = tmp_path / "out"
    rc = pub.main(["synthclass", "--target", "dir", "--out", str(out)])
    assert rc == 0
    d = out / "synthclass"
    man = json.loads((d / "manifest.json").read_text())
    for f in man["files"]:
        assert sha((d / f["path"]).read_bytes()) == f["sha256"]
    assert json.loads((d / "library_entry.json").read_text())["id"] == "synthclass"
    assert not (d / CAPTURE / "clip.mp4").exists() and not (d / CAPTURE / "cameras").exists()
    assert not pub.shelf_path().exists()      # the dir target never touches the shelf
    jobs = [json.loads(p.read_text()) for p in (paths.monitor_dir() / "jobs").glob("*.json")]
    assert any(j["label"] == "publish synthclass -> dir" and j["state"] == "ok" for j in jobs)


def test_cli_inside_local_jobs_does_not_register_twice(root, tmp_path, monkeypatch):
    make_class(root)
    monkeypatch.setenv("DANCECAP_LOCAL_JOB", "x")
    assert pub.main(["synthclass", "--headset", "quest3", "--want"]) == 0
    assert not (paths.monitor_dir() / "jobs").exists() or not list((paths.monitor_dir() / "jobs").glob("*.json"))
    assert pub.read_wanted("quest3") == {"synthclass": True}


def test_no_film_fails_with_command(root, capsys):
    src = make_class(root)
    (src / "audio.wav").unlink()
    rc = pub.main(["synthclass", "--dry-run"])
    err = capsys.readouterr().err
    assert rc == 4 and "python -m dancecap.film_library build --heat synthclass" in err
    c = next(c for c in pub.discover() if c["class_id"] == "synthclass")
    assert "no film" in c["blockers"]


def test_existing_film_direction_used(root):
    src = make_class(root)
    film = root / "work" / "synthclass" / "film"
    (film / "audio").mkdir(parents=True)
    (film / "direction.json").write_text(json.dumps({"name": "synth", "capture": CAPTURE, "segments": [
        {"id": "a_1", "film": [0, 9.9], "camera": {"mode": "orbit"}}], "timeline": {"film_duration_s": 9.9}}))
    (film / "audio" / "synth_mix.wav").write_bytes((src / "audio.wav").read_bytes())
    p = plan_for()
    paths_ = {f["path"] for f in p.files_list()}
    assert "films/synthclass/audio/synth_mix.wav" in paths_
    assert json.loads(next(e for e in p.files if e.path == "films/synthclass/direction.json").src.read_text())["name"] == "synth"
    # a film with camera-video shots is never published: an auto film replaces it
    (film / "direction.json").write_text(json.dumps({"name": "synth", "capture": CAPTURE, "segments": [
        {"id": "a_1", "film": [0, 9.9], "view_state": "pov", "camera": {"mode": "fly_to_camera"}}]}))
    p2 = plan_for()
    assert "films/synthclass/audio/synthclass_mix.wav" in {f["path"] for f in p2.files_list()}


def test_mesh_avatars_without_splats(root):
    src = make_class(root, splats=False)
    (src / "lead_albedo.png").write_bytes(b"png")
    p = plan_for()
    got = {f["path"] for f in p.files_list()}
    assert f"{CAPTURE}/lead_albedo.png" in got and not any("/splats/" in x for x in got)
    assert any("mesh avatars" in n for n in p.notes)
    assert os.environ.get("DANCECAP_LOCAL_JOB") is None
