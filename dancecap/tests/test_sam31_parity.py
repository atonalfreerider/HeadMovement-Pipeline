"""SAM 3.1 parity check (dancecap.sam31_parity) and the shared SAM pod setup (dancecap.sam_pod) without a pod or data:
re-anchor candidate serialisation, pooling over phones, the parity verdict, mask agreement, the pod result import, the pod
script, and the code bundle / volume helpers."""
import io
import json
import subprocess
import tarfile

import numpy as np

from dancecap import e5_masks as E
from dancecap import sam31_parity as P
from dancecap import sam_pod

H, W = 30, 40


def rect(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


VIS = np.stack([rect(2, 2, 15, 28), rect(22, 2, 38, 28)])


def test_dets_json_round_trip():
    d = {7: {"lead": np.array([1.0, 2, 3, 4]), "follow": np.array([5.0, 6, 7, 8])}}
    j = json.loads(json.dumps(P.dets_to_json(d)))
    back = P.dets_from_json(j)
    assert list(back) == [7] and np.allclose(back[7]["follow"], [5, 6, 7, 8])
    assert P.dets_to_json(None) is None and P.dets_from_json(None) is None


def test_pool_and_verdict():
    good = [E.frame_metrics(VIS.copy(), VIS, VIS) for _ in range(10)]
    swapped = good[:5] + [E.frame_metrics(VIS[::-1].copy(), VIS, VIS)] + good[:4]
    s_good, s_sw = E.summarize(good), E.summarize(swapped)
    pooled = P.pool([s_good, s_sw], [good, swapped])
    assert pooled["frames"] == 20 and pooled["swaps"] == 2 and pooled["swaps_plus_drops"] == 2
    assert pooled["visible_dancer_frames"] == 40 and pooled["median_iou_visible"] == 1.0
    assert pooled["mean_recovery_frames"] == 1.0
    base = {"swaps_plus_drops": 2, "median_iou_visible": 0.80}
    assert P.parity_verdict({"sam31": {"swaps_plus_drops": 2, "median_iou_visible": 0.795}, "sam21": base, "prod": base})["pass"]
    v = P.parity_verdict({"sam31": {"swaps_plus_drops": 3, "median_iou_visible": 0.80}, "sam21": base})
    assert v["pass"] is False and "swaps+drops" in v["why"][0]
    v = P.parity_verdict({"sam31": {"swaps_plus_drops": 0, "median_iou_visible": 0.78}, "sam21": base})
    assert v["pass"] is False and "median IoU" in v["why"][0]
    assert P.parity_verdict({"sam21": base})["pass"] is None


def test_agreement_skips_frames_empty_in_both():
    a = np.stack([VIS, VIS, np.zeros_like(VIS)])
    b = np.stack([VIS, np.stack([VIS[0], np.zeros((H, W), bool)]), np.zeros_like(VIS)])
    ag = P.agreement(a, b)
    assert ag["lead"]["median"] == 1.0 and ag["lead"]["frames"] == 2
    assert ag["follow"]["frames"] == 2 and ag["follow"]["median"] == 0.5


def test_import_out(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "pdir", lambda take=P.TAKE: tmp_path / "par")
    src = tmp_path / "out.tar"
    with tarfile.open(src, "w") as tar:
        for name, data in (("out/sam31/06_sam.npz", b"x"), ("out/sam31/run.json", b'{"backend": "sam31"}'),
                           ("out/sam21/06_sam.npz", b"y"), ("out/rc.txt", b"rc sam31 0 sam21 0\n")):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tar.addfile(ti, io.BytesIO(data))
    got = P.import_out(src)
    assert got == {"sam21": ["06_sam.npz"], "sam31": ["06_sam.npz"]}
    assert (tmp_path / "par" / "runs" / "sam31" / "run.json").exists()
    assert (tmp_path / "par" / "pod" / "rc.txt").read_text().startswith("rc sam31 0")


def test_pod_script_renders_and_parses(tmp_path):
    s = P.POD_SCRIPT.format(prefix=sam_pod.PREFIX, pod_work=P.POD_WORK)
    f = tmp_path / "run.sh"
    f.write_text(s)
    assert subprocess.run(["bash", "-n", str(f)]).returncode == 0
    assert "--backend sam31 --smoke" in s and "--backend sam21" in s and "DANCECAP_SAM31_OFFLOAD=$SMOKE_OK" in s


def test_install_script_parses():
    assert subprocess.run(["bash", "-n", str(sam_pod.ENV_DIR / "install.sh")]).returncode == 0
    assert len(sam_pod.env_key()) == 12


def test_vroot_and_env_prefix():
    class Pod:
        volume = {"id": "v", "dc": "EU-RO-1", "mount": "/hmvol", "root": "hm"}
    assert sam_pod.vroot(Pod()) == "/hmvol/hm"
    Pod.volume = None
    assert sam_pod.vroot(Pod()) == ""
    pre = sam_pod.env_prefix({"SAM_PY": "/opt/hmsam/venv/bin/python", "X": "a b"})
    assert pre.startswith("export SAM_PY=/opt/hmsam/venv/bin/python ") and "X='a b'" in pre


def test_code_tar_holds_package_and_take(tmp_path):
    p = sam_pod.code_tar(tmp_path / "c.tar.gz", ["larissa_kadu_38"])
    with tarfile.open(p) as tar:
        names = set(tar.getnames())
    assert "dancecap/dancecap/dancers_sam31.py" in names and "dancecap/dancecap/sam31_parity.py" in names
    assert "dancecap/takes/larissa_kadu_38.toml" in names
    assert not any("__pycache__" in n for n in names)
    assert any(n.endswith("alignment_studio.json") for n in names)


def test_volume_rel_is_content_keyed():
    assert P.volume_rel("t", "abcdef0123456789") == "src/t/frames-abcdef012345.tar"


def test_solo_speed_only_counts_unshared_phones(tmp_path):
    def line(t, b, cam, sec, frames, wall):
        return f'[parity {t}] {b} {cam}: ' + json.dumps({"frames": frames, "seconds": sec, "wall_s": wall})
    (tmp_path / "sam21.log").write_text("\n".join([line("23:05:00", "sam21", "01", 100, 1000, 120),
                                                   line("23:10:00", "sam21", "02", 100, 1000, 120), "noise"]))
    (tmp_path / "sam31.log").write_text("\n".join([line("23:09:00", "sam31", "01", 150, 1000, 160),   # overlaps sam21
                                                   line("23:12:30", "sam31", "07", 105, 1000, 140),   # starts 23:10:10
                                                   line("23:15:00", "sam31", "09", 103, 1000, 145)]))
    out = P.solo_speed(tmp_path)
    assert out["sam21"] == {"cams": [], "s_per_frame": None}
    assert out["sam31"]["cams"] == ["07", "09"] and out["sam31"]["s_per_frame"] == 0.104


def test_install_publish_is_no_clobber(tmp_path):
    """install.sh's volume writes: per-writer temp names, first complete copy wins, the loser's temp is removed."""
    src = (sam_pod.ENV_DIR / "install.sh").read_text()
    fn = src[src.index("publish() {"):src.index("\n}\n", src.index("publish() {")) + 3]
    for must in ("tmp.$WRITER", ".sha256", "drop_vtar", "store_env"):
        assert must in src
    script = fn + f"""cd {tmp_path}; echo a > a; echo b > b
publish a T; echo "rc$?"; publish b T; echo "rc$?"; cat T; ls b 2>/dev/null || echo gone"""
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout.split()
    assert out == ["rc0", "rc1", "a", "gone"]
