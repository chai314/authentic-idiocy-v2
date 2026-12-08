"""Tests for the audit fixes: LoRA adapter check, SSRF guard, eval failures, incomplete stores,
order-independent seeds, holdout strata. Toy data only; no network, no real models."""

import json
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze as A

from authidiocy import safe_fetch as sf
from authidiocy.seeds import HASHED, POSITIONAL, chunk_seed, seed_scheme_for, stable_seed
from authidiocy.store import ScoreStore


# ---------------------------------------------------------------- 1. LoRA needs its adapter
def _tiny_clip():
    from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection

    cfg = CLIPVisionConfig(image_size=32, patch_size=8, hidden_size=32, intermediate_size=37,
                           num_hidden_layers=1, num_attention_heads=4, projection_dim=16)
    proc = CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32})
    return CLIPVisionModelWithProjection(cfg), proc


def test_lora_without_adapter_raises_but_injected_model_works(tmp_path, monkeypatch):
    from authidiocy.detectors.trained import TrainedDetector, save_head

    save_head(np.ones(16), 0.0, tmp_path / "lora-x", {"stage": "lora"})
    with pytest.raises(FileNotFoundError, match="adapter"):
        TrainedDetector(tmp_path / "lora-x", device="cpu")  # would load the model itself
    model, proc = _tiny_clip()  # tests inject a model: no adapter needed
    TrainedDetector(tmp_path / "lora-x", device="cpu", model=model, processor=proc)
    save_head(np.ones(16), 0.0, tmp_path / "probe-x", {"stage": "probe"})
    from authidiocy.detectors import trained

    calls = []

    def fake_load(clip_id, device, adapter):  # never download CLIP in a test
        calls.append(adapter)
        return model, proc

    monkeypatch.setattr(trained, "load_clip", fake_load)
    TrainedDetector(tmp_path / "probe-x", device="cpu")  # a probe needs no adapter
    assert calls == [None]
    (tmp_path / "lora-x" / "adapter").mkdir()
    TrainedDetector(tmp_path / "lora-x", device="cpu")  # LoRA with its adapter dir present
    assert calls[-1] == tmp_path / "lora-x" / "adapter"


# ---------------------------------------------------------------- 2a. SSRF guard
@pytest.mark.parametrize("addr", ["127.0.0.1", "10.1.2.3", "192.168.0.5", "172.16.0.1",
                                  "169.254.169.254", "0.0.0.0", "224.0.0.1", "240.0.0.1",
                                  "100.64.0.1", "::1", "::", "fe80::1", "fc00::1", "ff02::1",
                                  "::ffff:127.0.0.1", "::ffff:10.0.0.1"])
def test_non_public_addresses_rejected(addr):
    assert not sf.is_public_ip(addr)


@pytest.mark.parametrize("addr", ["93.184.216.34", "8.8.8.8", "2606:4700:4700::1111"])
def test_public_addresses_allowed(addr):
    assert sf.is_public_ip(addr)


def resolver_for(table):
    def resolve(host, port, type=0):
        addrs = table[host]
        return [(socket.AF_INET6 if ":" in a else socket.AF_INET, socket.SOCK_STREAM, 6, "",
                 (a, port)) for a in addrs]
    return resolve


class FakeResp:
    def __init__(self, status=200, body=b"", location=None):
        self.status_code, self.body = status, body
        self.headers = {"Location": location} if location else {}
        self.is_redirect = location is not None

    def iter_content(self, n):
        for i in range(0, len(self.body), n):
            yield self.body[i:i + n]

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def close(self):
        pass


RES = resolver_for({"good.example": ["93.184.216.34"], "evil.example": ["10.0.0.7"],
                    "mixed.example": ["93.184.216.34", "127.0.0.1"], "v6.example": ["::1"]})


def test_check_url_rejects_bad_hosts_and_schemes():
    sf.check_url("https://good.example/a.png", RES)
    for bad in ("http://evil.example/", "http://mixed.example/", "http://v6.example/",
                "ftp://good.example/x", "file:///etc/passwd", "http://127.0.0.1/",
                "http://[::1]:8080/", "http:///nohost"):
        with pytest.raises(sf.UnsafeURL):
            sf.check_url(bad, resolver_for({"127.0.0.1": ["127.0.0.1"], "::1": ["::1"],
                                            **{h: a for h, a in [("evil.example", ["10.0.0.7"]),
                                                                 ("mixed.example",
                                                                  ["93.184.216.34", "127.0.0.1"]),
                                                                 ("v6.example", ["::1"]),
                                                                 ("good.example",
                                                                  ["93.184.216.34"])]}}))


def test_fetch_follows_public_redirect_and_blocks_private_hop():
    hops = {"https://good.example/a": FakeResp(302, location="https://good.example/b"),
            "https://good.example/b": FakeResp(200, b"IMG")}
    got = sf.fetch_bytes("https://good.example/a", 100,
                         get=lambda u, **kw: hops[u], resolver=RES)
    assert got == b"IMG"
    hops = {"https://good.example/a": FakeResp(302, location="http://evil.example/secret")}
    seen = []

    def get(u, **kw):
        seen.append(u)
        assert kw["allow_redirects"] is False
        return hops[u]

    with pytest.raises(sf.UnsafeURL, match="non-public"):
        sf.fetch_bytes("https://good.example/a", 100, get=get, resolver=RES)
    assert seen == ["https://good.example/a"]  # the private hop was never requested


def test_fetch_redirect_limit_and_size_limit():
    loop = FakeResp(302, location="https://good.example/a")
    with pytest.raises(sf.UnsafeURL, match="redirects"):
        sf.fetch_bytes("https://good.example/a", 100, max_redirects=3,
                       get=lambda u, **kw: loop, resolver=RES)
    n = []
    chain = {f"https://good.example/{i}": FakeResp(302, location=f"https://good.example/{i + 1}")
             for i in range(3)}
    chain["https://good.example/3"] = FakeResp(200, b"ok")  # exactly 3 redirects: allowed
    assert sf.fetch_bytes("https://good.example/0", 100, get=lambda u, **kw: chain[u],
                          resolver=RES) == b"ok"
    del n
    with pytest.raises(sf.UnsafeURL, match="larger"):
        sf.fetch_bytes("https://good.example/x", 10,
                       get=lambda u, **kw: FakeResp(200, b"x" * 100), resolver=RES)


# ---------------------------------------------------------------- toy score stores
GENS = ["G1", "G2"]


def toy_manifest(per_gen_test=5):
    rows = []
    for i in range(6):
        rows.append({"id": f"r/c{i}", "label": 0, "generator": "Real", "set": "calib"})
    for i in range(4):
        rows.append({"id": f"r/t{i}", "label": 0, "generator": "Real", "set": "test"})
    for g in GENS:
        for i in range(per_gen_test):
            rows.append({"id": f"f/{g}{i}", "label": 1, "generator": g, "set": "test"})
    return pd.DataFrame(rows)


def write_store(root, key, ids, rng):
    st = ScoreStore(root, key, {"a": 1})
    for i in ids:
        st.add(i, 0, float(rng.normal() + (2 if i.startswith("f/") else 0)))
    st.flush()


@pytest.fixture
def toy(tmp_path, monkeypatch):
    man = toy_manifest()
    man.to_csv(tmp_path / "main.csv", index=False)
    for name, val in (("MANIFEST", tmp_path / "main.csv"), ("HOLDOUT", tmp_path / "none.csv"),
                      ("STORE", tmp_path / "scores"), ("CAL", tmp_path / "calib"),
                      ("RES", tmp_path / "results")):
        monkeypatch.setattr(A, name, val)
    return man, tmp_path


# ---------------------------------------------------------------- 3. eval failures
def test_cmd_eval_collects_failures_and_exits_nonzero(monkeypatch, capsys):
    seen = []

    def fake(key, how):
        seen.append(key)
        if key == "bad":
            raise ValueError("boom")

    monkeypatch.setattr(A, "eval_one", fake)
    with pytest.raises(SystemExit) as e:
        A.cmd_eval(["a", "bad", "c"], "auto")
    assert e.value.code == 1 and seen == ["a", "bad", "c"]  # kept going after the failure
    assert "bad: ValueError: boom" in capsys.readouterr().err
    A.cmd_eval(["a", "c"], "auto")  # all fine: no exit


def test_calibration_only_key_is_not_a_failure(toy, capsys):
    man, tmp = toy
    rng = np.random.default_rng(0)
    write_store(tmp / "scores", "toy__raw", [i for i in man.id if "/c" in i], rng)
    A.cmd_eval(["toy__raw"], "auto")  # must not raise
    assert "no labelled test rows" in capsys.readouterr().out
    assert (tmp / "calib" / "toy__raw.json").exists()


def test_missing_store_is_a_failure(toy):
    with pytest.raises(SystemExit):
        A.cmd_eval(["nothing__raw"], "auto")


# ---------------------------------------------------------------- 6. incomplete sub-sampled stores
def test_incomplete_subsample_detection():
    man = toy_manifest(per_gen_test=5)
    full = man.assign(score=0.0)
    assert A.incomplete_subsample("k__raw__sub30", full, man) is None  # min(30, 5) = 5 present
    assert A.incomplete_subsample("k__raw__sub3", full, man) is None  # more than asked is fine
    assert A.incomplete_subsample("k__raw", full.iloc[:-3], man) is None  # not a sub store
    short = full[~full.id.isin(["f/G23", "f/G24"])]  # G2 has 3 of 5... but sub8 wants 5
    msg = A.incomplete_subsample("k__raw__sub8", short, man)
    assert msg and "G2 3/5" in msg
    assert A.incomplete_subsample("k__raw__sub3", short, man) is None  # sub3 wants only 3
    gone = full[full.generator != "G1"]
    assert "G1 0/5" in A.incomplete_subsample("k__jpeg96__sub15__tag", gone, man)
    # the pattern needs the whole token: "sub" inside another word is not a sub store
    assert A.incomplete_subsample("k__subtle", gone, man) is None


def test_eval_skips_incomplete_store_without_failing(toy, capsys):
    man, tmp = toy
    rng = np.random.default_rng(1)
    ids = [i for i in man.id if i != "f/G10"]  # one fake missing: 4 of 5 for G1
    write_store(tmp / "scores", "toy__raw__sub5", ids, rng)
    write_store(tmp / "scores", "toy__raw__sub4", ids, rng)  # wants 4: complete
    A.cmd_eval(["toy__raw__sub5", "toy__raw__sub4"], "auto")
    out = capsys.readouterr().out
    assert "SKIPPED" in out and "G1 4/5" in out
    assert not (tmp / "results" / "toy__raw__sub5").exists()
    assert not (tmp / "calib" / "toy__raw__sub5.json").exists()
    assert (tmp / "results" / "toy__raw__sub4" / "per_generator.csv").exists()


# ---------------------------------------------------------------- 7. seeds
def test_stable_seed_ignores_position_and_depends_on_id_and_base():
    ids = [f"validation/{i}" for i in range(200)]
    a = {i: stable_seed(i, 0) for i in ids}
    b = {i: stable_seed(i, 0) for i in reversed(ids)}
    assert a == b and len(set(a.values())) == len(ids)
    assert stable_seed("x", 1) != stable_seed("x", 0)
    assert 0 <= stable_seed("x", 0) < 2**31


def test_chunk_seed_schemes():
    ids = ["a", "b", "c"]
    assert chunk_seed(POSITIONAL, 2, ids, 32) == 2 * 1_000_003 + 32  # the old behaviour
    # resuming (fewer ids done, different start index) must not change a hashed seed
    assert chunk_seed(HASHED, 0, ids, 0) == chunk_seed(HASHED, 0, ids, 5000) == stable_seed("a")


def test_seed_scheme_for_resume(tmp_path):
    assert seed_scheme_for(tmp_path / "new") == (HASHED, False)
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "config.json").write_text(json.dumps({"seed": 0}))
    assert seed_scheme_for(tmp_path / "old") == (POSITIONAL, True)
    (tmp_path / "hashed").mkdir()
    (tmp_path / "hashed" / "config.json").write_text(json.dumps({"seed_scheme": HASHED}))
    assert seed_scheme_for(tmp_path / "hashed") == (HASHED, False)


def test_store_accepts_seed_scheme_added_later(tmp_path):
    ScoreStore(tmp_path, "k", {"seed": 0})
    st = ScoreStore(tmp_path, "k", {"seed": 0, "seed_scheme": POSITIONAL})  # legacy resume
    assert st.config()["seed_scheme"] == POSITIONAL
    with pytest.raises(ValueError):
        ScoreStore(tmp_path, "k", {"seed_scheme": HASHED})


# ---------------------------------------------------------------- 4. holdout exclusions and strata
def test_holdout_manifest_drops_train_pool_sha1(tmp_path, monkeypatch):
    pd.DataFrame({"id": ["h/0", "h/1", "h/2"], "sha1": ["a", "b", "c"], "label": [0, 0, 1]}
                 ).to_csv(tmp_path / "holdout.csv", index=False)
    pd.DataFrame({"id": ["t/0"], "sha1": ["b"], "label": [0], "huge": [1]}
                 ).to_csv(tmp_path / "pool.csv", index=False)
    monkeypatch.setattr(A, "HOLDOUT", tmp_path / "holdout.csv")
    monkeypatch.setattr(A, "TRAIN_POOL", tmp_path / "pool.csv")
    assert A.holdout_manifest().id.tolist() == ["h/0", "h/2"]


def test_strata_rows_toy():
    # 4 small reals (long side 300), 2 mid (800), 4 large (2000), 6 fakes
    ls = np.array([300] * 4 + [800] * 2 + [2000] * 4 + [1500] * 6)
    y = np.array([0] * 10 + [1] * 6)
    o = np.array([0.1, 0.2, 0.3, 0.9,  # small: one real above thr=0.5
                  0.1, 0.2,  # mid
                  0.8, 0.9, 0.7, 0.2,  # large: three above thr
                  0.95, 0.9, 0.85, 0.8, 0.75, 0.7])
    rows = {r["stratum"]: r for r in A.strata_rows("d", "k", y, o, ls, 0.5)}
    assert {r: rows[r]["n_real"] for r in rows} == {"small": 4, "mid": 2, "large": 4, "all": 10}
    assert rows["small"]["fpr_at_main_threshold"] == pytest.approx(0.25)
    assert rows["large"]["fpr_at_main_threshold"] == pytest.approx(0.75)
    assert rows["all"]["fpr_at_main_threshold"] == pytest.approx(0.4)
    assert rows["mid"]["auc"] == 1.0 and rows["large"]["auc"] < rows["small"]["auc"]
    assert all(r["n_fake"] == 6 for r in rows.values())
    # a stratum boundary: 640 is small, 1024 is large
    ls2 = np.array([640, 641, 1023, 1024, 1500, 1500])
    y2 = np.array([0, 0, 0, 0, 1, 1])
    got = {r["stratum"]: r["n_real"] for r in A.strata_rows("d", "k", y2, np.arange(6.0), ls2,
                                                            float("nan"))}
    assert got == {"small": 1, "mid": 2, "large": 1, "all": 4} or "large" not in got


def test_random_init_unet_seed_key_and_weights():
    pytest.importorskip("diffusers")
    import torch
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from authidiocy.detectors.manifold import ManifoldCriterion

    torch.manual_seed(0)
    vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4,
                        block_out_channels=(8, 8), norm_num_groups=8, layers_per_block=1,
                        down_block_types=("DownEncoderBlock2D",) * 2,
                        up_block_types=("UpDecoderBlock2D",) * 2)
    unet = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4,
                                block_out_channels=(32, 32), layers_per_block=1,
                                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                                cross_attention_dim=16, attention_head_dim=8, norm_num_groups=8)
    clip, proc = _tiny_clip()
    comps = {"vae": vae, "unet": unet, "scheduler": DDPMScheduler(), "clip": clip,
             "clip_processor": proc, "encode_text": lambda p: torch.zeros(len(p), 77, 16)}

    m0 = ManifoldCriterion(unet_mode="random_init", unet_seed=0, device="cpu", components=comps)
    m1 = ManifoldCriterion(unet_mode="random_init", unet_seed=1, device="cpu", components=comps)
    m_sd2 = ManifoldCriterion(model_id="sd2-community/stable-diffusion-2-base",
                              unet_mode="random_init", unet_seed=2, device="cpu", components=comps)
    assert m0.key().endswith("_random_init")
    assert m1.key().endswith("_random_init_useed1")
    assert "stable-diffusion-2-base_random_init_useed2" in m_sd2.key()
    w0 = next(m0.unet.parameters()).detach()
    w1 = next(m1.unet.parameters()).detach()
    assert not torch.allclose(w0, w1)


def test_colab_notebook_parses_and_extract_cli_has_flags():
    import ast
    import subprocess

    nb_path = ROOT / "notebooks" / "colab_audit_followups.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4
    for i, cell in enumerate(code_cells):
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        ast.parse(src, filename=f"colab_cell_{i}")

    out = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts" / "extract.py"), "--help"], text=True
    )
    assert "--unet-seed" in out and "--model-id" in out
