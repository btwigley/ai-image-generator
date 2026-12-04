"""Regression tests for the generator's output safety and job control.

No provider is contacted: the OpenAI client and fal.ai calls are stubbed, and
every file goes to a pytest tmp_path.
"""

import base64
import io
import json
import sys
import threading
import types
from pathlib import Path

import httpx
import openai
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app as webapp  # noqa: E402
import batch_image_generator as big  # noqa: E402

PNG_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 32).decode()
CHAR = {"name": "audit", "core": "A small test robot.", "style": "", "negative": ""}


@pytest.fixture
def out(tmp_path, monkeypatch):
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    monkeypatch.setattr(webapp, "DEFAULT_OUTPUT_DIR", out_dir)
    monkeypatch.setattr(webapp.time, "sleep", lambda s: None)
    monkeypatch.setattr(webapp, "get_api_key", lambda provider="openai": "test-key")
    webapp._jobs.clear()
    return out_dir


def _new_job(job_id):
    with webapp._jobs_lock:
        webapp._jobs[job_id] = {"status": "starting", "total": 0, "completed": 0, "failed": 0,
                                "log": [], "last_images": [], "cancelled": False}


def _fake_openai(monkeypatch, on_call=None):
    calls = []

    class Images:
        def generate(self, **params):
            calls.append(params)
            if on_call:
                on_call()
            return types.SimpleNamespace(
                data=[types.SimpleNamespace(b64_json=PNG_B64) for _ in range(params.get("n", 1))]
            )

        edit = generate

    class OpenAI:
        def __init__(self, api_key=None):
            self.images = Images()

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=OpenAI))
    return calls


def _row(scene, category="morning"):
    return {"scene": scene, "outfit": "a red scarf", "category": category}


# ── OPEN_SOURCE-01: concurrent jobs keep every paid image ────────

def test_two_simultaneous_jobs_keep_both_images(out, monkeypatch):
    # Without serialization both jobs reach the provider together and pick
    # the same file index; the barrier makes that overlap certain.
    barrier = threading.Barrier(2, timeout=0.3)

    def overlap():
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass  # the second job is waiting for the first: no overlap

    _fake_openai(monkeypatch, on_call=overlap)
    settings = {"model": "gpt-image-1", "format": "png", "use_references": False}
    threads = []
    for job_id, scene in (("aaaa0001", "reading a map"), ("aaaa0002", "watering plants")):
        _new_job(job_id)
        t = threading.Thread(target=webapp._generation_worker,
                             args=(job_id, dict(CHAR), [_row(scene)], settings, []), daemon=True)
        threads.append(t)
        t.start()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()

    files = sorted(p.name for p in (out / "audit" / "morning").iterdir())
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    entries = {k: v for k, v in manifest.items() if k != "_meta"}
    assert len(files) == 2
    assert len(entries) == 2
    assert len({e["prompt_hash"] for e in entries.values()}) == 2
    assert sorted(Path(e["filename"]).name for e in entries.values()) == files


def test_save_image_never_overwrites_an_existing_file(tmp_path):
    first = big.save_image(PNG_B64, tmp_path, "audit", "morning", 1, "png")
    first.write_bytes(b"earlier paid result")
    second = big.save_image(PNG_B64, tmp_path, "audit", "morning", 1, "png")
    assert first != second
    assert first.read_bytes() == b"earlier paid result"
    assert big.file_index_of(second) == 2


# ── AIG-01: stale receipts allow a new generation ──────────────

@pytest.mark.parametrize(("num_images", "delete_in_gallery"), [(1, True), (2, False)])
def test_missing_image_can_be_regenerated(out, monkeypatch, num_images, delete_in_gallery):
    calls = _fake_openai(monkeypatch)
    monkeypatch.setattr(webapp, "REFS_DIR", out / "refs")
    finished = threading.Event()
    worker = webapp._generation_worker

    def notify_on_finish(*args):
        try:
            worker(*args)
        finally:
            finished.set()

    monkeypatch.setattr(webapp, "_generation_worker", notify_on_finish)
    client = webapp.app.test_client()
    request_data = {
        "character": CHAR,
        "variations": [_row("sorting small bolts")],
        "settings": {"model": "gpt-image-1", "format": "png", "n": num_images},
    }

    def generate():
        finished.clear()
        response = client.post("/api/generate", json=request_data)
        assert response.status_code == 200
        assert finished.wait(timeout=3)
        info = client.get(f"/api/generate/{response.json['job_id']}").json
        assert info["status"] == "completed"
        return info["completed"]

    assert generate() == 1
    original = client.get("/api/gallery/audit").json
    assert len(original) == num_images
    assert generate() == 0
    assert len(calls) == 1

    missing = original[0]["path"]
    if delete_in_gallery:
        deletion = client.post("/api/gallery/audit/delete", json={"paths": [missing]})
        assert deletion.json["deleted"] == 1
    else:
        (out / missing).unlink()
    assert len(client.get("/api/gallery/audit").json) == num_images - 1

    assert generate() == 1
    assert len(calls) == 2
    regenerated = client.get("/api/gallery/audit").json
    assert len(regenerated) == 2 * num_images - 1
    assert missing not in {image["path"] for image in regenerated}
    assert generate() == 0
    assert len(calls) == 2

@pytest.mark.parametrize("change", ["model", "format", "reference"])
def test_web_generation_uses_requested_settings_and_reference_contents(out, monkeypatch, change):
    calls = _fake_openai(monkeypatch)
    refs_dir = out / "refs"
    monkeypatch.setattr(webapp, "REFS_DIR", refs_dir)
    finished = threading.Event()
    worker = webapp._generation_worker

    def notify_on_finish(*args):
        try:
            worker(*args)
        finally:
            finished.set()

    monkeypatch.setattr(webapp, "_generation_worker", notify_on_finish)
    client = webapp.app.test_client()
    row = _row("sorting small bolts")
    settings = {"model": "gpt-image-1", "format": "png", "n": 1}
    reference = refs_dir / "audit" / "fixture.png"
    if change == "reference":
        reference.parent.mkdir(parents=True)
        reference.write_bytes(base64.b64decode(PNG_B64))

    def generate():
        finished.clear()
        response = client.post("/api/generate", json={
            "character": CHAR, "variations": [row], "settings": settings,
        })
        assert response.status_code == 200
        assert finished.wait(timeout=3)
        info = client.get(f"/api/generate/{response.json['job_id']}").json
        assert info["status"] == "completed"
        return info["completed"]

    assert generate() == 1
    assert generate() == 0
    if change == "reference":
        reference.write_bytes(base64.b64decode(PNG_B64) + b"new synthetic reference")
    else:
        settings[change] = {"model": "gpt-image-1.5", "format": "webp"}[change]

    assert generate() == 1
    assert generate() == 0
    assert len(calls) == 2
    entries = list(big.Manifest(out).data.values())
    assert len({entry["request_key"] for entry in entries}) == 2
    if change == "reference":
        assert calls[0]["image"][0][1] != calls[1]["image"][0][1]


def test_web_reuses_a_compatible_legacy_result_but_respects_a_changed_model(out, monkeypatch):
    row = _row("sorting small bolts")
    path = big.save_image(PNG_B64, out, CHAR["name"], "morning", 1, "png")
    big.Manifest(out).add(big.manifest_key(out, path), {
        "filename": str(path.relative_to(out)),
        "prompt_hash": big.prompt_hash(big.build_prompt(CHAR, row)),
        "model": "gpt-image-1", "quality": "medium", "size": "1024x1536",
    })
    calls = _fake_openai(monkeypatch)
    settings = {"model": "gpt-image-1", "format": "png"}
    _new_job("abcd0001")
    webapp._generation_worker("abcd0001", dict(CHAR), [row], settings, [])
    assert not calls
    assert webapp._jobs["abcd0001"]["status"] == "completed"

    _new_job("abcd0002")
    webapp._generation_worker("abcd0002", dict(CHAR), [row], {**settings, "model": "gpt-image-1.5"}, [])
    assert len(calls) == 1 and calls[0]["model"] == "gpt-image-1.5"
    assert path.read_bytes() == base64.b64decode(PNG_B64)


def test_web_reuses_a_legacy_result_with_unrecorded_reference_options(out, monkeypatch):
    row = _row("sorting small bolts")
    reference = out / "refs" / "audit" / "fixture.png"
    reference.parent.mkdir(parents=True)
    reference.write_bytes(base64.b64decode(PNG_B64))
    path = big.save_image(PNG_B64, out, CHAR["name"], "morning", 1, "webp")
    big.Manifest(out).add(big.manifest_key(out, path), {
        "filename": str(path.relative_to(out)),
        "prompt_hash": big.prompt_hash(big.build_prompt(CHAR, row)),
        "model": "gpt-image-1", "quality": "medium", "size": "1024x1536",
    })
    calls = _fake_openai(monkeypatch)
    options = {"model": "gpt-image-1", "format": "webp", "compression": 70, "moderation": "auto"}
    _new_job("abcd0004")
    webapp._generation_worker("abcd0004", dict(CHAR), [row], options, [str(reference)])
    assert not calls
    job = webapp._jobs["abcd0004"]
    assert job["status"] == "completed" and job["total"] == 0
    assert any("Some options were not recorded" in line for line in job["log"])


def test_legacy_flux_webp_request_reuses_the_jpeg_it_previously_saved(out, monkeypatch):
    row = _row("sorting small bolts")
    path = big.save_image(base64.b64encode(bytes.fromhex("ffd8ff") + b"old result").decode(),
                          out, CHAR["name"], "morning", 1, "jpeg")
    big.Manifest(out).add(big.manifest_key(out, path), {
        "filename": str(path.relative_to(out)),
        "prompt_hash": big.prompt_hash(big.build_prompt(CHAR, row)),
        "model": "flux-dev", "quality": "medium", "size": "1024x1536",
    })
    attempts = []

    def generate(**params):
        attempts.append(params)
        return [], "jpeg"

    monkeypatch.setenv("FAL_KEY", "fixture-only")
    monkeypatch.setattr(webapp, "generate_fal", generate)
    _new_job("abcd0003")
    webapp._generation_worker("abcd0003", dict(CHAR), [row], {"model": "flux-dev", "format": "webp"}, [])
    assert not attempts
    assert webapp._jobs["abcd0003"]["status"] == "completed"


def test_web_flux_key_matches_the_effective_format_and_size(out, monkeypatch):
    requests = []

    def generate(**params):
        requests.append(params)
        return ["synthetic result"], big.fal_output_format(params["model"], params["fmt"])

    monkeypatch.setenv("FAL_KEY", "fixture-only")
    monkeypatch.setattr(webapp, "generate_fal", generate)
    monkeypatch.setattr(webapp, "save_image_from_url", lambda _url, *args: big.save_image(PNG_B64, *args))
    rows = [_row("sorting blocks")]
    settings = {"model": "flux-dev", "format": "webp", "size": "auto", "quality": "high"}
    _new_job("bbbb0010")
    webapp._generation_worker("bbbb0010", dict(CHAR), rows, settings, [])
    assert len(requests) == 1

    equivalent = {**settings, "format": "jpeg", "size": "1024x1024", "quality": "low",
                  "moderation": "auto", "compression": 70}
    _new_job("bbbb0011")
    webapp._generation_worker("bbbb0011", dict(CHAR), rows, equivalent, [])
    assert len(requests) == 1

    _new_job("bbbb0012")
    webapp._generation_worker("bbbb0012", dict(CHAR), rows, {**settings, "size": "1536x1024"}, [])
    assert len(requests) == 2


@pytest.mark.parametrize("fallback", [False, True])
def test_reference_request_uses_moderation_and_compression_only_on_fallback(out, tmp_path, monkeypatch, fallback):
    attempts = []
    mock_returns = types.SimpleNamespace(data=[types.SimpleNamespace(b64_json=PNG_B64)])

    def edit(**_params):
        attempts.append("edit")
        if fallback:
            raise ValueError("synthetic moderation refusal")
        return mock_returns

    def generate(**params):
        attempts.append(("fallback", params["output_compression"], params["moderation"]))
        return mock_returns

    sdk = types.SimpleNamespace(images=types.SimpleNamespace(edit=edit, generate=generate))
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=lambda api_key: sdk))
    ref = tmp_path / "synthetic-ref.png"
    ref.write_bytes(base64.b64decode(PNG_B64))
    settings = {"model": "gpt-image-1", "format": "webp", "compression": 80, "moderation": "low"}
    rows = [_row("sorting blocks")]
    _new_job("bbbb0013")
    webapp._generation_worker("bbbb0013", dict(CHAR), rows, settings, [str(ref)])

    new_settings = {**settings, "compression": 50, "moderation": "auto"}
    _new_job("bbbb0014")
    webapp._generation_worker("bbbb0014", dict(CHAR), rows, new_settings, [str(ref)])
    _new_job("bbbb0015")
    webapp._generation_worker("bbbb0015", dict(CHAR), rows, new_settings, [str(ref)])

    if fallback:
        assert attempts == ["edit", ("fallback", 80, "low"), "edit", ("fallback", 50, "auto")]
    else:
        assert attempts == ["edit"]


# ── OPEN_SOURCE-04: cancel does not deadlock ─────────────────────

def test_cancel_lets_the_worker_exit_and_frees_the_lock(out, monkeypatch):
    _fake_openai(monkeypatch)
    _new_job("bbbb0001")
    webapp._jobs["bbbb0001"]["cancelled"] = True
    t = threading.Thread(target=webapp._generation_worker,
                         args=("bbbb0001", dict(CHAR), [_row("a"), _row("b")],
                               {"model": "gpt-image-1"}, []), daemon=True)
    t.start()
    t.join(timeout=3)
    assert not t.is_alive()
    assert webapp._jobs_lock.acquire(timeout=1)
    webapp._jobs_lock.release()
    assert webapp._jobs["bbbb0001"]["status"] == "cancelled"


def test_cancelling_a_queued_web_job_never_reads_provider_configuration(out, monkeypatch):
    queued = threading.Event()
    finished = threading.Event()
    keys_read = []
    monkeypatch.setattr(webapp, "get_api_key", lambda *_args: keys_read.append("asked"))

    def notify_queued(folder, on_wait):
        def on_contention():
            on_wait()
            queued.set()
        return big.output_folder_lock(folder, on_wait=on_contention)

    worker = webapp._generation_worker

    def notify_finished(*args):
        try:
            worker(*args)
        finally:
            finished.set()

    monkeypatch.setattr(webapp, "output_folder_lock", notify_queued)
    monkeypatch.setattr(webapp, "_generation_worker", notify_finished)
    client = webapp.app.test_client()
    with big.output_folder_lock(out):
        response = client.post("/api/generate", json={
            "character": CHAR, "variations": [_row("sorting blocks")],
        })
        assert response.status_code == 200
        job_id = response.json["job_id"]
        assert queued.wait(timeout=3)
        assert client.get(f"/api/generate/{job_id}").json["status"] == "queued"
        assert client.post(f"/api/generate/{job_id}/cancel").status_code == 200

    assert finished.wait(timeout=3)
    assert client.get(f"/api/generate/{job_id}").json["status"] == "cancelled"
    assert not keys_read


# ── OPEN_SOURCE-10: output boundary ──────────────────────────────

def test_safe_resolve_uses_real_ancestry(tmp_path):
    base = tmp_path / "output"
    (base / "audit" / "morning").mkdir(parents=True)
    (tmp_path / "output-private").mkdir()
    assert webapp._safe_resolve(base, "../output-private/synthetic.txt") is None
    assert webapp._safe_resolve(base, str(tmp_path / "output-private" / "x")) is None
    assert webapp._safe_resolve(base, "audit/morning/audit_0001.png") is not None


def test_gallery_cannot_read_or_delete_a_sibling_folder(out):
    private = out.parent / "output-private"
    private.mkdir()
    secret = private / "synthetic.txt"
    secret.write_text("synthetic")
    (out / "audit").mkdir()
    (out / "audit" / "audit_0001.png").write_bytes(b"img")

    client = webapp.app.test_client()
    assert client.get("/api/gallery/image/../output-private/synthetic.txt").status_code == 404
    ok = client.get("/api/gallery/image/audit/audit_0001.png")
    assert ok.status_code == 200 and ok.data == b"img"
    ok.close()
    resp = client.post("/api/gallery/audit/delete", json={"paths": ["../output-private/synthetic.txt"]})
    assert resp.get_json()["deleted"] == 0
    assert secret.exists()


@pytest.mark.parametrize("category", ["../../escaped", "..", "a/b", "C:\\temp", "/abs"])
def test_traversal_categories_are_refused(tmp_path, category):
    with pytest.raises(ValueError):
        big.save_image(PNG_B64, tmp_path / "output", "audit", category, 1, "png")


def test_ordinary_categories_still_save(tmp_path):
    p = big.save_image(PNG_B64, tmp_path, "audit", "night market", 1, "png")
    assert p.parent.name == "night market"


@pytest.mark.parametrize("name", ["_draft", "-draft", "___"])
def test_names_the_web_ui_accepts_save_with_one_paid_call(out, monkeypatch, name):
    calls = _fake_openai(monkeypatch)
    _new_job("dddd0001")
    webapp._generation_worker("dddd0001", dict(CHAR, name=name), [_row("a")],
                              {"model": "gpt-image-1", "format": "png"}, [])
    job = webapp._jobs["dddd0001"]
    assert len(calls) == 1
    assert (job["completed"], job["failed"]) == (1, 0)
    assert len(list((out / name / "morning").iterdir())) == 1


@pytest.mark.parametrize("name", ["CON", "nul"])
def test_an_unusable_folder_name_fails_before_any_paid_call(out, monkeypatch, name):
    calls = _fake_openai(monkeypatch)
    _new_job("dddd0002")
    webapp._generation_worker("dddd0002", dict(CHAR, name=name), [_row("a")],
                              {"model": "gpt-image-1", "format": "png"}, [])
    assert calls == []
    assert webapp._jobs["dddd0002"]["status"] == "error"


# ── Review R1-03: separate writers keep each other's manifest entries ──

def test_two_manifest_writers_merge_instead_of_overwriting(tmp_path):
    first, second = big.Manifest(tmp_path), big.Manifest(tmp_path)   # both loaded before either saves
    (tmp_path / "a" / "x").mkdir(parents=True)
    (tmp_path / "a" / "x" / "a_0001.png").write_bytes(b"first image")
    (tmp_path / "a" / "x" / "a_0002.png").write_bytes(b"second image")
    first.add("a_0001", {"filename": "a\\x\\a_0001.png", "prompt_hash": "h1"})
    second.add("a_0002", {"filename": "a/x/a_0002.png", "prompt_hash": "h2"})
    second.add_batch_ids(["b2"])
    first.add_batch_ids(["b1"])
    fresh = big.Manifest(tmp_path)
    assert fresh.has_hash("h1") and fresh.has_hash("h2")
    assert sorted(fresh.get_pending_batches()) == ["b1", "b2"]
    first.remove_batch_id("b1")
    assert big.Manifest(tmp_path).get_pending_batches() == ["b2"]
    assert not list(tmp_path.glob("manifest.json.*"))   # no lock or temp file left behind


def test_two_writers_in_different_categories_keep_both_records(tmp_path):
    # Both writers start from the same snapshot, so both allocate index 1;
    # the images land in different category folders as audit_0001 each.
    first, second = big.Manifest(tmp_path), big.Manifest(tmp_path)
    assert first.next_index() == second.next_index() == 1
    for m, category, ph in ((first, "morning", "h-morning"), (second, "night", "h-night")):
        path = big.save_image(PNG_B64, tmp_path, "audit", category, m.next_index(), "png")
        m.add(big.manifest_key(tmp_path, path), {"filename": path.relative_to(tmp_path).as_posix(),
                                                 "prompt_hash": ph})
    fresh = big.Manifest(tmp_path)
    assert fresh.has_hash("h-morning") and fresh.has_hash("h-night")
    assert sorted(k for k in fresh.data if k != "_meta") == ["audit/morning/audit_0001.png",
                                                             "audit/night/audit_0001.png"]


def test_two_writers_in_one_category_with_different_formats_keep_both_records(tmp_path):
    first, second = big.Manifest(tmp_path), big.Manifest(tmp_path)
    for m, fmt, ph in ((first, "png", "h-png"), (second, "webp", "h-webp")):
        path = big.save_image(PNG_B64, tmp_path, "audit", "morning", m.next_index(), fmt)
        m.add(big.manifest_key(tmp_path, path), {"filename": path.relative_to(tmp_path).as_posix(),
                                                 "prompt_hash": ph})
    fresh = big.Manifest(tmp_path)
    assert fresh.has_hash("h-png") and fresh.has_hash("h-webp")
    assert len([k for k in fresh.data if k != "_meta"]) == 2


def test_next_index_ignores_keys_that_are_not_saved_images(tmp_path):
    m = big.Manifest(tmp_path)
    m.add("audit/morning/audit_0007", {"filename": "audit/morning/audit_0007.png", "prompt_hash": "h"})
    m.add("unsaved_audit_0003_1794687003", {"status": "unsaved", "prompt_hash": "h2", "urls": ["x"]})
    m.add("pending_audit_morning_0099", {"status": "pending", "prompt_hash": "h3", "batch_id": "b"})
    assert big.Manifest(tmp_path).next_index() == 8


def test_an_openai_item_without_bytes_makes_the_row_partial(out, monkeypatch):
    class Images:
        def generate(self, **params):
            return types.SimpleNamespace(data=[types.SimpleNamespace(b64_json=PNG_B64),
                                               types.SimpleNamespace(b64_json=None)])

    class OpenAI:
        def __init__(self, api_key=None):
            self.images = Images()

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=OpenAI))
    _new_job("ffff0001")
    row = _row("a")
    webapp._generation_worker("ffff0001", dict(CHAR), [row], {"model": "gpt-image-1", "format": "png", "n": 2}, [])
    job = webapp._jobs["ffff0001"]
    assert (job["completed"], job["failed"]) == (0, 1)
    assert not big.Manifest(out).has_hash(big.prompt_hash(big.build_prompt(dict(CHAR), row)))


# ── Review R1-05: every image of one paid call is saved, or the row says so ──

def test_second_image_download_is_retried_without_paying_again(out, monkeypatch):
    calls, fails = [], {"left": 1}
    monkeypatch.setattr(webapp, "generate_fal",
                        lambda **kw: calls.append(kw) or (["https://x.invalid/1.png", "https://x.invalid/2.png"], "png"))

    def flaky_save(url, *args):
        if url.endswith("2.png") and fails["left"]:
            fails["left"] -= 1
            raise TimeoutError("synthetic transient download failure")
        return _fake_fal_save(url, *args)

    monkeypatch.setattr(webapp, "save_image_from_url", flaky_save)
    _new_job("eeee0001")
    webapp._generation_worker("eeee0001", dict(CHAR), [_row("a")], {"model": "flux-dev", "n": 2}, [])
    job = webapp._jobs["eeee0001"]
    assert len(calls) == 1
    assert (job["completed"], job["failed"]) == (1, 0)
    assert len(list((out / "audit" / "morning").iterdir())) == 2


def test_an_unsaved_image_reports_the_row_partial_and_retryable(out, monkeypatch):
    calls = []
    monkeypatch.setattr(webapp, "generate_fal",
                        lambda **kw: calls.append(kw) or (["https://x.invalid/1.png", "https://x.invalid/2.png"], "png"))

    def broken_second(url, *args):
        if url.endswith("2.png"):
            raise TimeoutError("synthetic permanent download failure")
        return _fake_fal_save(url, *args)

    monkeypatch.setattr(webapp, "save_image_from_url", broken_second)
    _new_job("eeee0002")
    row = _row("a")
    webapp._generation_worker("eeee0002", dict(CHAR), [row], {"model": "flux-dev", "n": 2}, [])
    job = webapp._jobs["eeee0002"]
    assert len(calls) == 1
    assert (job["completed"], job["failed"]) == (0, 1)
    assert any("1 of 2 image(s) saved" in line for line in job["log"])
    manifest = big.Manifest(out)
    ph = big.prompt_hash(big.build_prompt(dict(CHAR), row))
    assert not manifest.has_hash(ph)                       # the row can be generated again
    unsaved = [e for k, e in manifest.data.items() if k.startswith("unsaved_")]
    assert unsaved and unsaved[0]["urls"] == ["https://x.invalid/2.png"]


# ── OPEN_SOURCE-15: a fal.ai success is one success ──────────────

def _fake_fal_save(url, output_dir, char_name, category, file_idx, fmt):
    folder = big.image_folder(output_dir, char_name, category)
    return big._write_new(folder, char_name, file_idx, fmt, b"fal image")


def test_fal_success_counts_once_and_no_refusal(out, monkeypatch):
    calls = []
    monkeypatch.setattr(webapp, "generate_fal", lambda **kw: calls.append(kw) or (["https://x.invalid/i.png"], "png"))
    monkeypatch.setattr(webapp, "save_image_from_url", _fake_fal_save)
    _new_job("cccc0001")
    webapp._generation_worker("cccc0001", dict(CHAR), [_row("a")], {"model": "flux-dev"}, [])
    job = webapp._jobs["cccc0001"]
    assert len(calls) == 1
    assert (job["completed"], job["failed"], job["status"]) == (1, 0, "completed")
    assert not any("moderation" in line.lower() for line in job["log"])


def test_fal_refusal_counts_one_failure(out, monkeypatch):
    def refuse(**kw):
        raise RuntimeError("content_policy_violation: synthetic refusal")

    monkeypatch.setattr(webapp, "generate_fal", refuse)
    _new_job("cccc0002")
    webapp._generation_worker("cccc0002", dict(CHAR), [_row("a")], {"model": "flux-dev"}, [])
    job = webapp._jobs["cccc0002"]
    assert (job["completed"], job["failed"]) == (0, 1)
    assert not (out / "audit").exists()


def test_local_error_is_not_a_provider_refusal():
    try:
        edit_moderation_fail  # noqa: F821 - the exact shape of the original bug
    except NameError as e:
        assert not webapp._is_provider_refusal(e)
    assert webapp._is_provider_refusal(RuntimeError("Your request was rejected by the safety system"))


# ── OPEN_SOURCE-22: finished batches free their unresolved rows ──

class _Batch(types.SimpleNamespace):
    pass


def test_expired_batch_keeps_completed_images_and_frees_the_rest(tmp_path, monkeypatch):
    out_dir = tmp_path / "output"
    m = big.Manifest(out_dir)
    m.add("pending_audit_morning_0000", {"custom_id": "audit_morning_0000", "prompt_hash": "h-done",
                                         "batch_id": "b1", "category": "morning", "status": "pending"})
    m.add("pending_audit_morning_0001", {"custom_id": "audit_morning_0001", "prompt_hash": "h-lost",
                                         "batch_id": "b1", "category": "morning", "status": "pending"})
    m.add_batch_ids(["b1"])
    assert m.has_hash("h-done") and m.has_hash("h-lost")   # tracked: not regenerated

    output = json.dumps({"custom_id": "audit_morning_0000",
                         "response": {"body": {"data": [{"b64_json": PNG_B64}]}}})

    class Client:
        class batches:
            @staticmethod
            def retrieve(bid):
                return _Batch(status="expired", output_file_id="file-out", error_file_id=None,
                              request_counts=_Batch(total=2, completed=1, failed=0))

        class files:
            @staticmethod
            def content(file_id):
                return _Batch(text=output)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=lambda api_key=None: Client()))
    monkeypatch.setattr(big, "load_api_key", lambda provider="openai": "test-key")
    args = types.SimpleNamespace(output=str(out_dir), batch_id=None, format="png",
                                 model="gpt-image-1", quality="medium", size="1024x1024")
    big.run_batch_status(args, {"name": "audit"}, [])

    after = big.Manifest(out_dir)
    assert after.get_pending_batches() == []
    assert after.has_hash("h-done")          # the paid image was saved and still dedupes
    assert not after.has_hash("h-lost")      # the unresolved row can be generated again
    assert len(list((out_dir / "audit" / "morning").iterdir())) == 1


def test_untracked_pending_rows_do_not_block_a_rerun(tmp_path):
    m = big.Manifest(tmp_path)
    m.add("pending_x", {"prompt_hash": "h", "batch_id": "gone", "status": "pending"})
    assert not m.has_hash("h")


# ── AIG-03: every accepted chunk remains recoverable ────────────

@pytest.mark.parametrize("failure_stage", ["upload", "create"])
def test_interrupted_submission_keeps_accepted_chunks(tmp_path, monkeypatch, failure_stage):
    out_dir = tmp_path / "output"
    character = tmp_path / "audit.json"
    character.write_text(json.dumps(CHAR), encoding="utf-8")
    variations = tmp_path / "variations.csv"
    scenes = ["sorting bolts", "tying scarves", "folding maps"]
    variations.write_text(
        "scene,outfit,category\n" + "".join(f"{scene},a red scarf,morning\n" for scene in scenes),
        encoding="utf-8",
    )
    earlier = big.Manifest(out_dir)
    prior_row = {
        "custom_id": "audit_morning_0099", "prompt_hash": "earlier_hash",
        "batch_id": "batch_prior", "category": "morning", "status": "pending",
    }
    earlier.add("pending_audit_morning_0099", prior_row)
    earlier.add_batch_ids(["batch_prior"])

    uploads = {}
    submissions = {}
    status_lookups = []
    upload_attempts = 0
    finish = False

    def upload(file, purpose):
        nonlocal upload_attempts
        upload_attempts += 1
        if upload_attempts == 3 and failure_stage == "upload":
            raise TimeoutError("synthetic upload failure")
        assert purpose == "batch"
        file_id = f"file_{upload_attempts}"
        uploads[file_id] = [json.loads(line) for line in file[1].read().splitlines()]
        return _Batch(id=file_id)

    def create(input_file_id, endpoint, completion_window, metadata):
        if input_file_id == "file_3" and failure_stage == "create":
            request = httpx.Request("POST", "https://fixture.invalid/v1/batches")
            response = httpx.Response(400, request=request)
            raise openai.BadRequestError("synthetic create failure", response=response, body=None)
        assert endpoint == "/v1/images/generations"
        assert completion_window == "24h"
        batch_id = f"batch_{len(submissions) + 1}"
        submissions[batch_id] = uploads[input_file_id]
        return _Batch(id=batch_id)

    def retrieve(batch_id):
        status_lookups.append(batch_id)
        completed = finish and batch_id in submissions
        return _Batch(
            status="completed" if completed else "in_progress",
            in_progress_at=None,
            output_file_id=batch_id if completed else None,
            request_counts=_Batch(total=1, completed=int(completed), failed=0),
        )

    def content(batch_id):
        return _Batch(text="\n".join(
            json.dumps({
                "custom_id": row["custom_id"],
                "response": {"body": {"data": [{"b64_json": PNG_B64}]}},
            })
            for row in submissions[batch_id]
        ))

    client = types.SimpleNamespace(
        files=types.SimpleNamespace(create=upload, content=content),
        batches=types.SimpleNamespace(create=create, retrieve=retrieve),
    )
    def paid_client(*, max_retries):
        assert max_retries == 0
        return client

    client.with_options = paid_client
    monkeypatch.setattr(openai, "OpenAI", lambda api_key: client)
    monkeypatch.setattr(big, "load_api_key", lambda: "test-key")

    def cli(command, *flags):
        monkeypatch.setattr(sys, "argv", [
            "batch_image_generator.py", command, "-c", str(character), "-v", str(variations),
            "--output", str(out_dir), "--format", "png", *flags,
        ])
        big.main()

    failure = TimeoutError if failure_stage == "upload" else openai.BadRequestError
    with pytest.raises(failure, match=f"synthetic {failure_stage} failure"):
        cli("batch", "--chunk-size", "1", "--yes")

    known = ["batch_prior", "batch_1", "batch_2"]
    assert list(submissions) == ["batch_1", "batch_2"]
    after_failure = big.Manifest(out_dir)

    cli("batch-status")
    cli("batch", "--chunk-size", "1", "--yes")
    new_custom_ids = [
        row["custom_id"]
        for rows in list(submissions.values())[2:]
        for row in rows
    ]
    assert (after_failure.get_pending_batches(), status_lookups, new_custom_ids) == (
        known, known, ["audit_morning_0002"],
    )

    finish = True
    status_lookups.clear()
    cli("batch-status")
    assert status_lookups == [*known, "batch_3"]
    final = big.Manifest(out_dir)
    assert final.get_pending_batches() == ["batch_prior"]
    assert final.data["pending_audit_morning_0099"] == prior_row
    saved = [entry for entry in final.data.values() if entry.get("filename")]
    assert len(saved) == 3
    assert {entry["prompt_hash"] for entry in saved} == {
        big.prompt_hash(big.build_prompt(CHAR, _row(scene))) for scene in scenes
    }
    assert all((out_dir / entry["filename"]).read_bytes() == base64.b64decode(PNG_B64)
               for entry in saved)


# ── OPEN_SOURCE-25: the character's style reaches the prompt ─────

def test_character_style_is_used_and_replaces_the_photo_tier():
    char = dict(CHAR, style="Watercolor storybook illustration, soft paper texture")
    prompt = big.build_prompt(char, _row("flying a kite", "selfies"))
    assert "Watercolor storybook illustration" in prompt
    assert "smartphone" not in prompt.lower()
    assert "Realism:" not in prompt


def test_no_style_falls_back_to_the_category_tier():
    prompt = big.build_prompt(dict(CHAR), _row("flying a kite", "professional"))
    assert big.STYLE_TIERS["professional"]["style"] in prompt


@pytest.mark.parametrize("failure", ["write", "short", "close"])
def test_gallery_only_sees_completed_files(out, monkeypatch, failure):
    client = webapp.app.test_client()
    opened = []
    during_write = []
    actual_open = open

    class FailedWrite:
        def __init__(self, raw):
            self.raw = raw

        def __enter__(self):
            self.raw.__enter__()
            return self

        def __exit__(self, kind, exc, tb):
            self.raw.__exit__(kind, exc, tb)
            if failure == "close":
                raise OSError("synthetic close failure")

        def write(self, data):
            count = self.raw.write(data if failure == "close" else data[:3])
            self.raw.flush()
            during_write.append(client.get("/api/gallery/audit").get_json())
            if failure == "write":
                raise OSError("synthetic write failure")
            return count

    def fail_once(path, mode="r", *args, **kwargs):
        raw = actual_open(path, mode, *args, **kwargs)
        if mode == "xb" and not opened:
            opened.append(path)
            return FailedWrite(raw)
        return raw

    monkeypatch.setattr(big, "open", fail_once, raising=False)
    with pytest.raises(OSError):
        big.save_image(PNG_B64, out, "audit", "morning", 1, "png")

    assert during_write == [[]]
    assert client.get("/api/gallery/audit").get_json() == []
    assert not any(p.is_file() for p in out.rglob("*"))

    saved = big.save_image(PNG_B64, out, "audit", "morning", 1, "png")
    assert saved.name == "audit_0001.png"
    assert client.get("/api/gallery/image/audit/morning/audit_0001.png").data == base64.b64decode(PNG_B64)


def test_two_writers_publish_without_replacing_the_same_final_name(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    gate = threading.Barrier(2, timeout=3)
    payloads = [PNG_B64, base64.b64encode(b"second PNG fixture").decode()]

    def write(payload):
        gate.wait()
        return big.save_image(payload, tmp_path, "audit", "morning", 1, "png")

    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(write, payloads))

    assert {p.name for p in paths} == {"audit_0001.png", "audit_0002.png"}
    assert [p.read_bytes() for p in paths] == [base64.b64decode(payload) for payload in payloads]
    assert not list(tmp_path.rglob("*.tmp"))
