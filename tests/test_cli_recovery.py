"""Offline CLI recovery fixtures using the real argument and command paths."""

import asyncio
import base64
import json
import sys
import types
from pathlib import Path

import openai
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import batch_image_generator as big  # noqa: E402


CHAR = {"name": "fixture", "core": "A remote-controlled toy.", "style": "", "negative": ""}


def png(label):
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + label.encode()).decode()


def row(scene):
    return {"scene": scene, "outfit": "a red scarf", "category": "morning"}


@pytest.fixture
def cli_fixture(tmp_path, monkeypatch):
    character = tmp_path / "character.json"
    sheet = tmp_path / "variations.csv"
    output = tmp_path / "out"
    character.write_text(json.dumps(CHAR), encoding="utf-8")

    def write_rows(*scenes):
        sheet.write_text(
            "scene,outfit,category\n" + "".join(f"{scene},a red scarf,morning\n" for scene in scenes),
            encoding="utf-8",
        )

    def run(command, *options):
        monkeypatch.setattr(sys, "argv", [
            "batch_image_generator.py", command, "-c", str(character), "-v", str(sheet),
            "--output", str(output), *options,
        ])
        big.main()

    write_rows("sorting blocks")
    monkeypatch.setattr(big, "load_api_key", lambda: "fixture-key")
    return types.SimpleNamespace(output=output, run=run, write_rows=write_rows)


@pytest.mark.parametrize("persistent", [False, True])
def test_parallel_settles_the_whole_paid_response(cli_fixture, monkeypatch, capsys, persistent):
    fixture = cli_fixture
    payloads = [png(label) for label in ("first", "second", "third")]
    calls = []
    attempts = []

    async def generate(**params):
        calls.append(params)
        return types.SimpleNamespace(data=[types.SimpleNamespace(b64_json=p) for p in payloads])

    sdk = types.SimpleNamespace(images=types.SimpleNamespace(generate=generate))
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(AsyncOpenAI=lambda api_key: sdk))
    monkeypatch.setattr(big, "MAX_RETRIES", 2)
    monkeypatch.setattr(big, "BACKOFF_BASE", 0)
    original = big.save_image

    def save(b64, *args):
        attempts.append(b64)
        if b64 == payloads[1] and (persistent or attempts.count(b64) == 1):
            raise OSError("synthetic write error")
        return original(b64, *args)

    monkeypatch.setattr(big, "save_image", save)
    arguments = ("--format", "png", "--min-interval", "0", "--n", "3", "--yes")
    fixture.run("parallel", *arguments)

    assert len(calls) == 1 and calls[0]["n"] == 3
    assert attempts.count(payloads[1]) == 2
    expected = payloads[::2] if persistent else payloads
    assert {p.read_bytes() for p in fixture.output.rglob("*.png")} == {
        base64.b64decode(data) for data in expected
    }
    manifest = big.Manifest(fixture.output)
    entries = list(manifest.data.values())
    assert len(entries) == len(expected)
    assert [bool(entry.get("partial")) for entry in entries] == [persistent] * len(entries)
    assert manifest.has_hash(big.prompt_hash(big.build_prompt(CHAR, row("sorting blocks"))), 3) is not persistent
    assert f"Generated: {len(expected)} | Failed: {int(persistent)}" in capsys.readouterr().out
    if not persistent:
        fixture.run("parallel", *arguments)
        assert len(calls) == 1


@pytest.fixture
def batch_sdk(monkeypatch):
    uploads = {}
    jobs = {}
    file_reads = []

    def upload(file, purpose):
        assert purpose == "batch"
        file_id = f"upload_{len(uploads) + 1}"
        uploads[file_id] = [json.loads(line) for line in file[1].read().splitlines()]
        return types.SimpleNamespace(id=file_id)

    def create(input_file_id, endpoint, completion_window, metadata):
        assert endpoint == "/v1/images/generations"
        batch_id = f"batch_{len(jobs) + 1}"
        jobs[batch_id] = uploads[input_file_id]
        return types.SimpleNamespace(id=batch_id)

    def retrieve(batch_id):
        return types.SimpleNamespace(
            status="completed", output_file_id=batch_id, error_file_id=None,
            request_counts=types.SimpleNamespace(total=len(jobs[batch_id]), completed=len(jobs[batch_id]), failed=0),
        )

    def content(batch_id):
        file_reads.append(batch_id)
        return types.SimpleNamespace(text="\n".join(
            json.dumps({
                "custom_id": request["custom_id"],
                "response": {"body": {"data": [
                    {"b64_json": png(f"{batch_id}/{request['custom_id']}/{i}")}
                    for i in range(request["body"]["n"])
                ]}},
            })
            for request in jobs[batch_id]
        ))

    def with_options(*, max_retries):
        assert max_retries == 0
        return sdk

    sdk = types.SimpleNamespace(
        with_options=with_options,
        files=types.SimpleNamespace(create=upload, content=content),
        batches=types.SimpleNamespace(create=create, retrieve=retrieve),
        jobs=jobs,
        file_reads=file_reads,
    )
    monkeypatch.setattr(openai, "OpenAI", lambda api_key: sdk)
    return sdk


def test_batch_status_does_not_duplicate_results_after_a_local_failure(cli_fixture, batch_sdk, monkeypatch):
    fixture = cli_fixture
    fixture.run("batch", "--format", "png", "--n", "2", "--yes")
    original_save = big.save_image
    failed_once = False

    def fail_second(b64, *args):
        nonlocal failed_once
        if not failed_once and base64.b64decode(b64).endswith(b"/1"):
            failed_once = True
            raise OSError("synthetic write failure")
        return original_save(b64, *args)

    monkeypatch.setattr(big, "save_image", fail_second)
    with pytest.raises(OSError, match="synthetic write failure"):
        fixture.run("batch-status", "--format", "png")
    before = set(fixture.output.rglob("*.png"))
    assert len(before) == 1

    fixture.run("batch-status", "--format", "png")
    fixture.run("batch-status", "--batch-id", "batch_1", "--format", "png")
    recovered = set(fixture.output.rglob("*.png"))
    assert len(recovered) == 2
    assert before <= recovered

    next(iter(recovered - before)).unlink()
    fixture.run("batch-status", "--batch-id", "batch_1", "--format", "png")
    assert len(list(fixture.output.rglob("*.png"))) == 2
    assert next(iter(before)).is_file()


def test_batch_settings_identity_survives_import_and_is_reused_by_parallel(cli_fixture, batch_sdk, monkeypatch):
    fixture = cli_fixture
    fixture.run("batch", "--format", "png", "--yes")
    tracked = big.Manifest(fixture.output)
    pending = next(entry for entry in tracked.data.values() if entry.get("status") == "pending")
    original_key = pending["request_key"]

    fixture.run("batch-status", "--format", "webp")
    saved = next(entry for entry in big.Manifest(fixture.output).data.values() if entry.get("filename"))
    assert saved["request_key"] == original_key

    calls = []

    async def generate(**params):
        calls.append(params)
        return types.SimpleNamespace(data=[types.SimpleNamespace(b64_json=png("new settings"))])

    sdk = types.SimpleNamespace(images=types.SimpleNamespace(generate=generate))
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(AsyncOpenAI=lambda api_key: sdk))
    fixture.run("parallel", "--format", "png", "--min-interval", "0", "--yes")
    assert not calls
    fixture.run("parallel", "--format", "png", "--model", "gpt-image-1.5", "--min-interval", "0", "--yes")
    fixture.run("parallel", "--format", "png", "--model", "gpt-image-1.5", "--min-interval", "0", "--yes")
    assert [call["model"] for call in calls] == ["gpt-image-1.5"]


def test_parallel_reuses_a_legacy_result_with_unrecorded_compression_and_moderation(cli_fixture, monkeypatch, capsys):
    fixture = cli_fixture
    path = big.save_image(png("legacy result"), fixture.output, CHAR["name"], "morning", 1, "webp")
    big.Manifest(fixture.output).add(big.manifest_key(fixture.output, path), {
        "filename": str(path.relative_to(fixture.output)),
        "prompt_hash": big.prompt_hash(big.build_prompt(CHAR, row("sorting blocks"))),
        "model": "gpt-image-1", "quality": "medium", "size": "1024x1536",
    })
    calls = []

    async def generate(**params):
        calls.append(params)
        return types.SimpleNamespace(data=[types.SimpleNamespace(b64_json=png("new result"))])

    sdk = types.SimpleNamespace(images=types.SimpleNamespace(generate=generate))
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(AsyncOpenAI=lambda api_key: sdk))
    fixture.run("parallel", "--format", "webp", "--compression", "70", "--moderation", "auto", "--yes")
    assert not calls
    assert "Some options were not recorded" in capsys.readouterr().out


@pytest.mark.parametrize("legacy", [False, True])
def test_unsettled_batch_rows_use_the_recorded_identity(tmp_path, legacy):
    manifest = big.Manifest(tmp_path)
    variation = row("sorting blocks")
    ph = big.prompt_hash(big.build_prompt(CHAR, variation))
    first = big.GenerationOptions("gpt-image-1", "medium", "1024x1536", "png", 90, "low")
    second = big.GenerationOptions("gpt-image-1.5", "medium", "1024x1536", "png", 90, "low")
    key = first.keys(ph, CHAR["name"], variation)
    other_key = second.keys(ph, CHAR["name"], variation)
    recorded = {"prompt_hash": ph}
    if not legacy:
        recorded["request_key"] = key[0]

    manifest.remember_batch_submission("file_id", {"row": recorded})
    assert manifest.row_status(ph, 1, request_keys=key, options=first) == "held"
    assert manifest.row_status(ph, 1, request_keys=other_key, options=second) == ("held" if legacy else None)

    manifest.record_batch("file_id", "batch_id")
    assert manifest.row_status(ph, 1, request_keys=key, options=first) == "pending"
    assert manifest.row_status(ph, 1, request_keys=other_key, options=second) == ("pending" if legacy else None)


def test_terminal_import_keeps_same_custom_id_in_another_batch_separate(cli_fixture, batch_sdk):
    fixture = cli_fixture
    fixture.write_rows("reading a map")
    fixture.run("batch", "--format", "png", "--yes")
    fixture.write_rows("drawing a map")
    fixture.run("batch", "--format", "png", "--yes")
    assert batch_sdk.jobs["batch_1"][0]["custom_id"] == batch_sdk.jobs["batch_2"][0]["custom_id"]

    hashes = [big.prompt_hash(big.build_prompt(CHAR, row(scene))) for scene in ("reading a map", "drawing a map")]
    fixture.run("batch-status", "--batch-id", "batch_1", "--format", "png")
    state = big.Manifest(fixture.output)
    saved = [entry for entry in state.data.values() if entry.get("filename")]
    pending = [entry for entry in state.data.values() if entry.get("status") == "pending"]
    assert [entry["prompt_hash"] for entry in saved] == hashes[:1]
    assert [(entry["batch_id"], entry["prompt_hash"]) for entry in pending] == [("batch_2", hashes[1])]
    assert state.get_pending_batches() == ["batch_2"]

    fixture.run("batch-status", "--format", "png")
    final = big.Manifest(fixture.output)
    assert {entry["prompt_hash"] for entry in final.data.values() if entry.get("filename")} == set(hashes)


def test_concurrent_status_checks_publish_a_result_once(cli_fixture, batch_sdk, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    fixture = cli_fixture
    fixture.run("batch", "--format", "png", "--yes")
    gate = Barrier(2, timeout=3)
    read = batch_sdk.files.content

    def overlapping_reads(batch_id):
        gate.wait()
        return read(batch_id)

    monkeypatch.setattr(batch_sdk.files, "content", overlapping_reads)
    args = types.SimpleNamespace(
        batch_id="batch_1", output=str(fixture.output), format="png",
        model="gpt-image-1", quality="medium", size="1024x1024",
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        checks = [pool.submit(big.run_batch_status, args, CHAR, []) for _ in range(2)]
        for check in checks:
            check.result(timeout=6)

    assert len(batch_sdk.file_reads) == 2
    assert len(list(fixture.output.rglob("*.png"))) == 1


def test_explicit_status_preserves_an_existing_legacy_import(cli_fixture, batch_sdk):
    fixture = cli_fixture
    fixture.run("batch", "--format", "png", "--yes")
    current = big.Manifest(fixture.output)
    custom_id = batch_sdk.jobs["batch_1"][0]["custom_id"]
    previous = big.save_image(png("legacy saved result"), fixture.output, CHAR["name"], "morning", 1, "png")
    current.add(big.manifest_key(fixture.output, previous), {
        "filename": previous.relative_to(fixture.output).as_posix(),
        "batch_id": "batch_1", "custom_id": custom_id, "prompt_hash": "known",
    })
    fixture.run("batch-status", "--batch-id", "batch_1", "--format", "png")
    assert list(fixture.output.rglob("*.png")) == [previous]
    assert previous.read_bytes() == base64.b64decode(png("legacy saved result"))


def test_batch_status_retries_after_a_manifest_write_failure(cli_fixture, batch_sdk, monkeypatch):
    fixture = cli_fixture
    fixture.run("batch", "--format", "png", "--yes")
    replace = big.os.replace
    fail = True

    def fail_manifest_once(source, destination):
        nonlocal fail
        if fail and Path(destination) == fixture.output / "manifest.json":
            fail = False
            raise OSError("synthetic manifest write failure")
        return replace(source, destination)

    monkeypatch.setattr(big.os, "replace", fail_manifest_once)
    with pytest.raises(OSError, match="synthetic manifest write failure"):
        fixture.run("batch-status", "--format", "png")
    assert big.Manifest(fixture.output).get_pending_batches() == ["batch_1"]
    assert not list(fixture.output.rglob("*.png"))

    fixture.run("batch-status", "--format", "png")
    assert len(list(fixture.output.rglob("*.png"))) == 1


def mock_batch_output(batch_sdk, monkeypatch, data):
    encoded = base64.b64encode(data).decode()

    def content(batch_id):
        return types.SimpleNamespace(text=json.dumps({
            "custom_id": batch_sdk.jobs[batch_id][0]["custom_id"],
            "response": {"body": {"data": [{"b64_json": encoded}]}},
        }))

    monkeypatch.setattr(batch_sdk.files, "content", content)


@pytest.mark.parametrize(("image_format", "header"), [
    ("png", b"\x89PNG\r\n\x1a\n"),
    ("jpeg", b"\xff\xd8\xff\xe0"),
    ("webp", b"RIFF\x18\x00\x00\x00WEBP"),
])
def test_batch_status_uses_the_encoding_of_the_returned_bytes(
    cli_fixture, batch_sdk, monkeypatch, image_format, header,
):
    fixture = cli_fixture
    fixture.run("batch", "--format", image_format, "--yes")
    assert batch_sdk.jobs["batch_1"][0]["body"].get("output_format", "png") == image_format
    image = header + b"synthetic pixels"
    mock_batch_output(batch_sdk, monkeypatch, image)

    # The documented status command repeats neither encoding nor compression.
    fixture.run("batch-status")
    saved = [p for p in fixture.output.rglob("*") if p.is_file() and p.suffix in (".png", ".jpeg", ".webp")]
    assert len(saved) == 1
    assert saved[0].suffix == f".{image_format}"
    assert saved[0].read_bytes() == image


def test_unrecognized_batch_encoding_keeps_the_accepted_receipt(cli_fixture, batch_sdk, monkeypatch):
    fixture = cli_fixture
    fixture.run("batch", "--format", "png", "--yes")
    mock_batch_output(batch_sdk, monkeypatch, b"fixture with no supported image signature")
    with pytest.raises(ValueError, match="Unrecognized batch image encoding"):
        fixture.run("batch-status")
    assert big.Manifest(fixture.output).get_pending_batches() == ["batch_1"]
    assert not list(fixture.output.rglob("*.webp"))


class _VirtualClock:
    def __init__(self):
        self.now = 0.0
        self.alarms = []

    def time(self):
        return self.now

    def call_later(self, delay, callback):
        self.alarms.append((self.now + delay, callback))

    async def sleep(self, delay):
        future = asyncio.get_running_loop().create_future()
        self.call_later(delay, lambda: future.set_result(None))
        await future

    def run(self, coro):
        async def advance():
            worker = asyncio.create_task(coro)
            for _ in range(60):
                # Let unlocked tasks run before advancing virtual time.
                for _ in range(8):
                    await asyncio.sleep(0)
                if worker.done():
                    return worker.result()
                if self.alarms:
                    self.now = min(when for when, _ in self.alarms)
                    due = [cb for when, cb in self.alarms if when == self.now]
                    self.alarms = [(when, cb) for when, cb in self.alarms if when > self.now]
                    for callback in due:
                        callback()
            worker.cancel()
            raise AssertionError("the CLI did not finish on the virtual clock")

        return asyncio.run(advance())


@pytest.mark.parametrize("retry", [False, True])
def test_parallel_minimum_interval_applies_to_waiting_rows_and_retries(cli_fixture, monkeypatch, retry):
    fixture = cli_fixture
    fixture.write_rows("reading a map", "folding a scarf", "sorting blocks", "drawing a robot")
    clock = _VirtualClock()
    starts = []
    active = peak = 0

    async def generate(**params):
        nonlocal active, peak
        starts.append(clock.time())
        if retry and len(starts) == 1:
            raise TimeoutError("synthetic provider timeout")
        active += 1
        peak = max(peak, active)
        await clock.sleep(1.5)
        active -= 1
        return types.SimpleNamespace(data=[types.SimpleNamespace(b64_json=png("complete"))])

    sdk = types.SimpleNamespace(images=types.SimpleNamespace(generate=generate))
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(AsyncOpenAI=lambda api_key: sdk))
    monkeypatch.setattr(big, "BACKOFF_BASE", .25)
    monkeypatch.setattr(big, "asyncio", types.SimpleNamespace(
        run=clock.run, sleep=clock.sleep, get_event_loop=lambda: clock, get_running_loop=lambda: clock,
        Semaphore=asyncio.Semaphore, Event=asyncio.Event, Lock=asyncio.Lock, gather=asyncio.gather,
    ))
    fixture.run("parallel", "--format", "png", "--concurrency", "4", "--min-interval", "1", "--yes")

    assert len(starts) == 4 + int(retry)
    assert all(after - before >= 1 for before, after in zip(starts, starts[1:])), starts
    assert peak >= 2  # The wait spaces starts, leaving requests in flight together.
    assert len(list(fixture.output.rglob("*.png"))) == 4
