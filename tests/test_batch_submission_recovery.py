"""Local CLI tests for the paid submission receipt boundary."""

import asyncio
import io
import json
import sys
from threading import Event
from types import SimpleNamespace

import httpx
import openai
import pytest

from test_generator import CHAR, PNG_B64, _row, big, webapp


@pytest.fixture
def cli_fixture(tmp_path, monkeypatch):
    """Drive the real CLI parser with synthetic SDK responses and a disposable output folder."""
    character = tmp_path / "character.json"
    character.write_text(json.dumps(CHAR), encoding="utf-8")
    variations = tmp_path / "variations.csv"
    scenes = ("sorting bolts", "folding maps")
    variations.write_text(
        "scene,outfit,category\n" + "".join(f"{scene},a red scarf,morning\n" for scene in scenes),
        encoding="utf-8",
    )
    out = tmp_path / "output"
    sdk = SimpleNamespace(files_uploaded={}, accepted={}, visible=True, lose_reply=False,
                          paid_retry_options=[], list_pages=[], parallel_prompts=[], list_disconnect=False,
                          reject_next=None, create_attempts=[], history_additions=[], web_prompts=[],
                          after_accept=None)

    def upload(file, purpose):
        assert purpose == "batch"
        file_id = f"file_{len(sdk.files_uploaded) + 1}"
        sdk.files_uploaded[file_id] = [json.loads(line) for line in file[1].read().splitlines()]
        return SimpleNamespace(id=file_id)

    def create(input_file_id, endpoint, completion_window, metadata):
        manifest = big.Manifest(out)
        # Snapshot the real disk at the provider boundary, without validating it here.
        sdk.intent_at_create = manifest.data.get("_meta", {}).get("batch_submissions", {}).get(input_file_id)
        sdk.create_attempts.append(input_file_id)
        if sdk.reject_next is not None:
            error = sdk.reject_next
            sdk.reject_next = None
            raise error
        batch_id = f"batch_{len(sdk.accepted) + 1}"
        item = SimpleNamespace(
            id=batch_id, endpoint=endpoint, input_file_id=input_file_id, status="completed",
            output_file_id=batch_id, error_file_id=None,
            request_counts=SimpleNamespace(
                total=len(sdk.files_uploaded[input_file_id]),
                completed=len(sdk.files_uploaded[input_file_id]), failed=0,
            ),
        )
        sdk.accepted[batch_id] = item
        if sdk.after_accept is not None:
            sdk.after_accept(input_file_id)
        if sdk.lose_reply:
            failure = sdk.lose_reply
            sdk.lose_reply = False
            request = httpx.Request("POST", "https://fixture.invalid/v1/batches")
            if failure == "server-5xx":
                response = httpx.Response(502, request=request)
                raise openai.InternalServerError("synthetic ambiguous server error", response=response, body=None)
            raise openai.APIConnectionError(request=request)
        return item

    def list_batches(*, limit):
        assert limit == 100

        def iter_pages():
            sdk.list_pages.append("foreign")
            yield SimpleNamespace(data=[
                SimpleNamespace(id="batch_other", input_file_id="file_other", endpoint="/v1/images/generations"),
                SimpleNamespace(id="batch_wrong_endpoint", input_file_id="file_1", endpoint="/v1/embeddings"),
            ])
            sdk.list_pages.append("match")
            visible = list(sdk.accepted.values()) if sdk.visible else []
            yield SimpleNamespace(data=visible + sdk.history_additions)
            if sdk.list_disconnect:
                request = httpx.Request("GET", "https://fixture.invalid/v1/batches")
                raise openai.APIConnectionError(request=request)

        return SimpleNamespace(iter_pages=iter_pages)

    def content(batch_id):
        rows = sdk.files_uploaded[sdk.accepted[batch_id].input_file_id]
        return SimpleNamespace(text="\n".join(json.dumps({
            "custom_id": row["custom_id"],
            "response": {"body": {"data": [{"b64_json": PNG_B64}]}},
        }) for row in rows))

    async def generate(**kwargs):
        sdk.parallel_prompts.append(kwargs["prompt"])
        await asyncio.sleep(0)
        return SimpleNamespace(data=[SimpleNamespace(b64_json=PNG_B64) for _ in range(kwargs["n"])])

    def generate_web(**kwargs):
        sdk.web_prompts.append(kwargs["prompt"])
        return SimpleNamespace(data=[SimpleNamespace(b64_json=PNG_B64)])

    def with_options(*, max_retries):
        sdk.paid_retry_options.append(max_retries)
        return client

    client = SimpleNamespace(
        with_options=with_options,
        files=SimpleNamespace(create=upload, content=content),
        images=SimpleNamespace(generate=generate_web),
        batches=SimpleNamespace(
            create=create, list=list_batches, retrieve=lambda batch_id: sdk.accepted[batch_id],
        ),
    )
    monkeypatch.setattr(openai, "OpenAI", lambda api_key: client)
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda api_key: SimpleNamespace(
        images=SimpleNamespace(generate=generate)
    ))
    monkeypatch.setattr(big, "load_api_key", lambda *args: "fixture-key")

    def invoke(command, *flags):
        monkeypatch.setattr(sys, "argv", [
            "batch_image_generator.py", command, "-c", str(character), "-v", str(variations),
            "--output", str(out), "--format", "png", "--yes", *flags,
        ])
        big.main()

    return SimpleNamespace(
        out=out, sdk=sdk, invoke=invoke, manifest=lambda: big.Manifest(out),
        hashes={big.prompt_hash(big.build_prompt(CHAR, _row(scene))) for scene in scenes},
        rows=[_row(scene) for scene in scenes],
    )


@pytest.mark.parametrize("encoding", ["cp932", "cp949", "utf-8"])
@pytest.mark.parametrize("command", ["batch", "parallel"])
def test_paid_progress_on_strict_redirected_output(cli_fixture, monkeypatch, encoding, command):
    with io.TextIOWrapper(io.BytesIO(), encoding=encoding, errors="strict") as stdout:
        with monkeypatch.context() as redirected:
            redirected.setattr(sys, "stdout", stdout)
            flags = ("--concurrency", "2", "--min-interval", "0") if command == "parallel" else ()
            cli_fixture.invoke(command, *flags)
    manifest = cli_fixture.manifest()
    if command == "batch":
        assert manifest.get_pending_batches() == ["batch_1"]
        assert list(cli_fixture.sdk.accepted) == ["batch_1"]
    else:
        assert len(cli_fixture.sdk.parallel_prompts) == 2
        assert {row["prompt_hash"] for row in manifest.data.values() if row.get("filename")} == cli_fixture.hashes


def test_closed_progress_pipe_does_not_cancel_parallel_results(cli_fixture, monkeypatch):
    class ClosedAtProgress(io.StringIO):
        def write(self, value):
            if "image(s)" in value:
                raise BrokenPipeError("closed fixture pipe")
            return super().write(value)

    with monkeypatch.context() as redirected:
        redirected.setattr(sys, "stdout", ClosedAtProgress())
        cli_fixture.invoke("parallel", "--concurrency", "2", "--min-interval", "0")
    assert len(cli_fixture.sdk.parallel_prompts) == 2
    assert {
        row["prompt_hash"] for row in cli_fixture.manifest().data.values() if row.get("filename")
    } == cli_fixture.hashes


def test_parallel_saves_another_paid_row_when_a_retry_diagnostic_fails(cli_fixture, monkeypatch, capsys):
    diagnostic_failed = asyncio.Event()
    first_prompt = big.build_prompt(CHAR, cli_fixture.rows[0])
    second_prompt = big.build_prompt(CHAR, cli_fixture.rows[1])

    class PipeClosesDuringRetry(io.StringIO):
        def write(self, value):
            if "Retry" in value:
                diagnostic_failed.set()
                raise BrokenPipeError("closed fixture retry pipe")
            return super().write(value)

    async def generate(**kwargs):
        if kwargs["prompt"] == first_prompt:
            raise OSError("synthetic provider interruption")
        await diagnostic_failed.wait()
        for _ in range(8):
            await asyncio.sleep(0)  # let the other task exit before this paid reply arrives
        return SimpleNamespace(data=[SimpleNamespace(b64_json=PNG_B64)])

    monkeypatch.setattr(openai, "AsyncOpenAI", lambda api_key: SimpleNamespace(
        images=SimpleNamespace(generate=generate),
    ))
    with monkeypatch.context() as redirected:
        redirected.setattr(sys, "stdout", PipeClosesDuringRetry())
        with pytest.raises(BrokenPipeError, match="closed fixture retry pipe"):
            cli_fixture.invoke("parallel", "--concurrency", "2", "--min-interval", "0")
    saved = {row["prompt_hash"] for row in cli_fixture.manifest().data.values() if row.get("filename")}
    assert saved == {big.prompt_hash(second_prompt)}
    assert "Row 1 did not finish" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["parallel", "batch"])
def test_cli_checks_the_requested_count_against_existing_files(cli_fixture, command):
    cli_fixture.invoke("parallel", "--min-interval", "0")
    assert len(list(cli_fixture.out.rglob("*.png"))) == 2
    if command == "parallel":
        cli_fixture.invoke("parallel", "--min-interval", "0", "--n", "2")
        assert len(cli_fixture.sdk.parallel_prompts) == 4
        assert len(list(cli_fixture.out.rglob("*.png"))) == 6
    else:
        cli_fixture.invoke("batch", "--n", "2")
        assert cli_fixture.manifest().get_pending_batches() == ["batch_1"]
        assert [row["body"]["n"] for row in cli_fixture.sdk.files_uploaded["file_1"]] == [2, 2]


def test_ack_is_durable_before_a_broken_output_pipe(cli_fixture, monkeypatch):
    class ClosedAtAcknowledgement(io.StringIO):
        def write(self, value):
            if "Batch submitted" in value:
                raise BrokenPipeError("closed fixture pipe")
            return super().write(value)

    with monkeypatch.context() as redirected:
        redirected.setattr(sys, "stdout", ClosedAtAcknowledgement())
        with pytest.raises(BrokenPipeError, match="closed fixture pipe"):
            cli_fixture.invoke("batch")
    assert cli_fixture.manifest().get_pending_batches() == ["batch_1"]
    cli_fixture.invoke("batch")
    assert len(cli_fixture.sdk.accepted) == 1


def test_batch_reports_when_the_accepted_id_cannot_be_recorded(cli_fixture, capsys):
    cli_fixture.sdk.after_accept = lambda file_id: cli_fixture.manifest().discard_batch_submission(file_id)
    with pytest.raises(RuntimeError, match="no local acknowledgement"):
        cli_fixture.invoke("batch", "--chunk-size", "1")
    receipt = capsys.readouterr()
    assert "Accepted Batch batch_1 for input file_1" in receipt.err
    assert "Batch submitted" not in receipt.out and "All batches submitted" not in receipt.out
    assert cli_fixture.sdk.create_attempts == ["file_1"]
    assert not cli_fixture.manifest().get_pending_batches()


@pytest.mark.parametrize("failure,error", [
    ("lost-reply", openai.APIConnectionError),
    ("server-5xx", openai.InternalServerError),
])
def test_unknown_create_holds_then_recovers_via_input_file(cli_fixture, failure, error):
    cli_fixture.sdk.lose_reply = failure
    with pytest.raises(error):
        cli_fixture.invoke("batch")
    assert list(cli_fixture.sdk.accepted) == ["batch_1"]
    assert cli_fixture.sdk.paid_retry_options == [0]
    assert {row["prompt_hash"] for row in cli_fixture.sdk.intent_at_create.values()} == cli_fixture.hashes

    cli_fixture.sdk.visible = False
    cli_fixture.invoke("batch")
    cli_fixture.invoke("parallel", "--min-interval", "0")
    assert list(cli_fixture.sdk.files_uploaded) == ["file_1"]
    assert list(cli_fixture.sdk.accepted) == ["batch_1"]
    assert not cli_fixture.sdk.parallel_prompts

    cli_fixture.sdk.visible = True
    cli_fixture.invoke("batch-status")
    loaded = cli_fixture.manifest()
    assert loaded.get_pending_batches() == []
    assert loaded.batch_submissions() == {}
    assert "match" in cli_fixture.sdk.list_pages
    assert {row["prompt_hash"] for row in loaded.data.values() if row.get("filename")} == cli_fixture.hashes
    cli_fixture.invoke("batch")
    assert len(cli_fixture.sdk.accepted) == 1


def test_recovered_ack_precedes_a_history_warning(cli_fixture, monkeypatch):
    cli_fixture.sdk.lose_reply = "lost-reply"
    with pytest.raises(openai.APIConnectionError):
        cli_fixture.invoke("batch")

    class ClosedAtWarning(io.StringIO):
        def write(self, value):
            raise BrokenPipeError("closed fixture stderr")

    cli_fixture.sdk.list_disconnect = True
    with monkeypatch.context() as redirected:
        redirected.setattr(sys, "stderr", ClosedAtWarning())
        with pytest.raises(BrokenPipeError, match="closed fixture stderr"):
            cli_fixture.invoke("batch-status")

    manifest = cli_fixture.manifest()
    assert manifest.get_pending_batches() == ["batch_1"]
    assert manifest.batch_submissions() == {}
    cli_fixture.invoke("batch-status")
    assert {row["prompt_hash"] for row in cli_fixture.manifest().data.values()
            if row.get("filename")} == cli_fixture.hashes


@pytest.mark.parametrize("mode", ["default", "explicit"])
def test_failed_local_ack_write_recovers_with_original_lineage(cli_fixture, monkeypatch, capsys, mode):
    replace = big.os.replace

    def fail_acknowledgement(path, end):
        candidate = json.loads(path.read_text(encoding="utf-8"))
        if candidate.get("_meta", {}).get("pending_batches"):
            raise OSError("fixture rejected acknowledgement write")
        return replace(path, end)

    with monkeypatch.context() as disk:
        disk.setattr(big.os, "replace", fail_acknowledgement)
        with pytest.raises(OSError, match="fixture rejected acknowledgement write"):
            cli_fixture.invoke("batch")
    assert "batch-status --batch-id batch_1" in capsys.readouterr().err
    assert list(cli_fixture.sdk.accepted) == ["batch_1"]
    saved = cli_fixture.manifest()
    assert saved.get_pending_batches() == []
    assert set(saved.batch_submissions()) == {"file_1"}
    assert not any(row.get("status") == "pending" for row in saved.data.values())

    flags = ("--batch-id", "batch_1") if mode == "explicit" else ()
    cli_fixture.invoke("batch-status", *flags)
    assert not cli_fixture.manifest().batch_submissions()
    assert {row["prompt_hash"] for row in cli_fixture.manifest().data.values()
            if row.get("filename")} == cli_fixture.hashes
    cli_fixture.invoke("batch")
    assert len(cli_fixture.sdk.accepted) == 1


def test_failed_intent_write_cannot_call_paid_create(cli_fixture, monkeypatch):
    replace = big.os.replace

    def reject_intent(path, end):
        candidate = json.loads(path.read_text(encoding="utf-8"))
        if candidate.get("_meta", {}).get("batch_submissions"):
            raise OSError("fixture rejected intent write")
        return replace(path, end)

    with monkeypatch.context() as disk:
        disk.setattr(big.os, "replace", reject_intent)
        with pytest.raises(OSError, match="fixture rejected intent write"):
            cli_fixture.invoke("batch")
    assert list(cli_fixture.sdk.files_uploaded) == ["file_1"]
    assert not cli_fixture.sdk.accepted
    cli_fixture.invoke("batch")
    assert len(cli_fixture.sdk.accepted) == 1


def failed_create(code, status):
    request = httpx.Request("POST", "https://fixture.invalid/v1/batches")
    if status is None:
        return openai.APIConnectionError(request=request)
    body = {"code": code}
    response = httpx.Response(status, json={"error": body}, request=request)
    error_type = openai.RateLimitError if status == 429 else openai.InternalServerError
    return error_type("synthetic provider response", response=response, body=body)


@pytest.mark.parametrize("code,release", [
    ("rate_limit_exceeded", True),
    ("slow_down", True),
    ("project_spend_limit_exceeded", True),
    (None, False),
    ("unrecognized_fixture_code", False),
])
def test_only_documented_429_refusals_release_the_intent(cli_fixture, code, release):
    cli_fixture.sdk.reject_next = failed_create(code, 429)
    with pytest.raises(openai.RateLimitError):
        cli_fixture.invoke("batch")
    assert cli_fixture.sdk.paid_retry_options == [0]
    assert cli_fixture.sdk.create_attempts == ["file_1"]
    assert not cli_fixture.sdk.accepted
    assert set(cli_fixture.manifest().batch_submissions()) == (set() if release else {"file_1"})
    cli_fixture.invoke("batch")
    assert len(cli_fixture.sdk.accepted) == int(release)


def test_cli_names_the_held_rows_and_preserves_them_on_absence(cli_fixture, capsys):
    cli_fixture.sdk.reject_next = failed_create("server_is_overloaded", 503)
    with pytest.raises(openai.InternalServerError):
        cli_fixture.invoke("batch")
    capsys.readouterr()

    for command in ("batch", "parallel"):
        cli_fixture.invoke(command)
        receipt = capsys.readouterr()
        assert "Row 1 is on hold from an unresolved Batch submission" in receipt.out
        assert "Row 2 is on hold from an unresolved Batch submission" in receipt.out
        if command == "parallel":
            assert "No rows are eligible for generation." in receipt.out
            assert "All rows already generated" not in receipt.out
    cli_fixture.invoke("batch-status")
    assert "--resolve-input file_1" in capsys.readouterr().err
    assert cli_fixture.sdk.create_attempts == ["file_1"]
    assert not cli_fixture.sdk.parallel_prompts
    assert set(cli_fixture.manifest().batch_submissions()) == {"file_1"}


@pytest.mark.parametrize("status,error", [(None, openai.APIConnectionError), (503, openai.InternalServerError)])
def test_verified_nonacceptance_releases_exactly_one_hold(cli_fixture, capsys, status, error):
    for _ in range(2):
        cli_fixture.sdk.reject_next = failed_create("server_is_overloaded", status)
        with pytest.raises(error):
            cli_fixture.invoke("batch", "--chunk-size", "1")
    assert set(cli_fixture.manifest().batch_submissions()) == {"file_1", "file_2"}
    assert not cli_fixture.sdk.accepted

    cli_fixture.invoke("batch-status", "--resolve-input", "file_1")
    assert "--confirm-unaccepted" in capsys.readouterr().err
    assert set(cli_fixture.manifest().batch_submissions()) == {"file_1", "file_2"}
    cli_fixture.invoke("batch-status", "--resolve-input", "file_1", "--confirm-unaccepted")
    assert "Released the confirmed unaccepted input file_1" in capsys.readouterr().out
    assert set(cli_fixture.manifest().batch_submissions()) == {"file_2"}
    assert cli_fixture.sdk.create_attempts == ["file_1", "file_2"]
    pages = list(cli_fixture.sdk.list_pages)
    cli_fixture.invoke("batch-status", "--resolve-input", "file_1", "--confirm-unaccepted")
    assert cli_fixture.sdk.list_pages == pages
    assert set(cli_fixture.manifest().batch_submissions()) == {"file_2"}

    cli_fixture.invoke("batch", "--chunk-size", "1")
    assert len(cli_fixture.sdk.accepted) == 1
    assert cli_fixture.sdk.accepted["batch_1"].input_file_id == "file_3"
    row = cli_fixture.sdk.files_uploaded["file_3"][0]
    assert row["body"]["prompt"] == big.build_prompt(CHAR, cli_fixture.rows[0])
    assert set(cli_fixture.manifest().batch_submissions()) == {"file_2"}


def test_explicit_resolution_recovers_an_accepted_batch_before_release(cli_fixture, capsys):
    cli_fixture.sdk.lose_reply = "lost-reply"
    with pytest.raises(openai.APIConnectionError):
        cli_fixture.invoke("batch")

    cli_fixture.invoke("batch-status", "--resolve-input", "file_1", "--confirm-unaccepted")
    receipt = capsys.readouterr()
    assert "Recovered Batch batch_1 for input file_1." in receipt.out
    assert "Released" not in receipt.out
    manifest = cli_fixture.manifest()
    assert not manifest.batch_submissions()
    assert {row["prompt_hash"] for row in manifest.data.values() if row.get("filename")} == cli_fixture.hashes
    cli_fixture.invoke("batch")
    assert cli_fixture.sdk.create_attempts == ["file_1"]


@pytest.mark.parametrize("history_problem", ["failed-read", "conflicting-ids"])
def test_confirmation_does_not_clear_a_hold_after_history_problem(cli_fixture, capsys, history_problem):
    if history_problem == "failed-read":
        cli_fixture.sdk.reject_next = failed_create(None, None)
        cli_fixture.sdk.list_disconnect = True
        expected = "Batch history check failed"
    else:
        cli_fixture.sdk.lose_reply = "lost-reply"
        cli_fixture.sdk.history_additions = [SimpleNamespace(
            id="batch_other_match", input_file_id="file_1", endpoint=big.BATCH_IMAGE_ENDPOINT,
        )]
        expected = "multiple Batch IDs refer to it"
    with pytest.raises(openai.APIConnectionError):
        cli_fixture.invoke("batch")

    if history_problem == "conflicting-ids":
        cli_fixture.invoke("batch-status")
        assert not cli_fixture.manifest().get_pending_batches()
    cli_fixture.invoke("batch-status", "--resolve-input", "file_1", "--confirm-unaccepted")
    assert expected in capsys.readouterr().err
    assert set(cli_fixture.manifest().batch_submissions()) == {"file_1"}
    assert not cli_fixture.manifest().get_pending_batches()
    assert cli_fixture.sdk.create_attempts == ["file_1"]


def test_status_checks_the_next_batch_after_an_expiry_without_output(cli_fixture):
    cli_fixture.invoke("batch", "--chunk-size", "1")
    expired = cli_fixture.sdk.accepted["batch_1"]
    expired.status = "expired"
    expired.output_file_id = None
    cli_fixture.invoke("batch-status")
    manifest = cli_fixture.manifest()
    assert not manifest.get_pending_batches()
    assert [row["batch_id"] for row in manifest.data.values() if row.get("filename")] == ["batch_2"]


def test_confirmation_without_a_target_is_rejected_before_history(cli_fixture, capsys):
    with pytest.raises(SystemExit) as result:
        cli_fixture.invoke("batch-status", "--confirm-unaccepted")
    assert result.value.code == 2
    assert "requires --resolve-input FILE_ID" in capsys.readouterr().err
    assert not cli_fixture.sdk.list_pages


@pytest.mark.parametrize("mixed", [False, True])
def test_web_generate_explains_batch_holds_and_resumes_after_release(cli_fixture, monkeypatch, mixed):
    cli_fixture.sdk.reject_next = failed_create("server_is_overloaded", 503)
    with pytest.raises(openai.InternalServerError):
        cli_fixture.invoke("batch", "--chunk-size", "1")
    monkeypatch.setattr(webapp, "DEFAULT_OUTPUT_DIR", cli_fixture.out)
    monkeypatch.setattr(webapp, "REFS_DIR", cli_fixture.out / "refs")
    monkeypatch.setattr(webapp, "get_api_key", lambda *_: "fixture-key")
    finished = Event()
    worker = webapp._generation_worker

    def notify_when_finished(*args):
        try:
            worker(*args)
        finally:
            finished.set()

    monkeypatch.setattr(webapp, "_generation_worker", notify_when_finished)
    client = webapp.app.test_client()

    def generate():
        finished.clear()
        response = client.post("/api/generate", json={
            "character": CHAR, "variations": cli_fixture.rows if mixed else cli_fixture.rows[:1],
            "settings": {"model": "gpt-image-1", "format": "png"},
        })
        assert response.status_code == 200
        assert finished.wait(timeout=3)
        status = client.get(f"/api/generate/{response.json['job_id']}")
        assert status.status_code == 200
        return status.json

    blocked = generate()
    if mixed:
        assert blocked["status"] == "completed" and blocked["completed"] == 1
        message = "\n".join(blocked["log"])
    else:
        assert blocked["status"] == "error" and blocked["total"] == 0
        message = blocked["error"]
    assert "1 row(s) are on hold" in message and "batch-status" in message
    assert len(cli_fixture.sdk.web_prompts) == int(mixed)
    cli_fixture.invoke("batch-status", "--resolve-input", "file_1", "--confirm-unaccepted")
    resumed = generate()
    assert resumed["status"] == "completed" and resumed["completed"] == 1
    assert len(cli_fixture.sdk.web_prompts) == int(mixed) + 1
    assert cli_fixture.sdk.create_attempts == ["file_1"]
