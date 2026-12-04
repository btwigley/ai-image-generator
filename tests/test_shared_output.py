"""Drive the normal web and CLI entry points in separate processes."""

import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app as webapp  # noqa: E402
import batch_image_generator as generator  # noqa: E402

CHARACTER = {"name": "audit", "core": "A small test robot.", "style": "", "negative": ""}
ROW = {"scene": "sorting blocks", "outfit": "a red scarf", "category": "morning"}
SETTINGS = {"model": "gpt-image-1", "format": "png", "size": "1024x1024", "n": 1}
IMAGE = base64.b64encode(bytes.fromhex("89504e470d0a1a0a") + b"synthetic output").decode()


def model_response():
    return types.SimpleNamespace(data=[types.SimpleNamespace(b64_json=IMAGE)])


def run_synthetic_web_worker(output):
    """A child with no socket access, using the Flask route and fake SDK."""
    def refuse_network(name, _args):
        if name in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname"}:
            raise AssertionError("This fixture must never contact a network.")

    sys.addaudithook(refuse_network)
    webapp.DEFAULT_OUTPUT_DIR = output
    webapp.REFS_DIR = output.parent / "refs"
    webapp.get_api_key = lambda _provider: "fixture-only"

    def generate(**_params):
        (output.parent / "web-request-started").touch()
        deadline = time.monotonic() + 10
        while not (output.parent / "release-web").exists():
            if time.monotonic() > deadline:
                raise AssertionError("Test did not release the synthetic request.")
            time.sleep(0.02)
        return model_response()

    sdk = types.SimpleNamespace(images=types.SimpleNamespace(generate=generate))
    sys.modules["openai"] = types.SimpleNamespace(OpenAI=lambda api_key: sdk)
    finished = threading.Event()
    original_worker = webapp._generation_worker

    def worker(*args):
        try:
            original_worker(*args)
        finally:
            finished.set()

    webapp._generation_worker = worker
    client = webapp.app.test_client()
    response = client.post("/api/generate", json={
        "character": CHARACTER, "variations": [ROW], "settings": SETTINGS,
    })
    assert response.status_code == 200
    assert finished.wait(12)
    status = client.get(f"/api/generate/{response.json['job_id']}").json
    assert status["status"] == "completed" and status["completed"] == 1, status


def test_web_and_cli_processes_share_output_generation_lock(tmp_path, monkeypatch, capsys):
    output = tmp_path / "output"
    character = tmp_path / "character.json"
    character.write_text(json.dumps(CHARACTER), encoding="utf-8")
    variations = tmp_path / "rows.csv"
    variations.write_text("scene,outfit,category\nsorting blocks,a red scarf,morning\n", encoding="utf-8")

    cli_started = threading.Event()
    cli_paid = threading.Event()

    async def generate(**_params):
        cli_paid.set()
        return model_response()

    sdk = types.SimpleNamespace(images=types.SimpleNamespace(generate=generate))
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(AsyncOpenAI=lambda api_key: sdk))
    monkeypatch.setattr(generator, "load_api_key", lambda: "fixture-only")
    monkeypatch.setattr(sys, "argv", [
        "batch_image_generator.py", "parallel", "-c", str(character), "-v", str(variations),
        "--output", str(output), "--format", "png", "--size", "1024x1024", "--min-interval", "0", "--yes",
    ])

    def run_cli():
        cli_started.set()
        generator.main()

    child = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), str(output)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        deadline = time.monotonic() + 8
        while not (tmp_path / "web-request-started").exists():
            assert child.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)

        with ThreadPoolExecutor(max_workers=1) as executor:
            running = executor.submit(run_cli)
            try:
                assert cli_started.wait(2)
                assert not cli_paid.wait(0.5), "CLI started a duplicate request while the web job was active"
            finally:
                (tmp_path / "release-web").touch()
            running.result(timeout=8)
        assert not cli_paid.is_set(), "CLI did not recheck the manifest after the web job saved the image"
        assert len(list(output.rglob("*.png"))) == 1
        assert len(generator.Manifest(output).data) == 1
        assert "Waiting for another run using this output folder" in capsys.readouterr().err
    finally:
        (tmp_path / "release-web").touch()
        try:
            stdout, stderr = child.communicate(timeout=8)
        except subprocess.TimeoutExpired:
            child.kill()
            child.communicate()
            raise
        assert child.returncode == 0, stdout + stderr


if __name__ == "__main__":
    run_synthetic_web_worker(Path(sys.argv[1]))
