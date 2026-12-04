# -*- coding: utf-8 -*-
"""
Batch Image Generator
Reads character templates (JSON) and variation sheets (CSV), then mass-generates
images via OpenAI or fal.ai (FLUX) in parallel or batch mode.

Usage:
  python batch_image_generator.py parallel  --character char.json --variations shots.csv
  python batch_image_generator.py batch     --character char.json --variations shots.csv
  python batch_image_generator.py batch-status --batch-id batch_abc123 --character char.json --variations shots.csv
"""

import argparse
import asyncio
import base64
import contextlib
import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
import urllib.request
import uuid
from configparser import ConfigParser
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

# ---------------------------------------------------------------------------
# Provider detection
# ---------------------------------------------------------------------------

FAL_MODELS = {
    "flux-pro":     "fal-ai/flux-pro/v1.1",
    "flux-dev":     "fal-ai/flux/dev",
    "flux-2-flash": "fal-ai/flux-2/flash",
    "flux-schnell": "fal-ai/flux/schnell",
}

FAL_WEBP_SUPPORT = {"flux-2-flash"}

OPENAI_MODELS = {"gpt-image-1", "gpt-image-1.5", "gpt-image-1-mini"}

ALL_MODELS = set(FAL_MODELS.keys()) | OPENAI_MODELS


def is_fal_model(model: str) -> bool:
    return model in FAL_MODELS


def fal_endpoint(model: str) -> str:
    return FAL_MODELS[model]


# ---------------------------------------------------------------------------
# Cost tables
# ---------------------------------------------------------------------------

# OpenAI: output tokens per image
TOKEN_COUNTS = {
    ("low",    "1024x1024"): 272,
    ("low",    "1024x1536"): 408,
    ("low",    "1536x1024"): 400,
    ("medium", "1024x1024"): 1056,
    ("medium", "1024x1536"): 1584,
    ("medium", "1536x1024"): 1568,
    ("high",   "1024x1024"): 4160,
    ("high",   "1024x1536"): 6240,
    ("high",   "1536x1024"): 6208,
}

COST_PER_TOKEN = {
    "gpt-image-1":      0.000040,
    "gpt-image-1.5":    0.000040,
    "gpt-image-1-mini": 0.000010,
}

# fal.ai: dollars per megapixel
FAL_COST_PER_MP = {
    "flux-pro":     0.050,
    "flux-dev":     0.025,
    "flux-2-flash": 0.005,
    "flux-schnell": 0.003,
}

BATCH_DISCOUNT = 0.50

# fal.ai size mapping: our WxH -> fal image_size parameter
FAL_SIZE_MAP = {
    "1024x1024": {"width": 1024, "height": 1024},
    "1024x1536": {"width": 1024, "height": 1536},
    "1536x1024": {"width": 1536, "height": 1024},
}

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"
CHARACTERS_DIR = Path(__file__).resolve().parent / "characters"
MAX_RETRIES = 3
BACKOFF_BASE = 2.0

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_api_key(provider: str = "openai") -> str:
    """Load API key for the given provider ('openai' or 'fal')."""
    settings_path = Path(__file__).resolve().parent / "settings.json"
    settings = {}
    if settings_path.exists():
        try:
            with open(settings_path, "r", encoding="utf-8") as f:
                settings = json.load(f)
        except (json.JSONDecodeError, OSError):
            pass

    if provider == "fal":
        key = os.environ.get("FAL_KEY") or settings.get("fal_key", "")
        if key:
            return key
        raise ValueError("FAL_KEY not found in environment or settings.json.")
    else:
        key = os.environ.get("OPENAI_API_KEY") or settings.get("api_key", "")
        if key:
            return key
        raise ValueError("OPENAI_API_KEY not found in environment or settings.json.")


def load_character(path: str) -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = CHARACTERS_DIR / p
    if not p.exists():
        raise FileNotFoundError(f"Character file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "core" not in data and "identity" in data:
        identity = data["identity"]
        parts = []
        if "age" in identity:
            parts.append(f"A {identity['age']}-year-old person")
        for field in ("hair", "eyes", "skin", "body", "face"):
            if field in identity:
                parts.append(str(identity[field]))
        data["core"] = ", ".join(parts) if parts else ""
    if not data.get("core"):
        raise ValueError("Character template must have a 'core' description or an 'identity' block.")
    data.setdefault("name", p.stem)
    # The name is the output folder: refuse a bad one before anything is paid for.
    safe_path_part(str(data["name"]), "character")
    data.setdefault("style", "")
    data.setdefault("negative", "")
    return data


def load_variations(path: str) -> list[dict]:
    p = Path(path)
    if not p.is_absolute():
        p = CHARACTERS_DIR / p
    if not p.exists():
        raise FileNotFoundError(f"Variations CSV not found: {p}")
    rows = []
    with open(p, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if not row.get("scene") or not row.get("outfit"):
                print(f"WARNING: Row {i + 1} missing required 'scene' or 'outfit' — skipping.")
                continue
            try:
                safe_path_part(row.get("category") or "")
            except ValueError:
                print(f"WARNING: Row {i + 1} has an invalid category {row.get('category')!r} — skipping.")
                continue
            rows.append(row)
    if not rows:
        raise ValueError("No valid rows found in variations CSV.")
    return rows


STYLE_TIERS = {
    "candid": {
        "categories": {"morning", "cozy", "selfies", "errands"},
        "style": (
            "Natural smartphone photo, believable social-media candid. "
            "Real skin texture with visible pores, soft flyaway hairs, "
            "slightly off-center framing, authentic casual photography."
        ),
        "realism": (
            "This must look like a real smartphone photo, not AI-generated. "
            "Natural skin texture, real environment with everyday objects, "
            "authentic phone camera quality with slight lens distortion."
        ),
    },
    "natural": {
        "categories": {"lifestyle", "social", "fitness", "beach", "travel"},
        "style": (
            "Natural photography with good composition. Shot on a modern "
            "smartphone or decent camera. Real skin texture, natural colors, "
            "authentic depth of field, warm natural lighting."
        ),
        "realism": (
            "This must look like a real photograph, not AI-generated. "
            "Natural skin texture, authentic environment, real depth of field, "
            "genuine ambient lighting."
        ),
    },
    "professional": {
        "categories": {"professional"},
        "style": (
            "High-quality professional photography. Shot on a DSLR with a "
            "prime lens. Shallow depth of field, intentional flattering lighting, "
            "sharp focus on eyes, professional color grading."
        ),
        "realism": (
            "This must look like a real professional photograph, not AI-generated. "
            "Natural skin texture even under professional lighting, authentic lens "
            "bokeh, real catch-lights in eyes."
        ),
    },
}

_CATEGORY_TO_TIER = {}
for _tier_name, _tier_data in STYLE_TIERS.items():
    for _cat in _tier_data["categories"]:
        _CATEGORY_TO_TIER[_cat] = _tier_name


def _get_style_tier(category: str) -> dict:
    tier_name = _CATEGORY_TO_TIER.get(category.strip().lower(), "candid")
    return STYLE_TIERS[tier_name]


def build_prompt(char: dict, row: dict) -> str:
    """Construct prompt: identity -> scene -> technical -> style (-> tier realism when no style)."""
    core = char["core"].rstrip(".")
    parts = [core + "."]

    scene_block = []
    scene_block.append(row["scene"] + ".")
    scene_block.append(f"Wearing {row['outfit']}.")
    if row.get("pose"):
        scene_block.append(row["pose"] + ".")
    if row.get("location"):
        scene_block.append(row["location"] + ".")
    parts.append(" ".join(scene_block))

    tech_lines = []
    if row.get("camera"):
        tech_lines.append(f"Camera: {row['camera']}.")
    if row.get("emotion"):
        tech_lines.append(f"Emotion: {row['emotion']}.")
    if row.get("lighting"):
        tech_lines.append(f"Lighting: {row['lighting']}.")
    if tech_lines:
        parts.append(" ".join(tech_lines))

    # The character's own style, when it has one, is the style. The category
    # tier's photographic style and realism paragraph are only the fallback, so
    # an illustrated character is not told to look like a smartphone photo.
    own_style = (char.get("style") or "").strip()
    if own_style:
        parts.append(f"Style: {own_style.rstrip('.')}.")
    else:
        category = (row.get("category") or "").strip().lower()
        tier = _get_style_tier(category)
        parts.append(f"Style: {tier['style']}")
        parts.append(f"Realism: {tier['realism']}")

    if char.get("negative"):
        parts.append(f"Avoid: {char['negative']}.")

    return "\n\n".join(parts)


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def make_custom_id(char_name: str, row: dict, idx: int, img_n: int = 0) -> str:
    cat = row.get("category", "general").strip() or "general"
    base = f"{char_name}_{cat}_{idx:04d}"
    if img_n > 0:
        base += f"_{img_n}"
    return base


def estimate_cost(model: str, quality: str, size: str, count: int, is_batch: bool) -> float:
    if is_fal_model(model):
        s = size if size != "auto" else "1024x1024"
        dims = FAL_SIZE_MAP.get(s, {"width": 1024, "height": 1024})
        megapixels = (dims["width"] * dims["height"]) / 1_000_000
        per_mp = FAL_COST_PER_MP.get(model, 0.012)
        return per_mp * megapixels * count

    q = quality if quality != "auto" else "medium"
    s = size if size != "auto" else "1024x1024"
    tokens = TOKEN_COUNTS.get((q, s), TOKEN_COUNTS[("medium", "1024x1024")])
    per_token = COST_PER_TOKEN.get(model, COST_PER_TOKEN["gpt-image-1"])
    cost = tokens * per_token * count
    if is_batch:
        cost *= (1.0 - BATCH_DISCOUNT)
    return cost


def display_cost(args, total_images: int):
    direct = estimate_cost(args.model, args.quality, args.size, total_images, False)
    batch = estimate_cost(args.model, args.quality, args.size, total_images, True)
    mode_label = "batch" if args.command == "batch" else "direct"
    active_cost = batch if args.command == "batch" else direct
    print(f"\n{'='*50}")
    print(f"  Rows: {total_images // args.n}  |  Images/row: {args.n}  |  Total: {total_images}")
    print(f"  Model: {args.model}  |  Quality: {args.quality}  |  Size: {args.size}")
    print(f"  Estimated cost (direct): ${direct:.2f}")
    print(f"  Estimated cost (batch):  ${batch:.2f}")
    print(f"  This run ({mode_label}):        ${active_cost:.2f}")
    print(f"{'='*50}\n")
    return active_cost


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

class Manifest:
    """manifest.json for one output folder, safe to share between processes.

    Each instance remembers only what it changed. Every save takes a lock file
    beside the manifest, re-reads the file, applies those changes on top and
    swaps the result in, so the web app and a CLI run (or two CLI runs) writing
    the same folder keep each other's entries.
    """

    LOCK_TIMEOUT_SECONDS = 30.0
    STALE_LOCK_SECONDS = 120.0

    def __init__(self, output_dir: Path):
        self.path = Path(output_dir) / "manifest.json"
        self.data: dict = self._read()
        self._changed: set[str] = set()
        self._removed: set[str] = set()
        self._batches_added: set[str] = set()
        self._batches_removed: set[str] = set()

    def _read(self) -> dict:
        if not self.path.exists():
            return {}
        with open(self.path, "r", encoding="utf-8") as f:
            return json.load(f)

    @contextlib.contextmanager
    def _lock(self):
        lock = self.path.with_name(self.path.name + ".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.LOCK_TIMEOUT_SECONDS
        while True:
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                break
            except FileExistsError:
                try:
                    if time.time() - lock.stat().st_mtime > self.STALE_LOCK_SECONDS:
                        lock.unlink()  # a writer that died holding it
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Manifest is locked by another writer: {lock}")
                time.sleep(0.05)
        try:
            yield
        finally:
            try:
                lock.unlink()
            except FileNotFoundError:
                pass

    def remove(self, key: str):
        if self.data.pop(key, None) is not None:
            self._removed.add(key)
            self._changed.discard(key)
            self._save()

    def has_hash(self, ph: str, required_images: int = 1) -> bool:
        """True when a saved image count or a tracked submission covers this prompt."""
        if self.is_batch_held(ph):
            return True
        active = set(self.get_pending_batches())
        saved_paths = set()
        for key, entry in self.data.items():
            if key == "_meta" or not isinstance(entry, dict):
                continue
            if entry.get("prompt_hash") != ph:
                continue
            if entry.get("status") == "pending" and entry.get("batch_id") in active:
                return True
            filename = entry.get("filename")
            if filename and not entry.get("partial"):
                path = self.path.parent / filename.replace("\\", "/")
                if path.is_file():
                    saved_paths.add(path)
                    if len(saved_paths) >= required_images:
                        return True
        return False

    def release_pending(self, batch_id: str) -> int:
        """Drop the pending rows of a finished batch so they can be retried. Returns the count."""
        stale = [k for k, e in self.data.items()
                 if k != "_meta" and isinstance(e, dict)
                 and e.get("status") == "pending" and e.get("batch_id") == batch_id]
        for k in stale:
            del self.data[k]
            self._removed.add(k)
            self._changed.discard(k)
        if stale:
            self._save()
        return len(stale)

    def next_index(self) -> int:
        """One past the highest index in any saved image's file name.

        Only entries with a filename count, so other keys (pending_*,
        unsaved_*_<time>) can never push the numbering forward.
        """
        best = 0
        for key, entry in self.data.items():
            if key == "_meta" or not isinstance(entry, dict) or not entry.get("filename"):
                continue
            tail = Path(entry["filename"]).stem.rsplit("_", 1)[-1]
            if tail.isdigit():
                best = max(best, int(tail))
        return best + 1

    def _stage_entry(self, key: str, entry: dict):
        self.data[key] = entry
        self._changed.add(key)
        self._removed.discard(key)

    def add(self, key: str, entry: dict):
        self._stage_entry(key, entry)
        self._save()

    def batch_submissions(self) -> dict[str, dict]:
        return self.data.get("_meta", {}).get("batch_submissions", {})

    def is_batch_held(self, prompt: str) -> bool:
        return any(
            row["prompt_hash"] == prompt
            for rows in self.batch_submissions().values()
            for row in rows.values()
        )

    def remember_batch_submission(self, file_id: str, rows: dict[str, dict]):
        """Hold the uploaded input and its row metadata before the paid create."""
        def remember(disk):
            disk.setdefault("_meta", {}).setdefault("batch_submissions", {})[file_id] = rows

        self._save(remember)

    def discard_batch_submission(self, file_id: str) -> bool:
        """Remove a single rejected or explicitly resolved submission hold."""
        def discard(disk):
            return disk.get("_meta", {}).get("batch_submissions", {}).pop(file_id, None) is not None

        return self._save(discard)

    def record_batch(self, file_id: str, batch_id: str):
        """Replace the matching intent with its tracked batch and rows in one save."""
        def record(disk):
            meta = disk.get("_meta", {})
            rows = meta.get("batch_submissions", {}).pop(file_id, None)
            if rows is None:
                # Another reader already recorded this intent under the same lock.
                return
            pending = meta.setdefault("pending_batches", [])
            if batch_id not in pending:
                pending.append(batch_id)
            for custom_id, row in rows.items():
                disk[f"pending_{custom_id}"] = {
                    **row, "custom_id": custom_id, "batch_id": batch_id, "status": "pending",
                }

        self._save(record)

    def add_batch_ids(self, batch_ids: list[str]):
        meta = self.data.setdefault("_meta", {})
        existing = list(meta.get("pending_batches", []))
        for bid in batch_ids:
            if bid not in existing:
                existing.append(bid)
        meta["pending_batches"] = existing
        self._batches_added.update(batch_ids)
        self._batches_removed.difference_update(batch_ids)
        self._save()

    def get_pending_batches(self) -> list[str]:
        return self.data.get("_meta", {}).get("pending_batches", [])

    def remove_batch_id(self, batch_id: str):
        meta = self.data.get("_meta", {})
        pending = meta.get("pending_batches", [])
        if batch_id in pending:
            pending.remove(batch_id)
        self._batches_removed.add(batch_id)
        self._batches_added.discard(batch_id)
        self._save()

    def _save(self, edit=None):
        """Merge this instance's changes and an optional locked edit into the file on disk.

        The merged result is written to a temp file unique to this writer and
        swapped in, so a crash mid-write cannot leave a truncated manifest.
        """
        with self._lock():
            disk = self._read()
            for key in self._removed:
                disk.pop(key, None)
            for key in self._changed:
                if key in self.data:
                    disk[key] = self.data[key]
            if self._batches_added or self._batches_removed or "_meta" in disk:
                pending = list(disk.get("_meta", {}).get("pending_batches", []))
                for bid in self._batches_added:
                    if bid not in pending:
                        pending.append(bid)
                pending = [b for b in pending if b not in self._batches_removed]
                disk.setdefault("_meta", {})["pending_batches"] = pending
            result = edit(disk) if edit is not None else None
            tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(disk, f, indent=2, ensure_ascii=False)
            os.replace(tmp, self.path)
            self.data = disk
            self._changed.clear()
            self._removed.clear()
            self._batches_added.clear()
            self._batches_removed.clear()
            return result


# ---------------------------------------------------------------------------
# Image saving
# ---------------------------------------------------------------------------

_PATH_PART_RE = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9 _.-]{0,63}$")
_WINDOWS_DEVICE_NAMES = {"CON", "PRN", "AUX", "NUL",
                         *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


class UnsafePathError(ValueError):
    """A folder name that could leave its parent folder or cannot be created."""


def safe_path_part(value: str, fallback: str = "general") -> str:
    """A single folder name: letters, digits, space, dot, dash, underscore.

    It may start with a letter, digit, underscore or dash (every name the web
    UI accepts). Raises UnsafePathError for anything that could leave its
    parent folder ("..", a separator, an absolute path, a drive) or that
    Windows cannot create (a trailing dot or space, a device name such as
    CON). Empty means the fallback.
    """
    part = (value or "").strip() or fallback
    if (not _PATH_PART_RE.match(part) or ".." in part or part[-1] in ". "
            or part.split(".")[0].upper() in _WINDOWS_DEVICE_NAMES):
        raise UnsafePathError(f"Invalid folder name: {part!r}")
    return part


def image_folder(output_dir: Path, char_name: str, category: str) -> Path:
    """output_dir/char_name/category, refused unless it stays inside output_dir."""
    folder = output_dir / safe_path_part(char_name, "character") / safe_path_part(category)
    if not folder.resolve().is_relative_to(Path(output_dir).resolve()):
        raise ValueError(f"Image folder escapes the output directory: {folder}")
    return folder


def file_index_of(path: Path) -> int:
    """The numeric index at the end of a saved image's file name."""
    return int(path.stem.rsplit("_", 1)[-1])


def manifest_key(output_dir: Path, path: Path) -> str:
    """The manifest key for a saved image: its full path under the output
    folder, extension included ("name/category/name_0001.png"). The file was
    created exclusively under exactly that name, so no other writer, in any
    category or format, can hold the same key."""
    return Path(path).relative_to(output_dir).as_posix()


def _write_new(folder: Path, char_name: str, file_idx: int, fmt: str, data: bytes) -> Path:
    """Write to the first free index at or after file_idx; never replaces a file."""
    folder.mkdir(parents=True, exist_ok=True)
    idx = file_idx
    while True:
        filepath = folder / f"{char_name}_{idx:04d}.{fmt}"
        try:
            with open(filepath, "xb") as f:
                f.write(data)
            return filepath
        except FileExistsError:
            idx += 1


def save_image(b64_data: str, output_dir: Path, char_name: str, category: str,
               file_idx: int, fmt: str) -> Path:
    """Save one image. The returned path's index may be above file_idx when that
    file already exists (use file_index_of); an existing image is never overwritten."""
    folder = image_folder(output_dir, char_name, category)
    return _write_new(folder, folder.parent.name, file_idx, fmt, base64.b64decode(b64_data))


def save_image_from_url(url: str, output_dir: Path, char_name: str, category: str,
                        file_idx: int, fmt: str) -> Path:
    """Download image from a URL and save it locally (same rules as save_image)."""
    folder = image_folder(output_dir, char_name, category)
    req = urllib.request.Request(url, headers={"User-Agent": "CharacterGenerator/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    return _write_new(folder, folder.parent.name, file_idx, fmt, data)


def fal_output_format(model: str, requested_fmt: str) -> str:
    """FLUX 1 models only support jpeg/png. FLUX 2 Flash supports webp too."""
    if model in FAL_WEBP_SUPPORT:
        return requested_fmt if requested_fmt in ("png", "jpeg", "webp") else "png"
    return requested_fmt if requested_fmt in ("png", "jpeg") else "jpeg"


def generate_fal(prompt: str, model: str, size: str, fmt: str,
                 num_images: int = 1, safety: bool = False) -> tuple[list[str], str]:
    """Generate image(s) via fal.ai FLUX. Returns (list of image URLs, actual format used)."""
    import fal_client

    endpoint = fal_endpoint(model)
    dims = FAL_SIZE_MAP.get(size, {"width": 1024, "height": 1024})
    actual_fmt = fal_output_format(model, fmt)

    arguments = {
        "prompt": prompt,
        "image_size": dims,
        "num_images": num_images,
        "output_format": actual_fmt,
        "enable_safety_checker": safety,
        "guidance_scale": 2.5,
    }

    result = fal_client.subscribe(endpoint, arguments=arguments)

    urls = []
    for img in result.get("images", []):
        url = img.get("url", "")
        if url:
            urls.append(url)
    return urls, actual_fmt


# ---------------------------------------------------------------------------
# Parallel mode
# ---------------------------------------------------------------------------

async def generate_one(client, prompt: str, args, semaphore, rate_event,
                       min_interval: float) -> list[str]:
    """Generate image(s) for a single prompt with retry and rate limiting."""
    async with semaphore:
        await rate_event.wait()

        for attempt in range(MAX_RETRIES):
            try:
                rate_event.clear()
                asyncio.get_event_loop().call_later(min_interval, rate_event.set)

                params = {
                    "model": args.model,
                    "prompt": prompt,
                    "n": args.n,
                    "size": args.size,
                    "quality": args.quality,
                    "moderation": args.moderation,
                }
                if args.format != "png":
                    params["output_format"] = args.format
                if args.compression and args.format in ("webp", "jpeg"):
                    params["output_compression"] = args.compression

                result = await client.images.generate(**params)
                return [img.b64_json for img in result.data]

            except Exception as e:
                err_str = str(e).lower()
                if "content_policy" in err_str or "moderation" in err_str:
                    print(f"  MODERATION REFUSAL: {str(e)[:120]}")
                    return []
                if attempt < MAX_RETRIES - 1:
                    wait = BACKOFF_BASE ** (attempt + 1)
                    print(f"  Retry {attempt + 1}/{MAX_RETRIES} in {wait:.1f}s: {str(e)[:100]}")
                    await asyncio.sleep(wait)
                else:
                    print(f"  FAILED after {MAX_RETRIES} attempts: {str(e)[:150]}")
                    return []
    return []


async def run_parallel(args, char: dict, variations: list[dict]):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=load_api_key())

    output_dir = Path(args.output)
    manifest = Manifest(output_dir)

    prompts_and_meta = []
    for i, row in enumerate(variations):
        prompt = build_prompt(char, row)
        ph = prompt_hash(prompt)
        if manifest.has_hash(ph, args.n):
            if manifest.is_batch_held(ph):
                print(f"  Row {i + 1} is on hold from an unresolved Batch submission. Run batch-status.")
            else:
                print(f"  Skipping row {i + 1} (already generated or tracked by a batch)")
            continue
        prompts_and_meta.append((i, row, prompt, ph))

    if not prompts_and_meta:
        print("All rows already generated. Nothing to do.")
        return

    total_images = len(prompts_and_meta) * args.n
    display_cost(args, total_images)

    if not args.yes:
        confirm = input("Proceed? [y/N]: ").strip().lower()
        if confirm != "y":
            print("Aborted.")
            return

    semaphore = asyncio.Semaphore(args.concurrency)
    rate_event = asyncio.Event()
    rate_event.set()

    file_counter = manifest.next_index()

    completed = 0
    failed = 0

    async def process_row(idx, row, prompt, ph):
        nonlocal file_counter, completed, failed
        images = await generate_one(client, prompt, args, semaphore, rate_event, args.min_interval)
        if not images:
            failed += 1
            return

        category = row.get("category", "general")
        for img_i, b64 in enumerate(images):
            try:
                filepath = save_image(b64, output_dir, char["name"], category, file_counter, args.format)
            except Exception as e:
                print(f"  Row {idx + 1}: image {img_i + 1} could not be saved: {e}")
                failed += 1
                return
            fid = file_index_of(filepath)
            file_counter = fid + 1
            key = manifest_key(output_dir, filepath)
            manifest.add(key, {
                "custom_id": make_custom_id(char["name"], row, idx, img_i),
                "filename": str(filepath.relative_to(output_dir)),
                "prompt_hash": ph,
                "model": args.model,
                "quality": args.quality,
                "size": args.size,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "batch_id": None,
            })
        completed += 1
        # A closed output pipe must not cancel other paid rows in gather().
        with contextlib.suppress(OSError):
            print(f"  [{completed}/{len(prompts_and_meta)}] Row {idx + 1} done - {len(images)} image(s)")

    tasks = [process_row(idx, row, prompt, ph) for idx, row, prompt, ph in prompts_and_meta]
    await asyncio.gather(*tasks)

    print(f"\nDone. Generated: {completed * args.n} | Failed: {failed} | Output: {output_dir}")


# ---------------------------------------------------------------------------
# Batch mode
# ---------------------------------------------------------------------------

BATCH_IMAGE_ENDPOINT = "/v1/images/generations"
BATCH_RECOVERY_PAGE_LIMIT = 5
# OpenAI documents these codes as request refusals. A bare 429 may be ambiguous.
BATCH_REFUSAL_429_CODES = {
    "rate_limit_exceeded", "slow_down", "insufficient_quota", "credit_balance_exhausted",
    "organization_usage_limit_exceeded", "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded", "api_key_spend_limit_exceeded",
}


def find_batch_submissions(client, file_ids: set[str]) -> tuple[dict[str, set[str]], bool]:
    """Find positive matches and report whether a history request failed."""
    from openai import APIError

    matches: dict[str, set[str]] = {}
    try:
        pages = client.batches.list(limit=100).iter_pages()
        for page in islice(pages, BATCH_RECOVERY_PAGE_LIMIT):
            for batch in page.data:
                if batch.input_file_id in file_ids and batch.endpoint == BATCH_IMAGE_ENDPOINT:
                    matches.setdefault(batch.input_file_id, set()).add(batch.id)
    except APIError:
        return matches, True
    return matches, False


def recover_batch_submissions(client, manifest: Manifest):
    """Recover positive matches while preserving holds without confirmation."""
    submissions = manifest.batch_submissions()
    if not submissions:
        return
    matches, history_failed = find_batch_submissions(client, set(submissions))
    for file_id, batch_ids in matches.items():
        if len(batch_ids) == 1:
            manifest.record_batch(file_id, next(iter(batch_ids)))
    if history_failed:
        print("Could not finish checking Batch history. Unresolved submissions stay on hold.", file=sys.stderr)
    for file_id in manifest.batch_submissions():
        print(f"  Batch input {file_id} is on hold. Use batch-status --resolve-input {file_id} to check it, "
              "or use --batch-id when you know the accepted ID.", file=sys.stderr)


def resolve_batch_input(client, manifest: Manifest, file_id: str, confirm_unaccepted: bool) -> str | None:
    matches, history_failed = find_batch_submissions(client, {file_id})
    batch_ids = matches.get(file_id, set())
    if len(batch_ids) == 1:
        batch_id = next(iter(batch_ids))
        manifest.record_batch(file_id, batch_id)
        print(f"Recovered Batch {batch_id} for input {file_id}.")
        return batch_id

    if batch_ids:
        print(f"Input {file_id} stays on hold because multiple Batch IDs refer to it. "
              "Verify the accepted ID and use batch-status --batch-id.", file=sys.stderr)
    elif history_failed:
        print(f"Input {file_id} stays on hold because the Batch history check failed.", file=sys.stderr)
    elif not confirm_unaccepted:
        print(f"Input {file_id} stays on hold. If OpenAI confirms this exact input was never accepted "
              "and the original command has ended, repeat with --confirm-unaccepted.", file=sys.stderr)
    elif manifest.discard_batch_submission(file_id):
        print(f"Released the confirmed unaccepted input {file_id}. Its rows can be generated again.")
    else:
        print(f"Input {file_id} has no unresolved hold in this output folder.")
    return None


def run_batch(args, char: dict, variations: list[dict]):
    from openai import APIStatusError, OpenAI
    client = OpenAI(api_key=load_api_key())

    output_dir = Path(args.output)
    manifest = Manifest(output_dir)
    recover_batch_submissions(client, manifest)

    jobs = []
    for i, row in enumerate(variations):
        prompt = build_prompt(char, row)
        ph = prompt_hash(prompt)
        if manifest.has_hash(ph, args.n):
            if manifest.is_batch_held(ph):
                print(f"  Row {i + 1} is on hold from an unresolved Batch submission. Run batch-status.")
            else:
                print(f"  Skipping row {i + 1} (saved or covered by a batch)")
            continue
        jobs.append((i, row, prompt, ph))

    if not jobs:
        if not manifest.batch_submissions():
            print("All rows already generated or covered by a batch. Nothing to submit.")
        return

    total_images = len(jobs) * args.n
    display_cost(args, total_images)

    if not args.yes:
        confirm = input("Proceed? [y/N]: ").strip().lower()
        if confirm != "y":
            print("Aborted.")
            return

    chunks = [jobs[i:i + args.chunk_size] for i in range(0, len(jobs), args.chunk_size)]
    print(f"Submitting {len(chunks)} batch(es) ({len(jobs)} total jobs, chunk size {args.chunk_size})...\n")

    # Without a provider idempotency key, an SDK retry could buy a second batch.
    create_batch = client.with_options(max_retries=0).batches.create
    batch_ids = []
    for ci, chunk in enumerate(chunks):
        lines = []
        pending_rows = {}
        for idx, row, prompt, ph in chunk:
            body = {
                "model": args.model,
                "prompt": prompt,
                "n": args.n,
                "size": args.size,
                "quality": args.quality,
                "moderation": args.moderation,
            }
            if args.format != "png":
                body["output_format"] = args.format
            if args.compression and args.format in ("webp", "jpeg"):
                body["output_compression"] = args.compression

            custom_id = make_custom_id(char["name"], row, idx)
            lines.append(json.dumps({
                "custom_id": custom_id,
                "method": "POST",
                "url": BATCH_IMAGE_ENDPOINT,
                "body": body,
            }))
            pending_rows[custom_id] = {
                "prompt_hash": ph,
                "model": args.model,
                "quality": args.quality,
                "size": args.size,
                "category": (row.get("category") or "general").strip() or "general",
            }

        jsonl_content = "\n".join(lines)
        jsonl_bytes = jsonl_content.encode("utf-8")

        uploaded = client.files.create(
            file=("batch_input.jsonl", io.BytesIO(jsonl_bytes)),
            purpose="batch",
        )
        print(f"  Chunk {ci + 1}/{len(chunks)}: Uploaded {len(chunk)} jobs (file {uploaded.id})")

        file_id = uploaded.id
        manifest.remember_batch_submission(file_id, pending_rows)
        try:
            batch = create_batch(
                input_file_id=file_id,
                endpoint=BATCH_IMAGE_ENDPOINT,
                completion_window="24h",
                metadata={"character": char["name"], "chunk": str(ci)},
            )
        except APIStatusError as exc:
            if exc.status_code in (400, 401, 403, 404, 422) or (
                exc.status_code == 429 and exc.code in BATCH_REFUSAL_429_CODES
            ):
                manifest.discard_batch_submission(file_id)
            raise
        batch_id = batch.id
        try:
            manifest.record_batch(file_id, batch_id)
        except Exception:
            # The durable input still holds the original rows if this write fails.
            with contextlib.suppress(OSError):
                print(f"Accepted Batch {batch_id} for input {file_id}; the local acknowledgement failed. "
                      f"Use batch-status --batch-id {batch_id} with the same output folder.",
                      file=sys.stderr, flush=True)
            raise
        print(f"  Chunk {ci + 1}/{len(chunks)}: Batch submitted - {batch_id}", flush=True)
        batch_ids.append(batch_id)

    print(f"\nAll batches submitted. IDs: {', '.join(batch_ids)}")
    print(f"Check status with:\n  python batch_image_generator.py batch-status --character {args.character} --variations {args.variations}")


# ---------------------------------------------------------------------------
# Batch status / download
# ---------------------------------------------------------------------------

def save_batch_results(jsonl_text: str, manifest: "Manifest", output_dir: Path,
                       char_name: str, batch_id: str, args) -> int:
    """Save every image in a batch output file and record it. Returns the image count."""
    file_counter = manifest.next_index()
    downloaded = 0
    for line in jsonl_text.strip().split("\n"):
        if not line.strip():
            continue
        result_obj = json.loads(line)
        custom_id = result_obj.get("custom_id", "")
        error = result_obj.get("error")
        if error:
            print(f"    FAILED [{custom_id}]: {error}")
            continue

        images = (result_obj.get("response") or {}).get("body", {}).get("data", [])
        pending_key = f"pending_{custom_id}"
        pending_entry = manifest.data.get(pending_key, {})
        category = pending_entry.get("category")
        if not category:
            # Older pending rows carry no category: custom_id is name_category_index.
            rest = custom_id[len(char_name) + 1:] if custom_id.startswith(char_name + "_") else custom_id
            category = rest.rsplit("_", 1)[0] or "general"

        saved_any = False
        for img in images:
            b64 = img.get("b64_json", "")
            if not b64:
                continue
            filepath = save_image(b64, output_dir, char_name, category, file_counter, args.format)
            fid = file_index_of(filepath)
            file_counter = fid + 1
            manifest.add(manifest_key(output_dir, filepath), {
                "custom_id": custom_id,
                "filename": str(filepath.relative_to(output_dir)),
                "prompt_hash": pending_entry.get("prompt_hash", ""),
                "model": pending_entry.get("model", args.model),
                "quality": pending_entry.get("quality", args.quality),
                "size": pending_entry.get("size", args.size),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "batch_id": batch_id,
            })
            saved_any = True
            downloaded += 1
        if saved_any:
            manifest.remove(pending_key)
    return downloaded


def run_batch_status(args, char: dict, variations: list[dict], *,
                     resolve_input: str | None = None, confirm_unaccepted: bool = False):
    from openai import OpenAI

    output_dir = Path(args.output)
    manifest = Manifest(output_dir)
    if resolve_input and resolve_input not in manifest.batch_submissions():
        print(f"Input {resolve_input} has no unresolved hold in this output folder.")
        return
    client = OpenAI(api_key=load_api_key())

    batch_ids = []
    if resolve_input:
        batch_id = resolve_batch_input(client, manifest, resolve_input, confirm_unaccepted)
        if batch_id is None:
            return
        batch_ids = [batch_id]
    elif args.batch_id:
        batch_ids = [args.batch_id]
    else:
        recover_batch_submissions(client, manifest)
        # Terminal handling removes IDs from the manifest during this pass.
        batch_ids = list(manifest.get_pending_batches())
        if not batch_ids:
            if not manifest.batch_submissions():
                print("No pending batches found in manifest. Use --batch-id to specify one.")
            return

    print(f"Checking {len(batch_ids)} batch(es)...\n")

    for bid in batch_ids:
        batch = client.batches.retrieve(bid)
        input_id = getattr(batch, "input_file_id", None)
        if input_id in manifest.batch_submissions() and batch.endpoint == BATCH_IMAGE_ENDPOINT:
            manifest.record_batch(input_id, bid)
        print(f"  Batch {bid}: {batch.status}")
        print(f"    Total: {batch.request_counts.total} | "
              f"Completed: {batch.request_counts.completed} | "
              f"Failed: {batch.request_counts.failed}")

        if batch.status in ("completed", "failed", "expired", "cancelled"):
            # Save every paid result the batch did produce first (an expired or
            # cancelled batch can still carry completed rows), then free the
            # rows that produced nothing so a later run generates them again.
            if getattr(batch, "output_file_id", None):
                print(f"    Downloading results...")
                content = client.files.content(batch.output_file_id)
                downloaded = save_batch_results(content.text, manifest, output_dir, char["name"], bid, args)
                print(f"    Downloaded {downloaded} image(s)")
            if batch.status == "failed" and getattr(batch, "error_file_id", None):
                err_content = client.files.content(batch.error_file_id)
                print(f"    Error details:\n{err_content.text[:500]}")
            manifest.remove_batch_id(bid)
            released = manifest.release_pending(bid)
            if batch.status != "completed":
                print(f"    Batch {batch.status}. Removed from tracking.")
            if released:
                print(f"    {released} row(s) produced no image and can be generated again.")

        else:
            elapsed = ""
            if batch.in_progress_at:
                mins = (time.time() - batch.in_progress_at) / 60
                elapsed = f" (running ~{mins:.0f} min)"
            print(f"    Still processing{elapsed}. Check again later.")


# ---------------------------------------------------------------------------
# Preview / dry-run
# ---------------------------------------------------------------------------

def run_preview(args, char: dict, variations: list[dict]):
    n = args.preview if args.preview else len(variations)
    for i, row in enumerate(variations[:n]):
        prompt = build_prompt(char, row)
        ph = prompt_hash(prompt)
        print(f"\n{'-'*60}")
        print(f"Row {i + 1} | Category: {row.get('category', 'general')} | Hash: {ph}")
        print(f"{'-'*60}")
        print(prompt)
    print(f"\n{'-'*60}")
    total = len(variations) * args.n
    display_cost(args, total)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Batch Image Generator — generate images from character templates + CSV variations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    # Shared arguments
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--character", "-c", required=True, help="Path to character template JSON")
    shared.add_argument("--variations", "-v", required=True, help="Path to variations CSV")
    shared.add_argument("--model", default="gpt-image-1",
                        choices=["gpt-image-1", "gpt-image-1.5", "gpt-image-1-mini"],
                        help="OpenAI image model (default: gpt-image-1)")
    shared.add_argument("--quality", "-q", default="medium",
                        choices=["low", "medium", "high", "auto"],
                        help="Image quality (default: medium)")
    shared.add_argument("--size", "-s", default="1024x1536",
                        choices=["1024x1024", "1024x1536", "1536x1024", "auto"],
                        help="Image size (default: 1024x1536 portrait)")
    shared.add_argument("--format", "-f", default="webp",
                        choices=["webp", "png", "jpeg"],
                        help="Output format (default: webp)")
    shared.add_argument("--compression", type=int, default=90,
                        help="Compression 0-100 for webp/jpeg (default: 90)")
    shared.add_argument("--moderation", default="low",
                        choices=["low", "auto"],
                        help="Moderation level (default: low)")
    shared.add_argument("--n", type=int, default=1,
                        help="Images per variation row (default: 1)")
    shared.add_argument("--output", "-o", default=str(DEFAULT_OUTPUT_DIR),
                        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})")
    shared.add_argument("--yes", "-y", action="store_true",
                        help="Skip confirmation prompt")
    shared.add_argument("--dry-run", action="store_true",
                        help="Print all prompts without generating")
    shared.add_argument("--preview", type=int, metavar="N",
                        help="Print first N prompts for quick validation")

    # parallel
    par = sub.add_parser("parallel", parents=[shared], help="Real-time parallel generation")
    par.add_argument("--concurrency", type=int, default=5,
                     help="Max concurrent requests (default: 5)")
    par.add_argument("--min-interval", type=float, default=0.5,
                     help="Min seconds between requests (default: 0.5)")

    # batch
    bat = sub.add_parser("batch", parents=[shared], help="Submit batch job (50%% cheaper)")
    bat.add_argument("--chunk-size", type=int, default=500,
                     help="Max rows per batch job (default: 500)")

    # batch-status
    bs = sub.add_parser("batch-status", parents=[shared], help="Check/download batch results")
    status_target = bs.add_mutually_exclusive_group()
    status_target.add_argument("--batch-id", help="Specific batch ID (otherwise checks all pending)")
    status_target.add_argument("--resolve-input", metavar="FILE_ID", help="Check a single held input for an accepted Batch")
    bs.add_argument("--confirm-unaccepted", action="store_true",
                    help="Release the selected hold after OpenAI confirms it was never accepted")

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "batch-status" and args.confirm_unaccepted and not args.resolve_input:
        parser.error("--confirm-unaccepted requires --resolve-input FILE_ID")

    char = load_character(args.character)
    variations = load_variations(args.variations)

    print(f"\nCharacter: {char['name']} | Variations: {len(variations)} rows | Mode: {args.command}")

    if args.preview or args.dry_run:
        run_preview(args, char, variations)
        if args.dry_run:
            print("Dry run complete. No images generated.")
        return

    if args.command == "parallel":
        asyncio.run(run_parallel(args, char, variations))
    elif args.command == "batch":
        run_batch(args, char, variations)
    elif args.command == "batch-status":
        run_batch_status(args, char, variations,
                         resolve_input=args.resolve_input, confirm_unaccepted=args.confirm_unaccepted)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}")
        sys.exit(1)
