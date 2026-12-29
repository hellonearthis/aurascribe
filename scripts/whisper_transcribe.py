#!/usr/bin/env python3
"""Local faster-whisper transcription helper for AuraScribe.

Outputs a single JSON object on stdout:
  {"model": "...", "language": "...", "segments": [{"start": 0.0, "end": 1.2, "text": "..."}]}
"""

import argparse
import glob
import json
import os
import sys


def register_cuda12_dlls() -> None:
    """On Windows, ensure CUDA 12 runtime DLLs (cublas64_12.dll) are discoverable
    even when the system CUDA_PATH points to CUDA 13.x."""
    if sys.platform != "win32":
        return
    candidates: list[str] = []
    # Check pip-installed nvidia wheels first.
    for path_entry in sys.path:
        if path_entry and "site-packages" in path_entry.lower():
            candidates.extend(glob.glob(os.path.join(path_entry, "nvidia", "*", "bin")))
    # Check installed CUDA 12.x toolkits (prefer newest 12.x, e.g. v12.8).
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    toolkits = sorted(
        glob.glob(os.path.join(program_files, "NVIDIA GPU Computing Toolkit", "CUDA", "v12.*", "bin")),
        reverse=True,
    )
    candidates.extend(toolkits)

    current_path = os.environ.get("PATH", "")
    added: list[str] = []
    for directory in candidates:
        if os.path.isfile(os.path.join(directory, "cublas64_12.dll")):
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(directory)
                except OSError:
                    pass
            if directory.lower() not in current_path.lower():
                added.append(directory)
    if added:
        os.environ["PATH"] = os.pathsep.join(added + [current_path])


def detect_device(requested: str) -> tuple[str, str]:
    if requested != "auto":
        compute = "float16" if requested == "cuda" else "int8"
        return requested, compute
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def normalize_language(raw: str | None) -> str | None:
    if not raw:
        return None
    base = raw.strip().split("-", 1)[0].lower()
    return base if base.isalpha() and 2 <= len(base) <= 3 else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe one audio file with faster-whisper.")
    parser.add_argument("audio", help="Path to local audio file")
    parser.add_argument("--model", default="large-v3-turbo", help="Whisper model name or path")
    parser.add_argument("--language", default=None, help="Optional BCP-47 language hint")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--compute-type", default=None, help="Optional CTranslate2 compute type")
    parser.add_argument("--initial-prompt", default=None, help="Optional vocabulary/speaker prompt")
    parser.add_argument("--word-timestamps", action="store_true", help="Include word-level timestamps")
    args = parser.parse_args()

    register_cuda12_dlls()

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        print(
            f"faster-whisper is not installed ({exc}). Install it with: pip install faster-whisper",
            file=sys.stderr,
        )
        return 2

    device, default_compute = detect_device(args.device)
    compute_type = args.compute_type or default_compute
    language = normalize_language(args.language)

    model = WhisperModel(args.model, device=device, compute_type=compute_type)
    segments_iter, info = model.transcribe(
        args.audio,
        language=language,
        initial_prompt=args.initial_prompt or None,
        vad_filter=True,
        beam_size=5,
        word_timestamps=args.word_timestamps,
    )

    segments = []
    for seg in segments_iter:
        text = seg.text.strip()
        if not text:
            continue
        item = {
            "start": round(max(0.0, float(seg.start)), 3),
            "end": round(max(float(seg.start), float(seg.end)), 3),
            "text": text,
        }
        if args.word_timestamps and getattr(seg, "words", None):
            item["words"] = [
                {
                    "text": w.word.strip(),
                    "start": round(max(0.0, float(w.start)), 3),
                    "end": round(max(float(w.start), float(w.end)), 3),
                }
                for w in seg.words
                if w.word and w.word.strip()
            ]
        segments.append(item)

    payload = {
        "model": f"whisper:{args.model}",
        "device": device,
        "language": getattr(info, "language", language) or "",
        "segments": segments,
    }
    json.dump(payload, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
