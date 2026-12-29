#!/usr/bin/env python3
"""Local faster-whisper transcription helper for AuraScribe.

Optional cross-chunk speaker tracking via Sherpa-ONNX WeSpeaker embeddings:
  --diarize --speaker-bank <path>

Outputs a single ASCII-safe JSON object on stdout:
  {"model": "...", "language": "...", "segments": [{"start": 0.0, "end": 1.2, "speaker": "Speaker 1", "text": "..."}]}
"""

import argparse
import glob
import json
import os
import sys
import urllib.request

SPEAKER_MODEL_NAME = "wespeaker_en_voxceleb_resnet34_LM.onnx"
SPEAKER_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    f"speaker-recongition-models/{SPEAKER_MODEL_NAME}"
)


def register_cuda12_dlls() -> None:
    """On Windows, ensure CUDA 12 runtime DLLs (cublas64_12.dll) are discoverable
    even when the system CUDA_PATH points to CUDA 13.x."""
    if sys.platform != "win32":
        return
    candidates: list[str] = []
    for path_entry in sys.path:
        if path_entry and "site-packages" in path_entry.lower():
            candidates.extend(glob.glob(os.path.join(path_entry, "nvidia", "*", "bin")))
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


def speaker_model_path() -> str:
    override = os.environ.get("AURASCRIBE_SPEAKER_MODEL", "").strip()
    if override:
        return override
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    model_dir = os.path.join(base, "aurascribe", "models")
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, SPEAKER_MODEL_NAME)
    if not os.path.isfile(path):
        tmp = path + ".part"
        urllib.request.urlretrieve(SPEAKER_MODEL_URL, tmp)
        os.replace(tmp, path)
    return path


def load_speaker_bank(bank_path: str | None) -> list[dict]:
    if not bank_path or not os.path.isfile(bank_path):
        return []
    with open(bank_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, list) else []


def save_speaker_bank(bank_path: str | None, bank: list[dict]) -> None:
    if not bank_path:
        return
    tmp = bank_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(bank, fh)
    os.replace(tmp, bank_path)


def assign_speakers(
    audio_path: str,
    segments: list[dict],
    bank_path: str | None,
    threshold: float,
) -> list[dict]:
    import numpy as np
    import sherpa_onnx
    from faster_whisper.audio import decode_audio

    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=speaker_model_path(),
        num_threads=max(1, min(4, os.cpu_count() or 1)),
        debug=False,
        provider="cpu",
    )
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
    sample_rate = 16000
    samples = decode_audio(audio_path, sampling_rate=sample_rate)
    bank = load_speaker_bank(bank_path)

    def normalize(vec):
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec

    def embed(start_s: float, end_s: float):
        a = max(0, int(start_s * sample_rate))
        b = min(len(samples), int(end_s * sample_rate))
        if b - a < int(0.35 * sample_rate):
            return None
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate=sample_rate, waveform=samples[a:b].tolist())
        stream.input_finished()
        if not extractor.is_ready(stream):
            return None
        return normalize(np.asarray(extractor.compute(stream), dtype=np.float32))

    last_speaker = bank[0]["label"] if bank else "Speaker 1"
    for seg in segments:
        duration = float(seg["end"]) - float(seg["start"])
        vec = embed(float(seg["start"]), float(seg["end"]))
        if vec is None:
            seg["speaker"] = last_speaker
            continue

        best_idx = -1
        best_sim = -1.0
        for idx, entry in enumerate(bank):
            centroid = np.asarray(entry["centroid"], dtype=np.float32)
            sim = float(np.dot(vec, centroid))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx >= 0 and best_sim >= threshold:
            entry = bank[best_idx]
            label = entry["label"]
            if duration >= 1.0:
                count = int(entry["count"])
                old = np.asarray(entry["centroid"], dtype=np.float32)
                updated = normalize((old * count + vec) / (count + 1))
                entry["centroid"] = updated.tolist()
                entry["count"] = count + 1
        elif not bank or duration >= 0.8:
            label = f"Speaker {len(bank) + 1}"
            bank.append({"label": label, "centroid": vec.tolist(), "count": 1})
        else:
            label = bank[best_idx]["label"] if best_idx >= 0 else last_speaker

        seg["speaker"] = label
        last_speaker = label

    save_speaker_bank(bank_path, bank)
    return segments


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe one audio file with faster-whisper.")
    parser.add_argument("audio", help="Path to local audio file")
    parser.add_argument("--model", default="large-v3-turbo", help="Whisper model name or path")
    parser.add_argument("--language", default=None, help="Optional BCP-47 language hint")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--compute-type", default=None, help="Optional CTranslate2 compute type")
    parser.add_argument("--initial-prompt", default=None, help="Optional vocabulary/speaker prompt")
    parser.add_argument("--word-timestamps", action="store_true", help="Include word-level timestamps")
    parser.add_argument("--diarize", action="store_true", help="Track speakers via Sherpa-ONNX embeddings")
    parser.add_argument("--speaker-bank", default=None, help="Path to shared cross-chunk speaker centroid JSON")
    parser.add_argument("--speaker-threshold", type=float, default=0.55, help="Cosine similarity match threshold")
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

    if args.diarize and segments:
        try:
            segments = assign_speakers(
                args.audio,
                segments,
                args.speaker_bank,
                args.speaker_threshold,
            )
        except ImportError:
            print(
                "Warning: sherpa-onnx not installed; continuing without speaker labels. Install with: pip install sherpa-onnx",
                file=sys.stderr,
            )
        except Exception as exc:
            print(f"Warning: speaker tracking failed ({exc}); continuing without speaker labels.", file=sys.stderr)

    payload = {
        "model": f"whisper:{args.model}",
        "device": device,
        "language": getattr(info, "language", language) or "",
        "segments": segments,
    }
    json.dump(payload, sys.stdout, ensure_ascii=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
