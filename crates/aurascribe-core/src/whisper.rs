use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tempfile::NamedTempFile;
use tokio::process::Command;

pub const DEFAULT_WHISPER_MODEL: &str = "large-v3-turbo";

const EMBEDDED_SCRIPT: &str = include_str!("../../../scripts/whisper_transcribe.py");

#[derive(Debug, Clone)]
pub struct WhisperOptions {
    pub model: String,
    pub language_codes: Vec<String>,
    pub initial_prompt: Option<String>,
    pub device: String,
    pub word_timestamps: bool,
    pub diarize: bool,
    pub speaker_bank: Option<PathBuf>,
}

impl Default for WhisperOptions {
    fn default() -> Self {
        Self {
            model: DEFAULT_WHISPER_MODEL.to_string(),
            language_codes: Vec::new(),
            initial_prompt: None,
            device: "auto".to_string(),
            word_timestamps: false,
            diarize: false,
            speaker_bank: None,
        }
    }
}

#[derive(Debug, Deserialize)]
struct WhisperOutput {
    model: String,
    #[serde(default)]
    segments: Vec<WhisperSegment>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WhisperWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WhisperSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default)]
    pub speaker: Option<String>,
    #[serde(default)]
    pub words: Vec<WhisperWord>,
}

fn format_offset_mmss(seconds: f64) -> String {
    let ms = (seconds.max(0.0) * 1000.0).round() as u64;
    format!("{:02}:{:02}.{:03}", ms / 60_000, ms / 1000 % 60, ms % 1000)
}

fn format_whisper_turns(segments: &[WhisperSegment]) -> String {
    let mut lines = Vec::with_capacity(segments.len());
    for seg in segments {
        let text = seg
            .text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if text.is_empty() {
            continue;
        }
        let start = seg.start.max(0.0);
        let end = seg.end.max(start);
        let speaker = seg
            .speaker
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Speaker 1");
        lines.push(format!(
            "[{} - {}] {speaker}: {text}",
            format_offset_mmss(start),
            format_offset_mmss(end),
        ));
    }
    lines.join("\n")
}

fn python_executable() -> String {
    std::env::var("AURASCRIBE_WHISPER_PYTHON")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "python".to_string())
}

pub fn build_initial_prompt(speakers: &[String], vocab: &[String]) -> Option<String> {
    let mut terms = Vec::new();
    for term in speakers.iter().chain(vocab.iter()) {
        let clean = term.trim();
        if !clean.is_empty() {
            terms.push(clean);
        }
    }
    if terms.is_empty() {
        return None;
    }
    // Keep Whisper's prompt concise so it steers spelling without crowding context.
    let mut prompt = String::new();
    for term in terms {
        let next_len = if prompt.is_empty() {
            term.len()
        } else {
            prompt.len() + 2 + term.len()
        };
        if next_len > 400 {
            break;
        }
        if !prompt.is_empty() {
            prompt.push_str(", ");
        }
        prompt.push_str(term);
    }
    (!prompt.is_empty()).then_some(prompt)
}

pub async fn transcribe_file(audio_path: &Path, opts: &WhisperOptions) -> Result<(String, String)> {
    let (segments, model) = transcribe_segments(audio_path, opts).await?;
    Ok((format_whisper_turns(&segments), model))
}

pub async fn transcribe_segments(
    audio_path: &Path,
    opts: &WhisperOptions,
) -> Result<(Vec<WhisperSegment>, String)> {
    let custom_script = std::env::var_os("AURASCRIBE_WHISPER_SCRIPT")
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from);
    let temp_script = if custom_script.is_none() {
        let mut file = NamedTempFile::new().context("Cannot create temporary Whisper helper")?;
        std::io::Write::write_all(&mut file, EMBEDDED_SCRIPT.as_bytes())?;
        Some(file)
    } else {
        None
    };
    let script_path = custom_script
        .as_deref()
        .or_else(|| temp_script.as_ref().map(NamedTempFile::path))
        .context("Missing Whisper helper script path")?;

    let mut cmd = Command::new(python_executable());
    cmd.env_remove("GEMINI_API_KEY")
        .env_remove("GOOGLE_API_KEY")
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .arg(script_path)
        .arg(audio_path)
        .args(["--model", &opts.model, "--device", &opts.device]);

    if let Some(lang) = opts.language_codes.first().filter(|s| !s.trim().is_empty()) {
        cmd.args(["--language", lang]);
    }
    if let Some(prompt) = opts.initial_prompt.as_deref().filter(|s| !s.trim().is_empty()) {
        cmd.args(["--initial-prompt", prompt]);
    }
    if opts.word_timestamps {
        cmd.arg("--word-timestamps");
    }
    if opts.diarize {
        cmd.arg("--diarize");
        if let Some(bank) = &opts.speaker_bank {
            cmd.arg("--speaker-bank").arg(bank);
        }
    }

    let output = cmd
        .output()
        .await
        .context("Failed to run local Whisper via python. Set AURASCRIBE_WHISPER_PYTHON if needed.")?;
    ensure!(
        output.status.success(),
        "Local Whisper failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr).trim()
    );

    let parsed: WhisperOutput =
        serde_json::from_slice(&output.stdout).context("Invalid JSON from local Whisper helper")?;
    Ok((parsed.segments, parsed.model))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::parse_raw_turns;

    #[test]
    fn whisper_segments_parse_into_standard_turns() {
        let raw = format_whisper_turns(&[
            WhisperSegment {
                start: 0.25,
                end: 3.5,
                text: "Hello   from\nlocal whisper.".into(),
                speaker: None,
                words: Vec::new(),
            },
            WhisperSegment {
                start: 4.0,
                end: 5.0,
                text: "   ".into(),
                speaker: None,
                words: Vec::new(),
            },
            WhisperSegment {
                start: 65.1,
                end: 70.0,
                text: "Second minute.".into(),
                speaker: Some("Speaker 2".into()),
                words: Vec::new(),
            },
        ]);
        let turns = parse_raw_turns(&raw);
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].speaker, "Speaker 1");
        assert_eq!(turns[0].start.as_deref(), Some("00:00.250"));
        assert_eq!(turns[0].end.as_deref(), Some("00:03.500"));
        assert_eq!(turns[0].text, "Hello from local whisper.");
        assert_eq!(turns[1].speaker, "Speaker 2");
        assert_eq!(turns[1].start.as_deref(), Some("01:05.100"));
        assert_eq!(turns[1].end.as_deref(), Some("01:10.000"));
    }

    #[test]
    fn initial_prompt_combines_speakers_and_vocab_within_limit() {
        let prompt = build_initial_prompt(&["Alex".into()], &["AuraScribe".into(), "".into()]);
        assert_eq!(prompt.as_deref(), Some("Alex, AuraScribe"));
        assert!(build_initial_prompt(&[], &[]).is_none());
    }
}
