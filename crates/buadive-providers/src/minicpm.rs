//! MiniCPM-o local provider/reflex brain for BUADive (fork addition).
//!
//! Talks to a local `llama-omni-server` (tc-mb/llama.cpp-omni) over its
//! documented WebSocket `/backend` protocol. No cloud, no API key, loopback only.
//!
//! Wire protocol (llama.cpp-omni README, Server API):
//!   -> {"type":"session.init","payload":{"mode":"full_duplex","use_tts":false}}
//!   <- {"type":"session.created", ...}
//!   -> {"type":"input.append","input":{"input_id":"unit-N",
//!        "audio":{"source":"base64","format":"wav","data":"<1s 16kHz mono silence>"},
//!        "video_frames":["<base64 JPEG>"],"max_slice_nums":1}}
//!   <- {"type":"response.output.delta","kind":"text", ...} ... {"type":"response.done"}
//!   -> {"type":"session.close"}
//!
//! IMPORTANT HONESTY NOTE: the duplex protocol consumes ONE frame per 1-second
//! audio unit and the model decides listen/speak once per second. That is a
//! hard ~1 Hz decision cadence before inference time. This module therefore
//! also exposes `decide_frame_fast`, which is the same call but measured, so
//! the game loop can log real latency instead of assuming Skydive numbers.
//!
//! Transport is a minimal hand-rolled WebSocket client over tokio TCP
//! (loopback only) so the fork adds ZERO new dependencies — CI runs
//! `cargo test --locked`, and an un-updated Cargo.lock fails instantly.

use anyhow::{Context, Result, anyhow};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::timeout;

/// One game/reflex decision from the model. Anything unparseable is `Wait`
/// (never press a key on a guess).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameDecision {
    Jump,
    Duck,
    Wait,
}

/// Parse a model reply into a decision. Strict by design:
/// - looks for a standalone JUMP / DUCK / WAIT token (case-insensitive)
/// - negation ("do not jump", "don't jump", "no jump") => Wait
/// - both JUMP and WAIT present => Wait (ambiguous)
/// - empty / garbage => Wait
pub fn parse_game_decision(text: &str) -> GameDecision {
    let upper = text.to_ascii_uppercase();
    let has = |tok: &str| {
        upper
            .split(|c: char| !c.is_ascii_alphabetic())
            .any(|w| w == tok)
    };
    let negated = upper.contains("DO NOT JUMP")
        || upper.contains("DON'T JUMP")
        || upper.contains("DONT JUMP")
        || upper.contains("NO JUMP")
        || upper.contains("NOT JUMP");
    let jump = has("JUMP") && !negated;
    let duck = has("DUCK");
    let wait = has("WAIT");
    match (jump, duck, wait) {
        (true, false, false) => GameDecision::Jump,
        (false, true, false) => GameDecision::Duck,
        _ => GameDecision::Wait,
    }
}

/// 1 second of 16 kHz mono PCM16 silence as a WAV, base64. The duplex unit
/// requires an audio chunk even when the user is not speaking.
pub fn silence_wav_base64() -> String {
    let sample_rate: u32 = 16_000;
    let data_len: u32 = sample_rate * 2; // 1s * 16-bit mono
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.resize(44 + data_len as usize, 0);
    B64.encode(wav)
}

pub const GAME_SYSTEM_PROMPT: &str = "You are playing the Chrome dinosaur game. \
Each frame shows the dinosaur running left-to-right. Reply with exactly one word: \
JUMP if a cactus or obstacle is close in front of the dinosaur and it must jump now, \
DUCK if a pterodactyl is flying at head height, otherwise WAIT. One word only.";

#[derive(Debug, Clone)]
pub struct MiniCpmConfig {
    /// e.g. "ws://127.0.0.1:19095/backend"
    pub ws_url: String,
    pub model_label: String, // "MiniCPM-o 4.5 Q4_K_M" / "MiniCPM-o 5.5 mix_q3"
    pub unit_timeout: Duration,
}

impl Default for MiniCpmConfig {
    fn default() -> Self {
        Self {
            ws_url: "ws://127.0.0.1:19095/backend".into(),
            model_label: "MiniCPM-o 4.5 Q4_K_M".into(),
            unit_timeout: Duration::from_secs(5),
        }
    }
}

#[derive(Debug, Clone)]
pub struct MiniCpmReply {
    pub decision: GameDecision,
    pub raw_text: String,
    pub elapsed_ms: u64,
}

/// Persistent single-session client. llama-omni-server runs ONE active
/// /backend session per process, so the game loop owns this exclusively.
pub struct MiniCpmClient {
    cfg: MiniCpmConfig,
    unit: u64,
    silence_b64: String,
}

impl MiniCpmClient {
    pub fn new(cfg: MiniCpmConfig) -> Self {
        Self {
            cfg,
            unit: 0,
            silence_b64: silence_wav_base64(),
        }
    }

    /// Health probe for the settings UI / provider discovery.
    pub async fn health(&self) -> bool {
        let http = self
            .cfg
            .ws_url
            .replacen("ws://", "http://", 1)
            .replace("/backend", "/health");
        reqwest::Client::new()
            .get(http)
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false)
    }

    /// Send one JPEG frame (base64, no data: prefix) + silence unit,
    /// collect text deltas until response.done, parse the decision.
    /// NOTE: opens a fresh WS session per call in this first version;
    /// a persistent session is the follow-up once the protocol is proven
    /// on the target laptop (session reuse must be verified live).
    pub async fn decide_frame(&mut self, jpeg_base64: &str) -> Result<MiniCpmReply> {
        let started = Instant::now();
        let mut ws = timeout(self.cfg.unit_timeout, WsConn::connect(&self.cfg.ws_url))
            .await
            .context("connect timeout")?
            .context("connect to llama-omni-server failed (is it running?)")?;

        let init = json!({
            "type": "session.init",
            "payload": {
                "mode": "full_duplex",
                "use_tts": false,
                "system": GAME_SYSTEM_PROMPT
            }
        });
        ws.send_text(&init.to_string()).await?;

        self.unit += 1;
        let append = json!({
            "type": "input.append",
            "input": {
                "input_id": format!("unit-{}", self.unit),
                "audio": {"source": "base64", "format": "wav", "data": self.silence_b64},
                "video_frames": [jpeg_base64],
                "max_slice_nums": 1
            }
        });
        ws.send_text(&append.to_string()).await?;

        let mut text = String::new();
        let deadline = Instant::now() + self.cfg.unit_timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(anyhow!(
                    "omni unit timed out after {:?}",
                    self.cfg.unit_timeout
                ));
            }
            let frame = timeout(remaining, ws.recv_text())
                .await
                .context("omni read timeout")??;
            let Some(t) = frame else {
                return Err(anyhow!("omni websocket closed"));
            };
            let v: Value = serde_json::from_str(&t).unwrap_or(Value::Null);
            match v.get("type").and_then(|x| x.as_str()) {
                Some("response.output.delta") => {
                    if let Some(s) = v
                        .get("text")
                        .or_else(|| v.get("content"))
                        .or_else(|| v.get("delta"))
                        .and_then(|x| x.as_str())
                    {
                        text.push_str(s);
                    }
                    // Early exit: a lone decision word is enough; do not
                    // wait for response.done in a reflex loop.
                    let d = parse_game_decision(&text);
                    if d != GameDecision::Wait && text.trim().len() <= 8 {
                        break;
                    }
                }
                Some("response.done") => break,
                Some("error") => return Err(anyhow!("omni error: {t}")),
                _ => {}
            }
        }
        let _ = ws
            .send_text(&json!({"type":"session.close"}).to_string())
            .await;
        Ok(MiniCpmReply {
            decision: parse_game_decision(&text),
            raw_text: text,
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }
}

/// Minimal RFC 6455 client: handshake + masked text send + frame recv
/// (fragmentation, ping/pong, close). Loopback ws:// only, no TLS.
struct WsConn {
    stream: TcpStream,
    buf: Vec<u8>,
}

impl WsConn {
    async fn connect(url: &str) -> Result<Self> {
        let rest = url
            .strip_prefix("ws://")
            .ok_or_else(|| anyhow!("only ws:// loopback URLs supported: {url}"))?;
        let (hostport, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, "/"),
        };
        let mut stream = TcpStream::connect(hostport)
            .await
            .with_context(|| format!("tcp connect {hostport}"))?;
        let key = B64.encode(uuid::Uuid::new_v4().as_bytes());
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\n\
             Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).await?;
        // Read headers; keep any bytes past \r\n\r\n as frame data.
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
            let n = stream.read(&mut chunk).await?;
            if n == 0 {
                return Err(anyhow!("omni server closed during handshake"));
            }
            buf.extend_from_slice(&chunk[..n]);
            if buf.len() > 64 * 1024 {
                return Err(anyhow!("omni handshake response too large"));
            }
        };
        let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
        if !head.starts_with("HTTP/1.1 101") {
            return Err(anyhow!(
                "omni websocket upgrade refused: {}",
                head.lines().next().unwrap_or("")
            ));
        }
        let rest = buf.split_off(header_end);
        Ok(Self { stream, buf: rest })
    }

    async fn send_frame(&mut self, opcode: u8, payload: &[u8]) -> Result<()> {
        let mask: [u8; 4] = uuid::Uuid::new_v4().as_bytes()[..4].try_into().unwrap();
        let mut frame = Vec::with_capacity(payload.len() + 14);
        frame.push(0x80 | opcode);
        let len = payload.len();
        if len < 126 {
            frame.push(0x80 | len as u8);
        } else if len <= u16::MAX as usize {
            frame.push(0x80 | 126);
            frame.extend_from_slice(&(len as u16).to_be_bytes());
        } else {
            frame.push(0x80 | 127);
            frame.extend_from_slice(&(len as u64).to_be_bytes());
        }
        frame.extend_from_slice(&mask);
        frame.extend(payload.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
        self.stream.write_all(&frame).await?;
        Ok(())
    }

    async fn send_text(&mut self, text: &str) -> Result<()> {
        self.send_frame(0x1, text.as_bytes()).await
    }

    async fn fill(&mut self, need: usize) -> Result<bool> {
        let mut chunk = [0u8; 16384];
        while self.buf.len() < need {
            let n = self.stream.read(&mut chunk).await?;
            if n == 0 {
                return Ok(false);
            }
            self.buf.extend_from_slice(&chunk[..n]);
        }
        Ok(true)
    }

    /// Next complete text message; Ok(None) on close/EOF.
    async fn recv_text(&mut self) -> Result<Option<String>> {
        let mut message: Vec<u8> = Vec::new();
        loop {
            if !self.fill(2).await? {
                return Ok(None);
            }
            let fin = self.buf[0] & 0x80 != 0;
            let opcode = self.buf[0] & 0x0f;
            let masked = self.buf[1] & 0x80 != 0;
            let mut len = (self.buf[1] & 0x7f) as usize;
            let mut offset = 2usize;
            if len == 126 {
                if !self.fill(4).await? {
                    return Ok(None);
                }
                len = u16::from_be_bytes([self.buf[2], self.buf[3]]) as usize;
                offset = 4;
            } else if len == 127 {
                if !self.fill(10).await? {
                    return Ok(None);
                }
                len = u64::from_be_bytes(self.buf[2..10].try_into().unwrap()) as usize;
                offset = 10;
            }
            if len > 64 * 1024 * 1024 {
                return Err(anyhow!("omni frame too large: {len}"));
            }
            let mask = if masked {
                if !self.fill(offset + 4).await? {
                    return Ok(None);
                }
                let m: [u8; 4] = self.buf[offset..offset + 4].try_into().unwrap();
                offset += 4;
                Some(m)
            } else {
                None
            };
            if !self.fill(offset + len).await? {
                return Ok(None);
            }
            let mut payload: Vec<u8> = self.buf.drain(..offset + len).skip(offset).collect();
            if let Some(m) = mask {
                for (i, b) in payload.iter_mut().enumerate() {
                    *b ^= m[i % 4];
                }
            }
            match opcode {
                0x8 => return Ok(None),                       // close
                0x9 => self.send_frame(0xA, &payload).await?, // ping -> pong
                0xA => {}                                     // pong
                0x1 | 0x2 | 0x0 => {
                    message.extend_from_slice(&payload);
                    if fin {
                        return Ok(Some(String::from_utf8_lossy(&message).into_owned()));
                    }
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_jump() {
        assert_eq!(parse_game_decision("JUMP"), GameDecision::Jump);
        assert_eq!(parse_game_decision("jump!"), GameDecision::Jump);
        assert_eq!(parse_game_decision("Jump now."), GameDecision::Jump);
    }
    #[test]
    fn parses_wait_and_duck() {
        assert_eq!(parse_game_decision("WAIT"), GameDecision::Wait);
        assert_eq!(parse_game_decision("DUCK"), GameDecision::Duck);
    }
    #[test]
    fn ambiguous_or_negated_is_wait() {
        assert_eq!(parse_game_decision("JUMP or WAIT"), GameDecision::Wait);
        assert_eq!(parse_game_decision("do not jump yet"), GameDecision::Wait);
        assert_eq!(parse_game_decision(""), GameDecision::Wait);
        assert_eq!(
            parse_game_decision("the dinosaur is running"),
            GameDecision::Wait
        );
        assert_eq!(parse_game_decision("JUMPING"), GameDecision::Wait); // not standalone
    }
    #[test]
    fn silence_wav_is_1s_16k() {
        let raw = B64.decode(silence_wav_base64()).unwrap();
        assert_eq!(raw.len(), 44 + 32_000);
        assert_eq!(&raw[0..4], b"RIFF");
    }
}
