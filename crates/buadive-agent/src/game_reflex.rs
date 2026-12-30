//! Fast local game reflex loop (fork addition): BUADive capture + input,
//! MiniCPM-o (local llama-omni-server) as the brain. Bypasses the cloud
//! provider turn entirely — no Gemini/Codex screenshot round-trip.
//!
//! Loop: capture foreground window -> JPEG base64 (existing
//! buadive_cursor::screenshot::capture_screenshot) -> MiniCpmClient::decide_frame
//! -> JUMP = send_hotkey("space"), DUCK = hold "down" briefly, WAIT = nothing.
//! Logs every decision latency + survival time so the verdict is measured.
//!
//! Safety: hard max duration, caller-provided stop flag (wire to BUADive's
//! existing Stop/Esc), only acts while the game window stays foreground
//! (checked by caller snapshot), never presses on unparseable replies
//! (parser defaults to Wait).

use anyhow::Result;
use buadive_providers::minicpm::{GameDecision, MiniCpmClient, MiniCpmConfig};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct GameReflexStats {
    pub decisions: u64,
    pub jumps: u64,
    pub ducks: u64,
    pub waits: u64,
    pub errors: u64,
    pub mean_latency_ms: f64,
    pub p95_latency_ms: u64,
    pub survival_secs: f64,
}

pub async fn run_game_reflex(
    cfg: MiniCpmConfig,
    stop: Arc<AtomicBool>,
    max_duration: Duration,
    mut capture_jpeg_base64: impl FnMut() -> Result<String>,
    mut press_key: impl FnMut(&str) -> Result<()>,
) -> Result<GameReflexStats> {
    let mut client = MiniCpmClient::new(cfg);
    let started = Instant::now();
    let mut latencies: Vec<u64> = Vec::new();
    let (mut jumps, mut ducks, mut waits, mut errors) = (0u64, 0u64, 0u64, 0u64);

    while !stop.load(Ordering::Relaxed) && started.elapsed() < max_duration {
        let frame = match capture_jpeg_base64() {
            Ok(f) => f,
            Err(_) => {
                errors += 1;
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        };
        match client.decide_frame(&frame).await {
            Ok(reply) => {
                latencies.push(reply.elapsed_ms);
                match reply.decision {
                    GameDecision::Jump => {
                        jumps += 1;
                        let _ = press_key("space");
                    }
                    GameDecision::Duck => {
                        ducks += 1;
                        let _ = press_key("down");
                    }
                    GameDecision::Wait => waits += 1,
                }
                tracing::info!(
                    "game_reflex decision={:?} latency_ms={} raw={:?}",
                    reply.decision,
                    reply.elapsed_ms,
                    reply.raw_text
                );
            }
            Err(e) => {
                errors += 1;
                tracing::warn!("game_reflex omni error: {e:#}");
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
        }
        // No artificial pacing: the omni 1s unit is already the bottleneck.
        // If a future turn-based/fast path lands, pace here to ~10 Hz max.
    }

    latencies.sort_unstable();
    let mean = if latencies.is_empty() {
        0.0
    } else {
        latencies.iter().sum::<u64>() as f64 / latencies.len() as f64
    };
    let p95 = latencies
        .get((latencies.len() as f64 * 0.95) as usize)
        .copied()
        .unwrap_or(0);
    Ok(GameReflexStats {
        decisions: latencies.len() as u64,
        jumps,
        ducks,
        waits,
        errors,
        mean_latency_ms: mean,
        p95_latency_ms: p95,
        survival_secs: started.elapsed().as_secs_f64(),
    })
}

// Wiring sketch (harness.rs): when the user command matches a canvas/game
// task and MiniCPM is enabled in settings, call run_game_reflex with:
//   capture: buadive_cursor::screenshot::capture_screenshot(
//       ScreenResolution::.., ScreenshotScope::ForegroundWindow, &[])
//       .map(|s| s.base64_data)
//   press:   buadive_cursor::input::send_hotkey
//   stop:    the harness's existing cancellation flag (Esc / Stop button)
// Exact ScreenResolution/ScreenshotScope variant names must be matched to
// crates/buadive-cursor/src/screenshot.rs at integration time.
