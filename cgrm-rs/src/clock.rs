//! Clock behind `latency_ms`.

#[cfg(not(target_arch = "wasm32"))]
pub use std::time::Instant;

/// WebAssembly has no clock and `std::time::Instant` panics there, so every latency reads as zero.
#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone, Copy)]
pub struct Instant;

#[cfg(target_arch = "wasm32")]
impl Instant {
    pub fn now() -> Self {
        Self
    }

    pub fn elapsed(&self) -> std::time::Duration {
        std::time::Duration::ZERO
    }
}
