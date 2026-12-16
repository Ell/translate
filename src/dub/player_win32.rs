//! PCM playback on Windows. Not there yet: dubbing can't be switched on
//! (dub::supported), and `spawn` fails if reached anyway. Same API as
//! player.rs.

use anyhow::{Result, bail};

pub const SAMPLE_RATE: u32 = 24_000;

pub struct Player;

impl Player {
    pub fn spawn(_gain: f32, _target: Option<&str>) -> Result<Self> {
        bail!(super::UNSUPPORTED)
    }

    pub fn write(&mut self, _bytes: &[u8]) {}

    pub fn finish(&mut self) {}

    pub fn done(&mut self) -> bool {
        true
    }

    pub fn kill(&mut self) {}
}
