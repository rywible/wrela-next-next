//! Pure-Rust training library (`wrela-train`) for Milestone 3+.
//!
//! Will implement both:
//!   1. Clean FP32 recurrent baseline (identical parameter budget & seeds)
//!   2. Quantized `W(F4)` / ternary + weight-tied recurrent thinking ticks +
//!      bounded `VecSD` + adaptive compute ticks + Copy-on-Write fast weights.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    pub seed: u64,
    pub hidden_dim: usize,
    pub max_ticks: usize,
    pub learning_rate: f32,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            hidden_dim: 128,
            max_ticks: 8,
            learning_rate: 1e-3,
        }
    }
}
