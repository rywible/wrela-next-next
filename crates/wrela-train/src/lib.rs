//! Pure-Rust training library (`wrela-train`) for Milestones 3 & 4.
//!
//! Implements:
//!   - Clean FP32 recurrent baseline (matched capacity & seeds)
//!   - Custom `W(F4)` (`0.6875 b/e`) / Ternary (`1.585 b/e`) + weight-tied recurrent thinking ticks
//!     + bounded `VecSD` + adaptive compute ticks + Copy-on-Write online fast weights
//!   - Frozen integer-only `.Wrela` policy exporter with bit-exact Q16 verification
//!   - Full Stage 1, Stage 2-3, and Stage 4 causal ablation benchmark suite.

pub mod accel_gemm;
pub mod benchmarks;
pub mod closed_loop_bench;
pub mod conv_encoder;
pub mod embodied_bench;
pub mod export_wrela;
pub mod llvm_bench;
pub mod milestone10_bench;
pub mod milestone11_bench;
pub mod milestone12_bench;
pub mod milestone9_bench;
pub mod models;
pub mod moe_net;
pub mod phase2_scale_bench;
pub mod phase2b_grpo_bench;
pub mod phase3a_wrelaverse_bench;
pub mod phase3b_coevolution_bench;
pub mod phase3c_colab_bridge;
pub mod quant;
pub mod remediated_suite;
pub mod risk_bench;
pub mod scaling_bench;
pub mod sensory_a_bench;
pub mod sensory_b_bench;
pub mod stats;
pub mod storyboard;
pub mod structural_bench;
pub mod unified_net;
pub mod wrela_synth;
