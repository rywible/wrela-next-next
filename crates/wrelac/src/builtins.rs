//! Single Source of Truth for Wrela Builtin Metadata (`wrelac/src/builtins.rs`).
//!
//! Centralizes builtin purity/memory-effect classification, exact argument arities,
//! and constant SIMD lane bounds so `opt.rs`, `imp.rs`, and `lower.rs` never duplicate
//! lists or panic on malformed builtin calls.

use crate::ast::Expr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinEffect {
    /// Total, side-effect-free, never reads or writes linear memory, never traps.
    Pure,
    /// Reads linear memory (may trap on out-of-bounds address, does not mutate memory).
    Load,
    /// Writes linear memory (may trap on out-of-bounds address, mutates memory).
    Store,
    /// Always traps (`trap()`).
    Trap,
}

#[derive(Debug, Clone, Copy)]
pub struct BuiltinSpec {
    pub name: &'static str,
    pub arity: usize,
    pub effect: BuiltinEffect,
    /// Optional `(arg_index, max_exclusive_lane)` for constant SIMD lane checks.
    pub lane_check: Option<(usize, u8)>,
}

const fn pure(name: &'static str, arity: usize) -> BuiltinSpec {
    BuiltinSpec { name, arity, effect: BuiltinEffect::Pure, lane_check: None }
}

const fn pure_lane(name: &'static str, arity: usize, lane_arg: usize, max_lane: u8) -> BuiltinSpec {
    BuiltinSpec {
        name,
        arity,
        effect: BuiltinEffect::Pure,
        lane_check: Some((lane_arg, max_lane)),
    }
}

const fn load(name: &'static str) -> BuiltinSpec {
    BuiltinSpec { name, arity: 1, effect: BuiltinEffect::Load, lane_check: None }
}

const fn store(name: &'static str) -> BuiltinSpec {
    BuiltinSpec { name, arity: 2, effect: BuiltinEffect::Store, lane_check: None }
}

pub const BUILTINS: &[BuiltinSpec] = &[
    // Control / trap
    BuiltinSpec { name: "trap", arity: 0, effect: BuiltinEffect::Trap, lane_check: None },
    // Scalar integer conversions & bitwise / arithmetic
    pure("i32", 1),
    pure("i64", 1),
    pure("u64", 1),
    pure("clz", 1),
    pure("ctz", 1),
    pure("popcnt", 1),
    pure("abs", 1),
    pure("min", 2),
    pure("max", 2),
    pure("select", 3),
    pure("lt_u", 2),
    pure("le_u", 2),
    pure("gt_u", 2),
    pure("ge_u", 2),
    // Linear memory loads & stores
    load("load8u"),
    load("load16u"),
    load("load32"),
    load("load64"),
    load("v128_load"),
    load("v128_load32_splat"),
    load("v128_load64_splat"),
    store("store8"),
    store("store16"),
    store("store32"),
    store("store64"),
    store("v128_store"),
    // SIMD128 v128 bitops & constants
    pure("v128_const", 16),
    pure("lut16", 16),
    pure("v128_and", 2),
    pure("v128_andnot", 2),
    pure("v128_or", 2),
    pure("v128_xor", 2),
    pure("v128_not", 1),
    pure("v128_any_true", 1),
    pure("v128_select", 3),
    // SIMD128 i8x16
    pure("i8x16_splat", 1),
    pure("i8x16_swizzle", 2),
    pure("i8x16_add", 2),
    pure("i8x16_sub", 2),
    pure("i8x16_avgr_u", 2),
    pure("i8x16_min_s", 2),
    pure("i8x16_max_s", 2),
    pure("i8x16_shr_u", 2),
    pure("i8x16_bitmask", 1),
    pure_lane("i8x16_extract_s", 2, 1, 16),
    pure_lane("i8x16_extract_u", 2, 1, 16),
    pure_lane("i8x16_replace", 3, 1, 16),
    pure("i8x16_narrow_i16x8_u", 2),
    // SIMD128 i16x8
    pure("i16x8_splat", 1),
    pure("i16x8_add", 2),
    pure("i16x8_sub", 2),
    pure("i16x8_add_sat_s", 2),
    pure("i16x8_sub_sat_s", 2),
    pure("i16x8_min_s", 2),
    pure("i16x8_max_s", 2),
    pure("i16x8_shl", 2),
    pure("i16x8_shr_s", 2),
    pure("i16x8_shr_u", 2),
    pure_lane("i16x8_extract_s", 2, 1, 8),
    pure_lane("i16x8_extract_u", 2, 1, 8),
    pure_lane("i16x8_replace", 3, 1, 8),
    pure("i16x8_narrow_i32x4_s", 2),
    pure("i16x8_extend_lo_i8x16_s", 1),
    pure("i16x8_extend_hi_i8x16_s", 1),
    pure("i16x8_extend_lo_i8x16_u", 1),
    pure("i16x8_extend_hi_i8x16_u", 1),
    pure("i16x8_q15mulr_sat_s", 2),
    // SIMD128 i32x4 / u32x4
    pure("i32x4_splat", 1),
    pure("i32x4_make", 4),
    pure_lane("i32x4_extract", 2, 1, 4),
    pure_lane("i32x4_replace", 3, 1, 4),
    pure("i32x4_add", 2),
    pure("i32x4_sub", 2),
    pure("i32x4_mul", 2),
    pure("i32x4_shl", 2),
    pure("i32x4_shr_s", 2),
    pure("i32x4_shr_u", 2),
    pure("i32x4_min", 2),
    pure("i32x4_max", 2),
    pure("u32x4_max", 2),
    pure("i32x4_abs", 1),
    pure("i32x4_neg", 1),
    pure("i32x4_lt", 2),
    pure("i32x4_le", 2),
    pure("i32x4_gt", 2),
    pure("i32x4_bitmask", 1),
    pure("i32x4_pack64", 2),
    pure("u32x4_ext_lo_u16", 1),
    pure("u32x4_ext_hi_u16", 1),
    // SIMD128 i64x2
    pure("i64x2_splat", 1),
    pure("i64x2_make", 2),
    pure_lane("i64x2_extract", 2, 1, 2),
    pure("i64x2_extmul_lo", 2),
    pure("i64x2_extmul_hi", 2),
    pure("i64x2_add", 2),
    pure("i64x2_shr_s", 2),
    pure("i64x2_ge", 2),
];

pub fn lookup_builtin(nm: &str) -> Option<&'static BuiltinSpec> {
    BUILTINS.iter().find(|b| b.name == nm)
}

pub fn is_pure_builtin(nm: &str) -> bool {
    matches!(lookup_builtin(nm).map(|b| b.effect), Some(BuiltinEffect::Pure))
}

pub fn is_load_builtin(nm: &str) -> bool {
    matches!(lookup_builtin(nm).map(|b| b.effect), Some(BuiltinEffect::Load))
}

pub fn is_store_builtin(nm: &str) -> bool {
    matches!(lookup_builtin(nm).map(|b| b.effect), Some(BuiltinEffect::Store))
}

/// Validates builtin argument count and constant SIMD lane bounds before codegen,
/// returning a clean compile error instead of panicking on out-of-range indices.
pub fn validate_builtin_call(nm: &str, args: &[Expr]) -> Result<(), String> {
    let Some(spec) = lookup_builtin(nm) else {
        return Ok(());
    };
    if args.len() != spec.arity {
        return Err(format!(
            "builtin '{}' expects {} argument(s), got {}",
            nm,
            spec.arity,
            args.len()
        ));
    }
    if let Some((lane_arg, max_lane)) = spec.lane_check {
        match args[lane_arg] {
            Expr::Int(lane) if lane >= 0 && lane < max_lane as i64 => {}
            Expr::Int(lane) => {
                return Err(format!(
                    "builtin '{}' lane index {} out of range 0..{}",
                    nm,
                    lane,
                    max_lane - 1
                ));
            }
            _ => {
                return Err(format!(
                    "builtin '{}' lane argument must be a compile-time integer constant in 0..{}",
                    nm,
                    max_lane - 1
                ));
            }
        }
    }
    Ok(())
}
