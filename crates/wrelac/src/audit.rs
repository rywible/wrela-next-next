//! Pure-Rust WebAssembly binary opcode & section auditor.
//!
//! Decodes raw WebAssembly binaries (type, import, global, export, start, element,
//! code, and data sections; core, `0xFC`, and `0xFD` SIMD128 opcodes) fail-closed and
//! verifies the strict deterministic integer-only contract:
//!   - 0 IEEE-754 floating-point instructions, types (`f32`/`f64`), or constant initializers
//!   - 0 hardware division/remainder instructions
//!   - 0 non-deterministic relaxed-SIMD instructions (FP or integer)
//!   - 0 external imports

use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct AuditReport {
    pub binary_bytes: usize,
    pub n_funcs: usize,
    pub total_insns: usize,
    pub distinct_opcodes: usize,
    pub imports: Vec<String>,
    pub exports: Vec<String>,
    pub forbidden_fp: usize,
    pub forbidden_div: usize,
    pub forbidden_nondet: usize,
    pub forbidden_ops: BTreeMap<String, usize>,
    pub op_counts: BTreeMap<String, usize>,
}

impl AuditReport {
    pub fn is_compliant(&self) -> bool {
        self.forbidden_fp == 0
            && self.forbidden_div == 0
            && self.forbidden_nondet == 0
            && self.imports.is_empty()
    }
}

struct Reader<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn new(d: &'a [u8]) -> Self {
        Self { d, p: 0 }
    }

    fn u8(&mut self) -> Result<u8, String> {
        if self.p >= self.d.len() {
            return Err("unexpected EOF while decoding WASM".into());
        }
        let v = self.d[self.p];
        self.p += 1;
        Ok(v)
    }

    fn skip(&mut self, n: usize) -> Result<(), String> {
        let end = self
            .p
            .checked_add(n)
            .ok_or_else(|| "integer overflow skipping WASM bytes".to_string())?;
        if end > self.d.len() {
            return Err("unexpected EOF while skipping bytes".into());
        }
        self.p = end;
        Ok(())
    }

    /// Fail-closed unsigned LEB128 u32 decoder (zero shift-overflow panics!).
    fn u32(&mut self) -> Result<u32, String> {
        let mut res: u32 = 0;
        let mut shift: u32 = 0;
        for byte_idx in 0..5 {
            let b = self.u8()?;
            if byte_idx == 4 {
                if (b & 0x80) != 0 || (b & 0xF0) != 0 {
                    return Err("malformed LEB128 u32 (overflow)".into());
                }
            }
            res |= ((b & 0x7F) as u32) << shift;
            if (b & 0x80) == 0 {
                return Ok(res);
            }
            shift += 7;
        }
        Err("malformed LEB128 u32 (too many bytes)".into())
    }

    /// Fail-closed signed LEB128 decoder (max 10 bytes for s64).
    fn skip_sleb(&mut self, max_bytes: usize) -> Result<(), String> {
        for _ in 0..max_bytes {
            let b = self.u8()?;
            if (b & 0x80) == 0 {
                return Ok(());
            }
        }
        Err("malformed signed LEB128 (too many bytes)".into())
    }

    fn str_bytes(&mut self) -> Result<String, String> {
        let n = self.u32()? as usize;
        let end = self
            .p
            .checked_add(n)
            .ok_or_else(|| "WASM string length overflow".to_string())?;
        if end > self.d.len() {
            return Err("unexpected EOF reading WASM string".into());
        }
        let s = String::from_utf8_lossy(&self.d[self.p..end]).to_string();
        self.p = end;
        Ok(s)
    }
}

fn check_valtype(
    vt: u8,
    ctx: &str,
    forbidden_fp: &mut usize,
    forbidden_ops: &mut BTreeMap<String, usize>,
) -> Result<(), String> {
    match vt {
        0x7F | 0x7E | 0x7B | 0x70 | 0x6F => Ok(()), // i32, i64, v128, funcref, externref
        0x7D => {
            *forbidden_fp += 1;
            *forbidden_ops.entry(format!("{ctx}.f32")).or_insert(0) += 1;
            Ok(())
        }
        0x7C => {
            *forbidden_fp += 1;
            *forbidden_ops.entry(format!("{ctx}.f64")).or_insert(0) += 1;
            Ok(())
        }
        _ => Err(format!("unknown WASM valtype 0x{vt:02X} in {ctx}")),
    }
}

fn is_simd_fp(sub: u32) -> bool {
    matches!(
        sub,
        19 | 20
            | 31..=34
            | 65..=76
            | 94 | 95
            | 103..=106
            | 116 | 117
            | 122
            | 148
            | 224..=255
            | 257..=264
            | 269..=272
    )
}

/// All WASM relaxed-SIMD instructions (`0xFD 0x100..=0x114`) are hardware-dependent
/// (implementation-defined on NaNs, rounding, lane-select masks, saturating dots) and
/// must be rejected for strict cross-CPU determinism.
fn is_relaxed_simd(sub: u32) -> bool {
    sub >= 256
}

fn is_simd_memarg(sub: u32) -> bool {
    matches!(sub, 0..=11 | 92 | 93)
}

fn is_simd_memarg_lane(sub: u32) -> bool {
    matches!(sub, 84..=91)
}

fn is_simd_lane(sub: u32) -> bool {
    matches!(sub, 21..=34)
}

fn simd_name(sub: u32) -> String {
    match sub {
        0 => "v128.load".into(),
        7 => "v128.load32_splat".into(),
        8 => "v128.load64_splat".into(),
        11 => "v128.store".into(),
        12 => "v128.const".into(),
        13 => "i8x16.shuffle".into(),
        14 => "i8x16.swizzle".into(),
        15 => "i8x16.splat".into(),
        16 => "i16x8.splat".into(),
        17 => "i32x4.splat".into(),
        18 => "i64x2.splat".into(),
        21 => "i8x16.extract_lane_s".into(),
        22 => "i8x16.extract_lane_u".into(),
        23 => "i8x16.replace_lane".into(),
        24 => "i16x8.extract_lane_s".into(),
        25 => "i16x8.extract_lane_u".into(),
        26 => "i16x8.replace_lane".into(),
        27 => "i32x4.extract_lane".into(),
        28 => "i32x4.replace_lane".into(),
        29 => "i64x2.extract_lane".into(),
        30 => "i64x2.replace_lane".into(),
        77 => "v128.not".into(),
        78 => "v128.and".into(),
        79 => "v128.andnot".into(),
        80 => "v128.or".into(),
        81 => "v128.xor".into(),
        82 => "v128.bitselect".into(),
        83 => "v128.any_true".into(),
        123 => "i8x16.avgr_u".into(),
        130 => "i16x8.q15mulr_sat_s".into(),
        142 => "i16x8.add".into(),
        143 => "i16x8.add_sat_s".into(),
        145 => "i16x8.sub".into(),
        146 => "i16x8.sub_sat_s".into(),
        174 => "i32x4.add".into(),
        177 => "i32x4.sub".into(),
        181 => "i32x4.mul".into(),
        206 => "i64x2.add".into(),
        220 => "i64x2.extmul_low_i32x4_s".into(),
        221 => "i64x2.extmul_high_i32x4_s".into(),
        256 => "i8x16.relaxed_swizzle".into(),
        265 => "i8x16.relaxed_laneselect".into(),
        266 => "i16x8.relaxed_laneselect".into(),
        267 => "i32x4.relaxed_laneselect".into(),
        268 => "i64x2.relaxed_laneselect".into(),
        273 => "i16x8.relaxed_q15mulr_s".into(),
        274 => "i16x8.relaxed_dot_i8x16_i7x16_s".into(),
        275 => "i32x4.relaxed_dot_i8x16_i7x16_add_s".into(),
        _ if sub >= 256 => format!("relaxed_simd_{sub}"),
        _ => format!("simd_{sub}"),
    }
}

fn core_op_info(op: u8) -> (&'static str, &'static str, &'static str) {
    // returns (name, imm_kind, category)
    match op {
        0x00 => ("unreachable", "none", "ctrl"),
        0x01 => ("nop", "none", "ctrl"),
        0x02 => ("block", "blocktype", "ctrl"),
        0x03 => ("loop", "blocktype", "ctrl"),
        0x04 => ("if", "blocktype", "ctrl"),
        0x05 => ("else", "none", "ctrl"),
        0x0B => ("end", "none", "ctrl"),
        0x0C => ("br", "u32", "ctrl"),
        0x0D => ("br_if", "u32", "ctrl"),
        0x0E => ("br_table", "br_table", "ctrl"),
        0x0F => ("return", "none", "ctrl"),
        0x10 => ("call", "u32", "ctrl"),
        0x11 => ("call_indirect", "u32_u32", "ctrl"),
        0x1A => ("drop", "none", "param"),
        0x1B => ("select", "none", "int"),
        0x1C => ("select_t", "vec_valtype", "int"),
        0x20 => ("local.get", "u32", "var"),
        0x21 => ("local.set", "u32", "var"),
        0x22 => ("local.tee", "u32", "var"),
        0x23 => ("global.get", "u32", "var"),
        0x24 => ("global.set", "u32", "var"),
        0x25 => ("table.get", "u32", "var"),
        0x26 => ("table.set", "u32", "var"),
        0x28 => ("i32.load", "memarg", "mem"),
        0x29 => ("i64.load", "memarg", "mem"),
        0x2A => ("f32.load", "memarg", "FORBIDDEN_FP"),
        0x2B => ("f64.load", "memarg", "FORBIDDEN_FP"),
        0x2C => ("i32.load8_s", "memarg", "mem"),
        0x2D => ("i32.load8_u", "memarg", "mem"),
        0x2E => ("i32.load16_s", "memarg", "mem"),
        0x2F => ("i32.load16_u", "memarg", "mem"),
        0x30 => ("i64.load8_s", "memarg", "mem"),
        0x31 => ("i64.load8_u", "memarg", "mem"),
        0x32 => ("i64.load16_s", "memarg", "mem"),
        0x33 => ("i64.load16_u", "memarg", "mem"),
        0x34 => ("i64.load32_s", "memarg", "mem"),
        0x35 => ("i64.load32_u", "memarg", "mem"),
        0x36 => ("i32.store", "memarg", "mem"),
        0x37 => ("i64.store", "memarg", "mem"),
        0x38 => ("f32.store", "memarg", "FORBIDDEN_FP"),
        0x39 => ("f64.store", "memarg", "FORBIDDEN_FP"),
        0x3A => ("i32.store8", "memarg", "mem"),
        0x3B => ("i32.store16", "memarg", "mem"),
        0x3C => ("i64.store8", "memarg", "mem"),
        0x3D => ("i64.store16", "memarg", "mem"),
        0x3E => ("i64.store32", "memarg", "mem"),
        0x3F => ("memory.size", "u32", "mem"),
        0x40 => ("memory.grow", "u32", "mem"),
        0x41 => ("i32.const", "s32", "const"),
        0x42 => ("i64.const", "s64", "const"),
        0x43 => ("f32.const", "f32", "FORBIDDEN_FP"),
        0x44 => ("f64.const", "f64", "FORBIDDEN_FP"),
        0x45 => ("i32.eqz", "none", "int"),
        0x46 => ("i32.eq", "none", "int"),
        0x47 => ("i32.ne", "none", "int"),
        0x48 => ("i32.lt_s", "none", "int"),
        0x49 => ("i32.lt_u", "none", "int"),
        0x4A => ("i32.gt_s", "none", "int"),
        0x4B => ("i32.gt_u", "none", "int"),
        0x4C => ("i32.le_s", "none", "int"),
        0x4D => ("i32.le_u", "none", "int"),
        0x4E => ("i32.ge_s", "none", "int"),
        0x4F => ("i32.ge_u", "none", "int"),
        0x50 => ("i64.eqz", "none", "int"),
        0x51 => ("i64.eq", "none", "int"),
        0x52 => ("i64.ne", "none", "int"),
        0x53 => ("i64.lt_s", "none", "int"),
        0x54 => ("i64.lt_u", "none", "int"),
        0x55 => ("i64.gt_s", "none", "int"),
        0x56 => ("i64.gt_u", "none", "int"),
        0x57 => ("i64.le_s", "none", "int"),
        0x58 => ("i64.le_u", "none", "int"),
        0x59 => ("i64.ge_s", "none", "int"),
        0x5A => ("i64.ge_u", "none", "int"),
        0x5B..=0x66 => ("fp.cmp", "none", "FORBIDDEN_FP"),
        0x67 => ("i32.clz", "none", "int"),
        0x68 => ("i32.ctz", "none", "int"),
        0x69 => ("i32.popcnt", "none", "int"),
        0x6A => ("i32.add", "none", "int"),
        0x6B => ("i32.sub", "none", "int"),
        0x6C => ("i32.mul", "none", "int"),
        0x6D => ("i32.div_s", "none", "FORBIDDEN_DIV"),
        0x6E => ("i32.div_u", "none", "FORBIDDEN_DIV"),
        0x6F => ("i32.rem_s", "none", "FORBIDDEN_DIV"),
        0x70 => ("i32.rem_u", "none", "FORBIDDEN_DIV"),
        0x71 => ("i32.and", "none", "int"),
        0x72 => ("i32.or", "none", "int"),
        0x73 => ("i32.xor", "none", "int"),
        0x74 => ("i32.shl", "none", "int"),
        0x75 => ("i32.shr_s", "none", "int"),
        0x76 => ("i32.shr_u", "none", "int"),
        0x77 => ("i32.rotl", "none", "int"),
        0x78 => ("i32.rotr", "none", "int"),
        0x79 => ("i64.clz", "none", "int"),
        0x7A => ("i64.ctz", "none", "int"),
        0x7B => ("i64.popcnt", "none", "int"),
        0x7C => ("i64.add", "none", "int"),
        0x7D => ("i64.sub", "none", "int"),
        0x7E => ("i64.mul", "none", "int"),
        0x7F => ("i64.div_s", "none", "FORBIDDEN_DIV"),
        0x80 => ("i64.div_u", "none", "FORBIDDEN_DIV"),
        0x81 => ("i64.rem_s", "none", "FORBIDDEN_DIV"),
        0x82 => ("i64.rem_u", "none", "FORBIDDEN_DIV"),
        0x83 => ("i64.and", "none", "int"),
        0x84 => ("i64.or", "none", "int"),
        0x85 => ("i64.xor", "none", "int"),
        0x86 => ("i64.shl", "none", "int"),
        0x87 => ("i64.shr_s", "none", "int"),
        0x88 => ("i64.shr_u", "none", "int"),
        0x89 => ("i64.rotl", "none", "int"),
        0x8A => ("i64.rotr", "none", "int"),
        0xA7 => ("i32.wrap_i64", "none", "int"),
        0xAC => ("i64.extend_i32_s", "none", "int"),
        0xAD => ("i64.extend_i32_u", "none", "int"),
        0xC0 => ("i32.extend8_s", "none", "int"),
        0xC1 => ("i32.extend16_s", "none", "int"),
        0xC2 => ("i64.extend8_s", "none", "int"),
        0xC3 => ("i64.extend16_s", "none", "int"),
        0xC4 => ("i64.extend32_s", "none", "int"),
        0xD0 => ("ref.null", "u8", "ctrl"),
        0xD1 => ("ref.is_null", "none", "ctrl"),
        0xD2 => ("ref.func", "u32", "ctrl"),
        0x8B..=0xBF => ("fp.op", "none", "FORBIDDEN_FP"),
        _ => ("unknown", "unknown", "unknown"),
    }
}

/// Scans a WASM instruction stream (either a function body up to `end_pos` or a constant
/// initializer expression terminated by `0x0B` at nesting depth 0).
fn scan_expr_stream(
    r: &mut Reader<'_>,
    limit_pos: usize,
    stop_at_end_op: bool,
    op_counts: &mut BTreeMap<String, usize>,
    forbidden_ops: &mut BTreeMap<String, usize>,
    forbidden_fp: &mut usize,
    forbidden_div: &mut usize,
    forbidden_nondet: &mut usize,
) -> Result<(), String> {
    let mut depth: usize = 0;
    while r.p < limit_pos {
        let op = r.u8()?;
        if op == 0xFD {
            let sub = r.u32()?;
            let nm = simd_name(sub);
            *op_counts.entry(nm.clone()).or_insert(0) += 1;
            if is_simd_fp(sub) {
                *forbidden_fp += 1;
                *forbidden_ops.entry(nm.clone()).or_insert(0) += 1;
            } else if is_relaxed_simd(sub) {
                *forbidden_nondet += 1;
                *forbidden_ops.entry(nm).or_insert(0) += 1;
            }
            if is_simd_memarg(sub) {
                r.u32()?;
                r.u32()?;
            } else if is_simd_memarg_lane(sub) {
                r.u32()?;
                r.u32()?;
                r.u8()?;
            } else if sub == 12 || sub == 13 {
                r.skip(16)?;
            } else if is_simd_lane(sub) {
                r.u8()?;
            }
        } else if op == 0xFC {
            let sub = r.u32()?;
            let nm = format!("fc_{sub}");
            *op_counts.entry(nm.clone()).or_insert(0) += 1;
            match sub {
                0..=7 => {
                    *forbidden_fp += 1;
                    *forbidden_ops.entry(nm).or_insert(0) += 1;
                }
                8 => {
                    // memory.init: data_idx (u32), mem_idx (u8)
                    r.u32()?;
                    r.u8()?;
                }
                9 => {
                    // data.drop: data_idx (u32)
                    r.u32()?;
                }
                10 => {
                    // memory.copy: dst_mem (u8), src_mem (u8)
                    r.u8()?;
                    r.u8()?;
                }
                11 => {
                    // memory.fill: mem_idx (u8)
                    r.u8()?;
                }
                12 | 14 => {
                    // table.init (elem_idx, table_idx) | table.copy (dst_table, src_table)
                    r.u32()?;
                    r.u32()?;
                }
                13 | 15 | 16 | 17 => {
                    // elem.drop | table.grow | table.size | table.fill
                    r.u32()?;
                }
                _ => {
                    return Err(format!("unknown 0xFC WASM sub-opcode {sub}"));
                }
            }
        } else {
            let (nm, imm, cat) = core_op_info(op);
            if imm == "unknown" {
                return Err(format!("unknown WASM opcode 0x{op:02X}"));
            }
            *op_counts.entry(nm.to_string()).or_insert(0) += 1;
            if cat == "FORBIDDEN_FP" {
                *forbidden_fp += 1;
                *forbidden_ops.entry(nm.to_string()).or_insert(0) += 1;
            } else if cat == "FORBIDDEN_DIV" {
                *forbidden_div += 1;
                *forbidden_ops.entry(nm.to_string()).or_insert(0) += 1;
            }
            match op {
                0x02 | 0x03 | 0x04 => depth += 1,
                0x0B => {
                    if stop_at_end_op && depth == 0 {
                        return Ok(());
                    }
                    depth = depth.saturating_sub(1);
                }
                _ => {}
            }
            match imm {
                "none" => {}
                "u8" => {
                    r.u8()?;
                }
                "blocktype" => {
                    let bt = r.u8()?;
                    if bt != 0x40 {
                        if matches!(bt, 0x7F | 0x7E | 0x7D | 0x7C | 0x7B | 0x70 | 0x6F) {
                            check_valtype(bt, "blocktype", forbidden_fp, forbidden_ops)?;
                        } else if (bt & 0x80) != 0 {
                            r.skip_sleb(5)?;
                        }
                    }
                }
                "u32" => {
                    r.u32()?;
                }
                "u32_u32" | "memarg" => {
                    r.u32()?;
                    r.u32()?;
                }
                "s32" => {
                    r.skip_sleb(5)?;
                }
                "s64" => {
                    r.skip_sleb(10)?;
                }
                "f32" => r.skip(4)?,
                "f64" => r.skip(8)?,
                "br_table" => {
                    let n = r.u32()?;
                    for _ in 0..=n {
                        r.u32()?;
                    }
                }
                "vec_valtype" => {
                    let n = r.u32()?;
                    for _ in 0..n {
                        let vt = r.u8()?;
                        check_valtype(vt, "select_t", forbidden_fp, forbidden_ops)?;
                    }
                }
                _ => {}
            }
        }
    }
    if stop_at_end_op {
        return Err("unterminated WASM constant expression (missing 0x0B end)".into());
    }
    Ok(())
}

pub fn audit_wasm(data: &[u8]) -> Result<AuditReport, String> {
    if data.len() < 8 || &data[0..4] != b"\x00asm" {
        return Err("not a valid WebAssembly binary (missing \\0asm magic)".into());
    }
    let mut r = Reader::new(data);
    r.skip(8)?;

    let mut imports = Vec::new();
    let mut exports = Vec::new();
    let mut op_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut forbidden_ops: BTreeMap<String, usize> = BTreeMap::new();
    let mut forbidden_fp = 0usize;
    let mut forbidden_div = 0usize;
    let mut forbidden_nondet = 0usize;
    let mut n_funcs = 0usize;

    while r.p < data.len() {
        let sec_id = r.u8()?;
        let sec_len = r.u32()? as usize;
        let sec_end = r
            .p
            .checked_add(sec_len)
            .ok_or_else(|| "WASM section length overflow".to_string())?;
        if sec_end > data.len() {
            return Err("section extends past EOF".into());
        }

        match sec_id {
            1 => {
                // Type section: verify ALL parameter & result value types (reject f32/f64!)
                let cnt = r.u32()?;
                for _ in 0..cnt {
                    let form = r.u8()?;
                    if form != 0x60 {
                        return Err(format!("unsupported type form 0x{form:02X} in type section"));
                    }
                    let np = r.u32()?;
                    for _ in 0..np {
                        let vt = r.u8()?;
                        check_valtype(vt, "param", &mut forbidden_fp, &mut forbidden_ops)?;
                    }
                    let nr = r.u32()?;
                    for _ in 0..nr {
                        let vt = r.u8()?;
                        check_valtype(vt, "result", &mut forbidden_fp, &mut forbidden_ops)?;
                    }
                }
            }
            2 => {
                // Import section
                let cnt = r.u32()?;
                for _ in 0..cnt {
                    let module = r.str_bytes()?;
                    let field = r.str_bytes()?;
                    imports.push(format!("{module}.{field}"));
                    let kind = r.u8()?;
                    match kind {
                        0 => {
                            r.u32()?;
                        }
                        1 => {
                            r.u8()?;
                            let lim = r.u8()?;
                            r.u32()?;
                            if lim != 0 {
                                r.u32()?;
                            }
                        }
                        2 => {
                            let lim = r.u8()?;
                            r.u32()?;
                            if lim != 0 {
                                r.u32()?;
                            }
                        }
                        3 => {
                            let vt = r.u8()?;
                            check_valtype(vt, "import_global", &mut forbidden_fp, &mut forbidden_ops)?;
                            r.u8()?;
                        }
                        _ => return Err(format!("unknown import kind {kind}")),
                    }
                }
            }
            6 => {
                // Global section: inspect valtype AND constant init expression (reject f32.const/f64.const!)
                let cnt = r.u32()?;
                for _ in 0..cnt {
                    let vt = r.u8()?;
                    check_valtype(vt, "global", &mut forbidden_fp, &mut forbidden_ops)?;
                    let _mutability = r.u8()?;
                    scan_expr_stream(
                        &mut r,
                        sec_end,
                        true,
                        &mut op_counts,
                        &mut forbidden_ops,
                        &mut forbidden_fp,
                        &mut forbidden_div,
                        &mut forbidden_nondet,
                    )?;
                }
            }
            7 => {
                // Export section
                let cnt = r.u32()?;
                for _ in 0..cnt {
                    let name = r.str_bytes()?;
                    let _kind = r.u8()?;
                    let _idx = r.u32()?;
                    exports.push(name);
                }
            }
            8 => {
                // Start section: validate start function index
                let _start_fn = r.u32()?;
            }
            9 => {
                // Element section: parse flags & scan any offset/init expressions!
                let cnt = r.u32()?;
                for _ in 0..cnt {
                    let flags = r.u32()?;
                    match flags {
                        0 => {
                            scan_expr_stream(
                                &mut r, sec_end, true, &mut op_counts, &mut forbidden_ops,
                                &mut forbidden_fp, &mut forbidden_div, &mut forbidden_nondet,
                            )?;
                            let n = r.u32()?;
                            for _ in 0..n { r.u32()?; }
                        }
                        1 | 3 => {
                            let _ek = r.u8()?;
                            let n = r.u32()?;
                            for _ in 0..n { r.u32()?; }
                        }
                        2 => {
                            let _tbl = r.u32()?;
                            scan_expr_stream(
                                &mut r, sec_end, true, &mut op_counts, &mut forbidden_ops,
                                &mut forbidden_fp, &mut forbidden_div, &mut forbidden_nondet,
                            )?;
                            let _ek = r.u8()?;
                            let n = r.u32()?;
                            for _ in 0..n { r.u32()?; }
                        }
                        4 => {
                            scan_expr_stream(
                                &mut r, sec_end, true, &mut op_counts, &mut forbidden_ops,
                                &mut forbidden_fp, &mut forbidden_div, &mut forbidden_nondet,
                            )?;
                            let n = r.u32()?;
                            for _ in 0..n {
                                scan_expr_stream(
                                    &mut r, sec_end, true, &mut op_counts, &mut forbidden_ops,
                                    &mut forbidden_fp, &mut forbidden_div, &mut forbidden_nondet,
                                )?;
                            }
                        }
                        5 | 7 => {
                            let _rt = r.u8()?;
                            let n = r.u32()?;
                            for _ in 0..n {
                                scan_expr_stream(
                                    &mut r, sec_end, true, &mut op_counts, &mut forbidden_ops,
                                    &mut forbidden_fp, &mut forbidden_div, &mut forbidden_nondet,
                                )?;
                            }
                        }
                        6 => {
                            let _tbl = r.u32()?;
                            scan_expr_stream(
                                &mut r, sec_end, true, &mut op_counts, &mut forbidden_ops,
                                &mut forbidden_fp, &mut forbidden_div, &mut forbidden_nondet,
                            )?;
                            let _rt = r.u8()?;
                            let n = r.u32()?;
                            for _ in 0..n {
                                scan_expr_stream(
                                    &mut r, sec_end, true, &mut op_counts, &mut forbidden_ops,
                                    &mut forbidden_fp, &mut forbidden_div, &mut forbidden_nondet,
                                )?;
                            }
                        }
                        _ => return Err(format!("unknown element segment flags {flags}")),
                    }
                }
            }
            10 => {
                // Code section: inspect all local value types and full instruction bodies
                let cnt = r.u32()? as usize;
                n_funcs = cnt;
                for _ in 0..cnt {
                    let body_len = r.u32()? as usize;
                    let body_end = r
                        .p
                        .checked_add(body_len)
                        .ok_or_else(|| "code body length overflow".to_string())?;
                    if body_end > sec_end {
                        return Err("code body extends past section end".into());
                    }
                    let local_decls = r.u32()?;
                    for _ in 0..local_decls {
                        let _n_locals = r.u32()?;
                        let vt = r.u8()?;
                        check_valtype(vt, "local", &mut forbidden_fp, &mut forbidden_ops)?;
                    }
                    scan_expr_stream(
                        &mut r,
                        body_end,
                        false,
                        &mut op_counts,
                        &mut forbidden_ops,
                        &mut forbidden_fp,
                        &mut forbidden_div,
                        &mut forbidden_nondet,
                    )?;
                    r.p = body_end;
                }
            }
            11 => {
                // Data section: scan active segment offset expressions!
                let cnt = r.u32()?;
                for _ in 0..cnt {
                    let flags = r.u32()?;
                    match flags {
                        0 => {
                            scan_expr_stream(
                                &mut r, sec_end, true, &mut op_counts, &mut forbidden_ops,
                                &mut forbidden_fp, &mut forbidden_div, &mut forbidden_nondet,
                            )?;
                            let len = r.u32()? as usize;
                            r.skip(len)?;
                        }
                        1 => {
                            let len = r.u32()? as usize;
                            r.skip(len)?;
                        }
                        2 => {
                            let _mem = r.u32()?;
                            scan_expr_stream(
                                &mut r, sec_end, true, &mut op_counts, &mut forbidden_ops,
                                &mut forbidden_fp, &mut forbidden_div, &mut forbidden_nondet,
                            )?;
                            let len = r.u32()? as usize;
                            r.skip(len)?;
                        }
                        _ => return Err(format!("unknown data segment flags {flags}")),
                    }
                }
            }
            _ => {}
        }
        r.p = sec_end;
    }

    let total_insns: usize = op_counts.values().sum();
    let distinct_opcodes = op_counts.len();

    Ok(AuditReport {
        binary_bytes: data.len(),
        n_funcs,
        total_insns,
        distinct_opcodes,
        imports,
        exports,
        forbidden_fp,
        forbidden_div,
        forbidden_nondet,
        forbidden_ops,
        op_counts,
    })
}
