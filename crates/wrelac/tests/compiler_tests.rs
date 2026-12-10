use std::collections::HashMap;
use std::path::PathBuf;

use wasm_encoder::{
    CodeSection, ExportKind, ExportSection, Function, FunctionSection, ImportSection, Instruction,
    Module, TypeSection, ValType,
};
use wrelac::ast::BufferSegment;
use wrelac::audit::audit_wasm;
use wrelac::desugar::{magic_signed_i32, magic_unsigned_u32, mod_inv_u32, mod_inv_u64, MemoryLayout};
use wrelac::egraph::Profile;
use wrelac::{compile_file, compile_in_memory, compile_source, CompileOptions, OptLevel};

fn repo_path(rel: &str) -> PathBuf {
    // Relocation-safe runtime discovery: prefer walking up from CWD / exe before compile-time fallback.
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            candidates.push(p.to_path_buf());
        }
    }
    for start in candidates {
        for anc in start.ancestors() {
            if anc.join("Cargo.toml").is_file() && anc.join("examples").is_dir() {
                let p = anc.join(rel);
                if p.exists() {
                    return p;
                }
            }
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(rel)
}

#[test]
fn compiles_and_audits_pure_kernels_with_egraph_reduction() {
    let opts = CompileOptions {
        profile: Profile::Cpu,
        ..CompileOptions::default()
    };
    let out = compile_file(&repo_path("examples/kernels.Wrela"), &opts)
        .expect("kernels.Wrela should compile cleanly");

    let rep = out.audit.expect("audit report missing");
    assert!(rep.is_compliant());
    assert_eq!(rep.forbidden_fp, 0);
    assert_eq!(rep.forbidden_div, 0);
    assert!(rep.imports.is_empty());

    let trilerp = out
        .pure_kernels
        .iter()
        .find(|k| k.name == "trilerp_3d")
        .expect("trilerp_3d missing");
    assert_eq!(trilerp.base_muls, 14);
    assert_eq!(trilerp.opt_muls, 7);

    let scale255 = out
        .pure_kernels
        .iter()
        .find(|k| k.name == "scale_255")
        .expect("scale_255 missing");
    assert_eq!(scale255.base_muls, 1);
    assert_eq!(scale255.opt_muls, 0);

    let diff_sq = out
        .pure_kernels
        .iter()
        .find(|k| k.name == "difference_of_squares")
        .expect("difference_of_squares missing");
    assert_eq!(diff_sq.base_muls, 2);
    assert_eq!(diff_sq.opt_muls, 1);
}

#[test]
fn compiles_and_audits_all_example_programs() {
    let examples = [
        "examples/kernels.Wrela",
        "examples/linear_and_reversible.Wrela",
        "examples/lifting53_demo.Wrela",
        "examples/spectral8_demo.Wrela",
        "examples/slices_and_simd_opt.Wrela",
        "examples/wrapping_math_and_bijections.Wrela",
        "examples/cartridge_segments.Wrela",
    ];
    for ex in examples {
        for profile in [Profile::Cpu, Profile::NoMul, Profile::Tiny] {
            let opts = CompileOptions {
                profile,
                ..CompileOptions::default()
            };
            let out = compile_file(&repo_path(ex), &opts)
                .unwrap_or_else(|e| panic!("failed to compile {ex} ({profile:?}): {e}"));
            let rep = out.audit.expect("audit missing");
            assert!(
                rep.is_compliant(),
                "{ex} ({profile:?}) failed opcode audit: fp={} div={} imports={:?}",
                rep.forbidden_fp,
                rep.forbidden_div,
                rep.imports
            );
            assert!(out.wasm_bytes.len() > 8);
            assert_eq!(&out.wasm_bytes[0..4], b"\x00asm");
        }
    }
}

#[test]
fn rejects_float_literals_and_types() {
    let opts = CompileOptions::default();
    let err1 = compile_source("export fn f(x: i32) -> i32 { x + 1.5 }", "t1.Wrela", &opts)
        .expect_err("float literal must be rejected");
    assert!(err1.contains("floating-point literal"));

    let err2 = compile_source("export fn f(x: f32) -> i32 { 0 }", "t2.Wrela", &opts)
        .expect_err("f32 type must be rejected");
    assert!(err2.contains("floating-point type"));

    let err3 = compile_source("export fn f(x: f64) -> i32 { 0 }", "t3.Wrela", &opts)
        .expect_err("f64 type must be rejected");
    assert!(err3.contains("floating-point type"));
}

#[test]
fn rejects_division_and_remainder() {
    let opts = CompileOptions::default();
    let err1 = compile_source("export fn f(x: i32) -> i32 { x / 2 }", "div.Wrela", &opts)
        .expect_err("division must be rejected");
    assert!(err1.contains("division/remainder"));

    let err2 = compile_source("export fn f(x: i32) -> i32 { x % 2 }", "rem.Wrela", &opts)
        .expect_err("remainder must be rejected");
    assert!(err2.contains("division/remainder"));
}

#[test]
fn rejects_out_of_range_shift_widths() {
    let opts = CompileOptions::default();
    let src = "
        buffer b[1]: i32;
        export fn f(x: i32) -> i32 {
            b[0] = x << 32;
            b[0]
        }
    ";
    let err = compile_source(src, "shift.Wrela", &opts).expect_err("shift by 32 on i32 must fail");
    assert!(err.contains("WIDTH SAFETY ERROR"));
}

#[test]
fn rejects_linear_use_after_move_and_silent_drop() {
    let opts = CompileOptions::default();
    let double_move = "
        linear struct Tok { v: i32 }
        @consume inline fn drop_tok(t: Tok) -> i32 { t.v }
        export fn bad(x: i32) -> i32 {
            let t: Tok = Tok { v: x };
            let a: i32 = drop_tok(t);
            let b: i32 = drop_tok(t);
            a + b
        }
    ";
    let err1 = compile_source(double_move, "move.Wrela", &opts)
        .expect_err("double move of linear struct must fail");
    assert!(err1.contains("USE-AFTER-MOVE"));

    let silent_drop = "
        linear struct Tok { v: i32 }
        export fn bad(x: i32) -> i32 {
            let t: Tok = Tok { v: x };
            x + 1
        }
    ";
    let err2 = compile_source(silent_drop, "drop.Wrela", &opts)
        .expect_err("silent drop of linear struct must fail");
    assert!(err2.contains("LINEAR DROP VIOLATION"));
}

#[test]
fn rejects_aliased_mut_borrow_and_immutable_write() {
    let opts = CompileOptions::default();
    let alias_mut = "
        linear struct Pair { x: i32 }
        inline fn touch(a: &mut Pair, b: &mut Pair) { a.x = b.x; }
        @consume inline fn done(p: Pair) -> i32 { p.x }
        export fn bad(v: i32) -> i32 {
            let mut p: Pair = Pair { x: v };
            touch(&mut p, &mut p);
            done(p)
        }
    ";
    let err1 = compile_source(alias_mut, "alias.Wrela", &opts)
        .expect_err("aliased &mut borrow must fail");
    assert!(err1.contains("ALIASING"));

    let immut_write = "
        linear struct Pair { x: i32 }
        inline fn mutate_ro(a: &Pair) { a.x = 7; }
        @consume inline fn done(p: Pair) -> i32 { p.x }
        export fn bad(v: i32) -> i32 {
            let p: Pair = Pair { x: v };
            mutate_ro(&p);
            done(p)
        }
    ";
    let err2 = compile_source(immut_write, "immut.Wrela", &opts)
        .expect_err("mutating &T borrow must fail");
    assert!(err2.contains("IMMUTABLE") || err2.contains("read-only"));
}

#[test]
fn rejects_non_reversible_operations_in_reversible_fn() {
    let opts = CompileOptions::default();
    let assign_src = "
        buffer s[2]: i32;
        @reversible
        fn bad() {
            s[0] = s[1];
        }
    ";
    let err1 = compile_source(assign_src, "rev1.Wrela", &opts)
        .expect_err("overwrite assignment in @reversible must fail");
    assert!(err1.contains("REVERSIBILITY VIOLATION"));

    let self_xor = "
        buffer s[2]: i32;
        @reversible
        fn bad() {
            s[0] ^= s[0];
        }
    ";
    let err2 = compile_source(self_xor, "rev2.Wrela", &opts)
        .expect_err("self-referential ^= in @reversible must fail");
    assert!(err2.contains("REVERSIBILITY VIOLATION"));
}

#[test]
fn rejects_non_exhaustive_enum_match() {
    let opts = CompileOptions::default();
    let src = "
        enum Color { Red, Green, Blue }
        export fn bad(x: i32) -> i32 {
            let c: Color = Color::Red;
            match c {
                Color::Red => 1,
                Color::Green => 2,
            }
        }
    ";
    let err = compile_source(src, "match.Wrela", &opts)
        .expect_err("non-exhaustive match must fail");
    assert!(err.contains("EXHAUSTIVENESS"));
}

#[test]
fn auditor_detects_forbidden_fp_div_and_imports() {
    // Build a synthetic WASM binary containing `i32.div_s` and verify auditor rejects it.
    let mut m = Module::new();
    let mut types = TypeSection::new();
    types.ty().function(vec![ValType::I32, ValType::I32], vec![ValType::I32]);
    let mut funcs = FunctionSection::new();
    funcs.function(0);
    let mut exports = ExportSection::new();
    exports.export("bad_div", ExportKind::Func, 0);
    let mut code = CodeSection::new();
    let mut f = Function::new(vec![]);
    f.instruction(&Instruction::LocalGet(0));
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::I32DivS);
    f.instruction(&Instruction::End);
    code.function(&f);
    m.section(&types);
    m.section(&funcs);
    m.section(&exports);
    m.section(&code);
    let rep_div = audit_wasm(&m.finish()).expect("valid wasm bytes");
    assert!(!rep_div.is_compliant());
    assert_eq!(rep_div.forbidden_div, 1);

    // Build a synthetic WASM binary with an `f32.add` instruction.
    let mut m2 = Module::new();
    let mut t2 = TypeSection::new();
    t2.ty().function(vec![ValType::F32, ValType::F32], vec![ValType::F32]);
    let mut f2s = FunctionSection::new();
    f2s.function(0);
    let mut c2 = CodeSection::new();
    let mut f2 = Function::new(vec![]);
    f2.instruction(&Instruction::LocalGet(0));
    f2.instruction(&Instruction::LocalGet(1));
    f2.instruction(&Instruction::F32Add);
    f2.instruction(&Instruction::End);
    c2.function(&f2);
    m2.section(&t2);
    m2.section(&f2s);
    m2.section(&c2);
    let rep_fp = audit_wasm(&m2.finish()).expect("valid wasm bytes");
    assert!(!rep_fp.is_compliant());
    // 2 f32 params + 1 f32 result in TypeSection + 1 f32.add instruction in CodeSection = 4
    assert_eq!(rep_fp.forbidden_fp, 4);

    // Build a synthetic WASM binary with an external import.
    let mut m3 = Module::new();
    let mut t3 = TypeSection::new();
    t3.ty().function(vec![], vec![]);
    let mut imp = ImportSection::new();
    imp.import("env", "host_fn", wasm_encoder::EntityType::Function(0));
    m3.section(&t3);
    m3.section(&imp);
    let rep_imp = audit_wasm(&m3.finish()).expect("valid wasm bytes");
    assert!(!rep_imp.is_compliant());
    assert_eq!(rep_imp.imports, vec!["env.host_fn"]);
}

#[test]
fn reports_file_line_col_in_diagnostics() {
    let opts = CompileOptions::default();

    // Lexer error on line 3, col 15
    let src_div = "export fn f(x: i32) -> i32 {\n    let y: i32 = x + 1;\n    let z = y / 2;\n    z\n}\n";
    let err_div = compile_source(src_div, "demo.Wrela", &opts).expect_err("div must fail");
    assert!(
        err_div.starts_with("demo.Wrela:3:15:"),
        "expected demo.Wrela:3:15: prefix, got: {err_div}"
    );

    // Parser error on line 2, col 15
    let src_fp = "export fn bad(\n    x: f32\n) -> i32 { 0 }\n";
    let err_fp = compile_source(src_fp, "bad_ty.Wrela", &opts).expect_err("f32 must fail");
    assert!(
        err_fp.starts_with("bad_ty.Wrela:2:8:"),
        "expected bad_ty.Wrela:2:8: prefix, got: {err_fp}"
    );

    // Desugar error includes fn definition file:line:col
    let src_desugar = "buffer b[2]: i32;\n\nexport fn bad_shift(x: i32) -> i32 {\n    b[0] = x << 40;\n    b[0]\n}\n";
    let err_ds = compile_source(src_desugar, "ds.Wrela", &opts).expect_err("bad shift must fail");
    assert!(
        err_ds.starts_with("ds.Wrela:3:1 (in fn 'bad_shift'):"),
        "expected ds.Wrela:3:1 prefix, got: {err_ds}"
    );
}

#[test]
fn supports_struct_and_enum_if_and_match_expressions() {
    let opts = CompileOptions::default();
    let ok_src = "
        struct Pair { a: i32, b: i32 }
        enum Choice { Left(i32), Right(i32) }
        export fn pick(k: i32, x: i32) -> i32 {
            let c: Choice = if k > 0 { Choice::Left(x) } else { Choice::Right(x + 1) };
            let p: Pair = match c {
                Choice::Left(v) => Pair { a: v, b: v + 10 },
                Choice::Right(v) => Pair { a: v + 20, b: v },
            };
            p.a + p.b
        }
    ";
    let out = compile_source(ok_src, "if_struct.Wrela", &opts)
        .expect("struct/enum if & match expressions should compile");
    assert!(out.audit.unwrap().is_compliant());

    // Negative: consuming a linear value in only one branch of a struct-returning `if` must fail
    let bad_lin = "
        linear struct Tok { v: i32 }
        struct Out { x: i32 }
        @consume inline fn drop_tok(t: Tok) -> i32 { t.v }
        export fn bad(cond: i32) -> i32 {
            let t: Tok = Tok { v: 9 };
            let o: Out = if cond != 0 {
                Out { x: drop_tok(t) }
            } else {
                Out { x: 0 }
            };
            o.x
        }
    ";
    let err = compile_source(bad_lin, "if_lin.Wrela", &opts)
        .expect_err("unbalanced linear consumption in struct-returning if must fail");
    assert!(err.contains("LINEAR BRANCH MISMATCH"), "got: {err}");
}

#[test]
fn supports_typed_slices_and_enforces_slice_safety() {
    let opts = CompileOptions::default();

    // Writing to a read-only `&[i32]` slice must fail
    let ro_write = "
        buffer buf[4]: i32;
        fn bad_write(s: &[i32]) { s[0] = 42; }
        export fn main() { bad_write(&buf); }
    ";
    let err1 = compile_source(ro_write, "ro_slice.Wrela", &opts)
        .expect_err("writing to &[i32] must fail");
    assert!(err1.contains("IMMUTABLE BORROW VIOLATION"), "got: {err1}");

    // Passing the same buffer mutably twice must fail
    let mut_alias = "
        buffer buf[4]: i32;
        fn collide(a: &mut [i32], b: &mut [i32]) { a[0] = b[0]; }
        export fn main() { collide(&mut buf, &mut buf); }
    ";
    let err2 = compile_source(mut_alias, "alias_slice.Wrela", &opts)
        .expect_err("aliased &mut [i32] must fail");
    assert!(err2.contains("SLICE ALIASING VIOLATION"), "got: {err2}");

    // Passing the same buffer as both `&[i32]` and `&mut [i32]` must fail
    let rw_alias = "
        buffer buf[4]: i32;
        fn collide(a: &[i32], b: &mut [i32]) { b[0] = a[0]; }
        export fn main() { collide(&buf, &mut buf); }
    ";
    let err3 = compile_source(rw_alias, "rw_slice.Wrela", &opts)
        .expect_err("simultaneous & and &mut slice must fail");
    assert!(err3.contains("SLICE ALIASING VIOLATION"), "got: {err3}");

    // Element type mismatch (`&[i32]` passed `&u8_buf`) must fail
    let ty_mismatch = "
        buffer bytes[4]: u8;
        fn read_i32(a: &[i32]) -> i32 { a[0] }
        export fn main() -> i32 { read_i32(&bytes) }
    ";
    let err4 = compile_source(ty_mismatch, "ty_slice.Wrela", &opts)
        .expect_err("mismatched slice element type must fail");
    assert!(err4.contains("slice type mismatch"), "got: {err4}");

    // Distinct constant rows `&rows[0]` and `&mut rows[1]` are non-aliasing and compile cleanly
    let ok_rows = "
        buffer rows[2][4]: i32;
        fn copy_row(src: &[i32], dst: &mut [i32]) {
            let mut i: i32 = 0;
            while i < 4 { dst[i] = src[i]; i += 1; }
        }
        export fn main() -> i32 {
            rows[0][0] = 77;
            copy_row(&rows[0], &mut rows[1]);
            rows[1][0]
        }
    ";
    let out = compile_source(ok_rows, "rows_ok.Wrela", &opts)
        .expect("distinct constant rows must compile cleanly");
    assert!(out.audit.unwrap().is_compliant());
}

#[test]
fn broadened_egraph_optimizes_imperative_i32_and_v128_simd() {
    let opts = CompileOptions {
        profile: Profile::Cpu,
        ..CompileOptions::default()
    };
    let out = compile_file(&repo_path("examples/slices_and_simd_opt.Wrela"), &opts)
        .expect("slices_and_simd_opt.Wrela should compile");
    let rep = out.audit.expect("audit report missing");
    assert!(rep.is_compliant());

    // `v128_and(va, v128_not(vb))` must be fused into `v128.andnot` by the SIMD e-graph
    assert!(
        rep.op_counts.get("v128.andnot").copied().unwrap_or(0) >= 1,
        "expected v128.andnot fusion in op_counts: {:?}",
        rep.op_counts
    );
    // `i32x4_mul(masked, i32x4_splat(255))` must be rewritten to 0 `i32x4.mul` ops!
    assert_eq!(
        rep.op_counts.get("i32x4.mul").copied().unwrap_or(0),
        0,
        "expected i32x4.mul by 255 to be eliminated by SIMD e-graph: {:?}",
        rep.op_counts
    );
    assert!(out.egraph_hits >= 3, "expected >= 3 e-graph hits, got {}", out.egraph_hits);
    assert!(out.egraph_muls_saved >= 2, "expected >= 2 muls saved (i32 + v128), got {}", out.egraph_muls_saved);
}

#[test]
fn verifies_magic_multipliers_and_2adic_inverses_exhaustively() {
    // 2-adic modular inverses: c * inv(c) == 1 (mod 2^32 and mod 2^64)
    for &c in &[1u32, 3, 5, 7, 11, 255, 0x85eb_ca6b, 0xc2b2_ae35, 0xFFFF_FFFF] {
        assert_eq!(c.wrapping_mul(mod_inv_u32(c)), 1, "bad mod_inv_u32 for {c:#x}");
    }
    for &c in &[
        1u64,
        3,
        7,
        0xbf58_476d_1ce4_e5b9,
        0x94d0_49bb_1331_11eb,
        u64::MAX,
    ] {
        assert_eq!(c.wrapping_mul(mod_inv_u64(c)), 1, "bad mod_inv_u64 for {c:#x}");
    }

    let test_xs: Vec<i32> = {
        let mut v = vec![
            i32::MIN,
            i32::MIN + 1,
            i32::MIN + 7,
            -1_000_000,
            -1000,
            -100,
            -15,
            -14,
            -8,
            -7,
            -6,
            -4,
            -3,
            -2,
            -1,
            0,
            1,
            2,
            3,
            4,
            6,
            7,
            8,
            14,
            15,
            100,
            1000,
            1_000_000,
            i32::MAX - 7,
            i32::MAX - 1,
            i32::MAX,
        ];
        let mut s = 0x1234_5678u32;
        for _ in 0..512 {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            v.push(s as i32);
        }
        v
    };

    // Signed magic multipliers across tricky positive & negative divisors
    for &d in &[
        -2_147_483_647i32,
        -1_000_000,
        -255,
        -100,
        -10,
        -7,
        -5,
        -3,
        3,
        5,
        6,
        7,
        9,
        10,
        11,
        12,
        100,
        255,
        65535,
        1_000_000,
        i32::MAX,
    ] {
        let (m, s) = magic_signed_i32(d);
        for &x in &test_xs {
            let mut q = (((x as i64) * (m as i64)) >> 32) as i32;
            if d > 0 && m < 0 {
                q = q.wrapping_add(x);
            } else if d < 0 && m > 0 {
                q = q.wrapping_sub(x);
            }
            if s > 0 {
                q >>= s;
            }
            q = q.wrapping_add(((q as u32) >> 31) as i32);
            assert_eq!(q, x / d, "signed magic mismatch for {x} / {d}");
        }
    }

    // Unsigned magic multipliers across tricky divisors (including add_indicator=true like d=7)
    for &d in &[3u32, 5, 6, 7, 9, 10, 11, 13, 100, 255, 65535, 1_000_000, 0x8000_0001, u32::MAX] {
        let (m, add_ind, s) = magic_unsigned_u32(d);
        for &xi in &test_xs {
            let x = xi as u32;
            let q = if !add_ind {
                (((x as u64) * (m as u64)) >> (32 + s)) as u32
            } else {
                let q0 = (((x as u64) * (m as u64)) >> 32) as u32;
                let t = ((x - q0) >> 1) + q0;
                if s > 1 { t >> (s - 1) } else { t }
            };
            assert_eq!(q, x / d, "unsigned magic mismatch for {x} / {d}");
        }
    }
}

#[test]
fn rejects_invalid_const_div_and_non_bijective_reversible_ops() {
    let opts = CompileOptions::default();

    // div_const by 0 must fail
    let err0 = compile_source("export fn f(x: i32) -> i32 { div_const(x, 0) }", "d0.Wrela", &opts)
        .expect_err("div_const by 0 must fail");
    assert!(err0.contains("division by zero"), "got: {err0}");

    // div_const with non-constant divisor must fail
    let err_nc = compile_source("export fn f(x: i32, y: i32) -> i32 { div_const(x, y) }", "dnc.Wrela", &opts)
        .expect_err("non-constant div_const must fail");
    assert!(err_nc.contains("compile-time constant"), "got: {err_nc}");

    // Even multiplier in `@reversible` `*=` must fail (not bijective mod 2^32)
    let err_even = "
        buffer s[2]: i32;
        @reversible
        fn bad() { s[0] *= 2; }
    ";
    let e1 = compile_source(err_even, "rev_even.Wrela", &opts)
        .expect_err("even *= in @reversible must fail");
    assert!(e1.contains("even"), "got: {e1}");

    // Arithmetic right shift `>>` in self-xorshift is NOT bijective and must fail
    let err_ashr = "
        buffer s[2]: i32;
        @reversible
        fn bad() { s[0] ^= s[0] >> 13; }
    ";
    let e2 = compile_source(err_ashr, "rev_ashr.Wrela", &opts)
        .expect_err("arithmetic self-xorshift in @reversible must fail");
    assert!(e2.contains("REVERSIBILITY VIOLATION"), "got: {e2}");

    // Out-of-range self-xorshift shift amount must fail
    let err_rng = "
        buffer s[2]: i32;
        @reversible
        fn bad() { s[0] ^= s[0] >>> 32; }
    ";
    let e3 = compile_source(err_rng, "rev_rng.Wrela", &opts)
        .expect_err("out-of-range self-xorshift in @reversible must fail");
    assert!(e3.contains("REVERSIBILITY VIOLATION"), "got: {e3}");
}

#[test]
fn packs_memory_segments_contiguously_and_enforces_write_protection() {
    let opts = CompileOptions::default();
    let out = compile_file(&repo_path("examples/cartridge_segments.Wrela"), &opts)
        .expect("cartridge_segments.Wrela should compile");
    let rep = out.audit.as_ref().expect("audit missing");
    assert!(rep.is_compliant());
    assert!(rep.exports.contains(&"state_ptr".to_string()));
    assert!(rep.exports.contains(&"state_len".to_string()));
    assert!(rep.exports.contains(&"state_hash".to_string()));

    // Verify contiguous segment ordering: State < Input < Table < Output < Scratch
    assert!(out.layout.state.len > 0);
    assert!(out.layout.input.base >= out.layout.state.base + out.layout.state.len);
    assert!(out.layout.table.base >= out.layout.input.base + out.layout.input.len);
    assert!(out.layout.output.base >= out.layout.table.base + out.layout.table.len);
    assert!(out.layout.scratch.base >= out.layout.output.base + out.layout.output.len);

    // JSON layout roundtrip
    let json = out.layout.to_json();
    let parsed: MemoryLayout = serde_json::from_str(&json).expect("valid layout JSON");
    assert_eq!(parsed.state, out.layout.state);
    assert_eq!(parsed.buffer("ball").unwrap().segment, BufferSegment::State);
    assert_eq!(parsed.buffer("action").unwrap().segment, BufferSegment::Input);
    assert_eq!(parsed.buffer("drag_lut").unwrap().segment, BufferSegment::Table);

    // Negative: writing to `input buffer` must fail
    let bad_input = "
        input buffer inp[4]: i32;
        export fn bad() { inp[0] = 1; }
    ";
    let e1 = compile_source(bad_input, "bad_in.Wrela", &opts).expect_err("write to input must fail");
    assert!(e1.contains("SEGMENT WRITE VIOLATION"), "got: {e1}");

    // Negative: writing to `table buffer` outside `@init` must fail
    let bad_table = "
        table buffer lut[4]: i32;
        export fn bad() { lut[0] = 1; }
    ";
    let e2 = compile_source(bad_table, "bad_tbl.Wrela", &opts)
        .expect_err("write to table outside @init must fail");
    assert!(e2.contains("SEGMENT WRITE VIOLATION"), "got: {e2}");

    // Negative: passing `input buffer` as `&mut [i32]` slice must fail
    let bad_slice = "
        input buffer inp[4]: i32;
        fn mutate(s: &mut [i32]) { s[0] = 5; }
        export fn bad() { mutate(&mut inp); }
    ";
    let e3 = compile_source(bad_slice, "bad_sl.Wrela", &opts)
        .expect_err("&mut slice on input buffer must fail");
    assert!(e3.contains("SEGMENT WRITE VIOLATION"), "got: {e3}");
}

#[test]
fn compiles_in_memory_vfs_and_checked_bounds_mode() {
    let mut vfs = HashMap::new();
    vfs.insert(
        "lib/helper.Wrela".to_string(),
        "inline fn add_mul(a: i32, b: i32) -> i32 { (a + b) * 3 }".to_string(),
    );
    let entry = r#"
        use "lib/helper.Wrela";
        state buffer vals[4]: i32;
        export fn run(i: i32, x: i32) -> i32 {
            vals[i] = add_mul(x, 2);
            vals[i]
        }
    "#;

    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: true,
        ..CompileOptions::default()
    };
    let out = compile_in_memory("main.Wrela", entry, &vfs, &opts)
        .expect("in-memory VFS compile should succeed");
    let rep = out.audit.expect("audit missing");
    assert!(rep.is_compliant());
    // `--checked` mode emits `unreachable` trap for dynamic index checks
    assert!(
        rep.op_counts.get("unreachable").copied().unwrap_or(0) >= 1,
        "expected bounds-check trap opcode in --checked build: {:?}",
        rep.op_counts
    );

    // Compile-time OOB constant index must fail under `--checked`
    let oob_const = "
        state buffer vals[4]: i32;
        export fn bad() -> i32 { vals[4] }
    ";
    let err = compile_source(oob_const, "oob.Wrela", &opts)
        .expect_err("constant OOB index must fail under --checked");
    assert!(err.contains("BOUNDS ERROR"), "got: {err}");
}

#[test]
fn section_h_static_safety_hardening_rejects_unsound_programs() {
    let opts = CompileOptions::default();

    // H1: Linear value consumed in only one branch of `Expr::IfExpr` must fail!
    let bad_ifexpr_lin = "
        linear struct Tok { id: i32 }
        @consume
        inline fn use_tok(t: Tok) -> i32 { t.id }
        export fn bad(cond: i32) -> i32 {
            let t: Tok = Tok { id: 7 };
            let v: i32 = if cond != 0 { use_tok(t) } else { 0 };
            v
        }
    ";
    let e_lin = compile_source(bad_ifexpr_lin, "lin_ifexpr.Wrela", &opts)
        .expect_err("linear mismatch in IfExpr must fail");
    assert!(e_lin.contains("LINEAR BRANCH MISMATCH"), "got: {e_lin}");

    // H2a: Whole-buffer `&mut m` + sub-slice `&mut m[0]` must fail aliasing check!
    let bad_slice_overlap = "
        buffer m[2][4]: i32;
        fn touch(a: &mut [i32], b: &mut [i32]) { a[0] = b[0]; }
        export fn bad() { touch(&mut m, &mut m[0]); }
    ";
    let e_ov1 = compile_source(bad_slice_overlap, "slice_ov1.Wrela", &opts)
        .expect_err("&mut m and &mut m[0] must fail aliasing");
    assert!(e_ov1.contains("SLICE ALIASING VIOLATION"), "got: {e_ov1}");

    // H2b: Whole-buffer `&m` + sub-slice `&mut m[0]` (shared + mut overlap) must fail!
    let bad_slice_rw = "
        buffer m[2][4]: i32;
        fn touch(a: &[i32], b: &mut [i32]) { b[0] = a[0]; }
        export fn bad() { touch(&m, &mut m[0]); }
    ";
    let e_ov2 = compile_source(bad_slice_rw, "slice_ov2.Wrela", &opts)
        .expect_err("&m and &mut m[0] must fail aliasing");
    assert!(e_ov2.contains("SLICE ALIASING VIOLATION"), "got: {e_ov2}");

    // H2c: 1D tail slices `&mut a[0]` and `&mut a[1]` overlap on a[1..4] and must fail!
    let bad_slice_1d = "
        buffer a[4]: i32;
        fn touch(x: &mut [i32], y: &mut [i32]) { x[1] = y[0]; }
        export fn bad() { touch(&mut a[0], &mut a[1]); }
    ";
    let e_ov3 = compile_source(bad_slice_1d, "slice_ov3.Wrela", &opts)
        .expect_err("1D overlapping slices &mut a[0] and &mut a[1] must fail");
    assert!(e_ov3.contains("SLICE ALIASING VIOLATION"), "got: {e_ov3}");

    // H3: `@reversible` with dynamic potentially-aliasing indices `t[i] += t[j]` must fail!
    let bad_rev_alias = "
        buffer t[8]: i32;
        @reversible
        fn bad_rev(i: i32, j: i32) {
            t[i] += t[j];
        }
    ";
    let e_rev = compile_source(bad_rev_alias, "rev_alias.Wrela", &opts)
        .expect_err("potentially aliasing t[i] += t[j] in @reversible must fail");
    assert!(e_rev.contains("REVERSIBILITY VIOLATION"), "got: {e_rev}");
}

#[test]
fn section_i_auditor_hardening_and_builtin_arity_validation() {
    use wasm_encoder::{ConstExpr, GlobalSection, GlobalType};

    // I1: f64 global + f64.const initializer (no code section!) must be flagged
    let mut m_glob = Module::new();
    let mut gs = GlobalSection::new();
    gs.global(
        GlobalType { val_type: ValType::F64, mutable: false, shared: false },
        &ConstExpr::f64_const(3.14),
    );
    m_glob.section(&gs);
    let rep_g = audit_wasm(&m_glob.finish()).expect("valid wasm");
    assert!(!rep_g.is_compliant());
    assert!(rep_g.forbidden_fp >= 2, "expected global valtype + f64.const flagged, got {}", rep_g.forbidden_fp);

    // I2: f32 local declaration inside CodeSection (even with 0 FP instructions) must be flagged
    let mut m_loc = Module::new();
    let mut ts = TypeSection::new();
    ts.ty().function(vec![], vec![]);
    let mut fs = FunctionSection::new();
    fs.function(0);
    let mut cs = CodeSection::new();
    let mut f = Function::new(vec![(1, ValType::F32)]);
    f.instruction(&Instruction::End);
    cs.function(&f);
    m_loc.section(&ts);
    m_loc.section(&fs);
    m_loc.section(&cs);
    let rep_l = audit_wasm(&m_loc.finish()).expect("valid wasm");
    assert!(!rep_l.is_compliant());
    assert!(rep_l.forbidden_fp >= 1);

    // I3: Relaxed-SIMD integer opcode (`0xFD 0x100` i8x16.relaxed_swizzle) must be rejected as nondet!
    let mut relaxed_wasm = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
    // Type section: 1 fn (v128, v128) -> v128
    relaxed_wasm.extend_from_slice(&[0x01, 0x07, 0x01, 0x60, 0x02, 0x7B, 0x7B, 0x01, 0x7B]);
    // Function section: 1 fn -> type 0
    relaxed_wasm.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
    // Code section: local.get 0, local.get 1, 0xFD 0x80 0x02 (sub=256), end
    let body = [0x00u8, 0x20, 0x00, 0x20, 0x01, 0xFD, 0x80, 0x02, 0x0B];
    relaxed_wasm.push(0x0A);
    relaxed_wasm.push((body.len() + 2) as u8);
    relaxed_wasm.push(0x01);
    relaxed_wasm.push(body.len() as u8);
    relaxed_wasm.extend_from_slice(&body);
    let rep_rel = audit_wasm(&relaxed_wasm).expect("valid relaxed-simd wasm");
    assert!(!rep_rel.is_compliant());
    assert_eq!(rep_rel.forbidden_nondet, 1, "expected 1 relaxed-SIMD op, got {:?}", rep_rel);

    // I4: `0xFC 14` (table.copy dst_tbl src_tbl) immediates must be consumed so following `i32.div_s` is caught!
    let mut fc_wasm = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
    fc_wasm.extend_from_slice(&[0x01, 0x07, 0x01, 0x60, 0x02, 0x7F, 0x7F, 0x01, 0x7F]);
    fc_wasm.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
    // body: 0 locals, 0xFC 14 0x00 0x00 (table.copy 0 0), local.get 0, local.get 1, i32.div_s (0x6D), end
    let fc_body = [0x00u8, 0xFC, 0x0E, 0x00, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6D, 0x0B];
    fc_wasm.push(0x0A);
    fc_wasm.push((fc_body.len() + 2) as u8);
    fc_wasm.push(0x01);
    fc_wasm.push(fc_body.len() as u8);
    fc_wasm.extend_from_slice(&fc_body);
    let rep_fc = audit_wasm(&fc_wasm).expect("valid 0xFC wasm");
    assert!(!rep_fc.is_compliant());
    assert_eq!(rep_fc.forbidden_div, 1, "expected i32.div_s after 0xFC 14 to be caught");

    // I5: Malformed overlong 6-byte LEB128 must fail closed with `Err`, NEVER panic!
    let bad_leb = [0x00u8, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01];
    assert!(audit_wasm(&bad_leb).is_err(), "overlong LEB128 must return Err without panicking");

    // I6: Wrong builtin arities and out-of-range SIMD lanes must return clean Err, NEVER panic!
    let opts = CompileOptions::default();
    assert!(compile_source("export fn f() -> i32 { clz() }", "b1.Wrela", &opts).is_err());
    assert!(compile_source("export fn f(x: i32) -> i32 { select(x) }", "b2.Wrela", &opts).is_err());
    assert!(compile_source("export fn f(x: i32) -> i32 { i32x4_extract(i32x4_splat(x), 99) }", "b3.Wrela", &opts).is_err());
    assert!(compile_source("export fn f(x: i32) -> i32 { i8x16_extract_u(i8x16_splat(x), 16) }", "b4.Wrela", &opts).is_err());
}
