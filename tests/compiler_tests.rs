use std::path::PathBuf;

use wasm_encoder::{
    CodeSection, ExportKind, ExportSection, Function, FunctionSection, ImportSection, Instruction,
    Module, TypeSection, ValType,
};
use wrelac::audit::audit_wasm;
use wrelac::egraph::Profile;
use wrelac::{compile_file, compile_source, CompileOptions};

fn repo_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel)
}

#[test]
fn compiles_and_audits_pure_kernels_with_egraph_reduction() {
    let opts = CompileOptions {
        profile: Profile::Cpu,
        run_audit: true,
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
    ];
    for ex in examples {
        for profile in [Profile::Cpu, Profile::NoMul, Profile::Tiny] {
            let opts = CompileOptions {
                profile,
                run_audit: true,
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
    assert_eq!(rep_fp.forbidden_fp, 1);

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
