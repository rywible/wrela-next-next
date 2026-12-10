use std::collections::HashMap;
use wrela_runtime::{verify_source_o0_vs_o2, VerifyConfig, WrelaEngine};
use wrelac::{compile_source, CompileOptions, OptLevel};

fn eval_o0_and_o2(src: &str, fn_name: &str, args: &[i32], checked: bool) -> (Result<i32, String>, Result<i32, String>) {
    let eng = WrelaEngine::new().expect("engine");
    let opts0 = CompileOptions {
        opt_level: OptLevel::O0,
        bounds_checked: checked,
        ..CompileOptions::default()
    };
    let opts2 = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: checked,
        ..CompileOptions::default()
    };
    let out0 = compile_source(src, "reg.Wrela", &opts0).expect("-O0 compile");
    let out2 = compile_source(src, "reg.Wrela", &opts2).expect("-O2 compile");
    let mut c0 = eng.load_compiled(&out0, 5_000_000).expect("load -O0");
    let mut c2 = eng.load_compiled(&out2, 5_000_000).expect("load -O2");
    (c0.call_i32(fn_name, args), c2.call_i32(fn_name, args))
}

#[test]
fn section_f_o2_soundness_regressions_match_o0() {
    // F1: Shadowed `let` inside constant-folded `if` must not leak to outer scope
    let src_shadow_if = "
        export fn f(a: i32) -> i32 {
            let x: i32 = a;
            if 1 == 1 {
                let x: i32 = 7;
            }
            x
        }
    ";
    let (r0, r2) = eval_o0_and_o2(src_shadow_if, "f", &[3], false);
    assert_eq!(r0.unwrap(), 3);
    assert_eq!(r2.unwrap(), 3);

    // F2: Shadowed index local must not corrupt DSE / load forwarding
    let src_shadow_dse = "
        state buffer buf[8]: i32;
        export fn f(x: i32) -> i32 {
            let p: i32 = x;
            buf[p] = 1;
            let p: i32 = x + 1;
            buf[p] = 2;
            buf[0]
        }
    ";
    let (r0, r2) = eval_o0_and_o2(src_shadow_dse, "f", &[0], false);
    assert_eq!(r0.unwrap(), 1);
    assert_eq!(r2.unwrap(), 1);

    // F3: Short-circuit guarded load `if i < 4 && buf[i] == 0` must not trap on huge OOB `i`
    let src_short_circuit = "
        state buffer buf[4]: i32;
        export fn f(i: i32) -> i32 {
            if i >= 0 && i < 4 && buf[i] == 0 {
                1
            } else {
                0
            }
        }
    ";
    for &checked in &[false, true] {
        let (r0, r2) = eval_o0_and_o2(src_short_circuit, "f", &[100_000_000], checked);
        assert_eq!(r0.unwrap(), 0, "checked={checked}");
        assert_eq!(r2.unwrap(), 0, "checked={checked}");
        let (r0n, r2n) = eval_o0_and_o2(src_short_circuit, "f", &[-5], checked);
        assert_eq!(r0n.unwrap(), 0, "checked={checked}");
        assert_eq!(r2n.unwrap(), 0, "checked={checked}");
        let (r0ok, r2ok) = eval_o0_and_o2(src_short_circuit, "f", &[2], checked);
        assert_eq!(r0ok.unwrap(), 1, "checked={checked}");
        assert_eq!(r2ok.unwrap(), 1, "checked={checked}");
    }

    // F4: Side-effecting call on LHS of `+` before load on RHS (`bump() + buf[0]`)
    let src_call_order = "
        state buffer buf[4]: i32;
        fn bump() -> i32 {
            buf[0] = 10;
            0
        }
        export fn f() -> i32 {
            buf[0] = 0;
            bump() + buf[0]
        }
    ";
    let (r0, r2) = eval_o0_and_o2(src_call_order, "f", &[], false);
    assert_eq!(r0.unwrap(), 10);
    assert_eq!(r2.unwrap(), 10);

    // F5: Dead trapping load must NOT be eliminated by DCE at -O2
    let src_dead_trap = "
        state buffer buf[4]: i32;
        export fn f(i: i32) -> i32 {
            let dead: i32 = buf[i];
            42
        }
    ";
    let (r0, r2) = eval_o0_and_o2(src_dead_trap, "f", &[100_000_000], false);
    assert!(r0.is_err(), "-O0 must trap on OOB load");
    assert!(r2.is_err(), "-O2 must preserve OOB load trap");

    // F6: `@unroll(4)` with mutable limit and with `i32::MAX` limit (no wrap / infinite loop)
    let src_unroll_mut = "
        export fn f(n: i32) -> i32 {
            let mut i: i32 = 0;
            let mut lim: i32 = n;
            let mut acc: i32 = 0;
            @unroll(4)
            while i < lim {
                acc = acc + 1;
                if i == 2 { lim = 3; }
                i = i + 1;
            }
            acc
        }
    ";
    let (r0, r2) = eval_o0_and_o2(src_unroll_mut, "f", &[10], false);
    assert_eq!(r0.unwrap(), 3);
    assert_eq!(r2.unwrap(), 3);

    let src_unroll_imax = "
        export fn f(start: i32, lim: i32) -> i32 {
            let mut i: i32 = start;
            let mut acc: i32 = 0;
            @unroll(4)
            while i < lim {
                acc = acc + 1;
                i = i + 1;
            }
            acc
        }
    ";
    let (r0, r2) = eval_o0_and_o2(src_unroll_imax, "f", &[i32::MAX - 5, i32::MAX], false);
    assert_eq!(r0.unwrap(), 5);
    assert_eq!(r2.unwrap(), 5);

    // F7: Negative index offset folding (`buf[i + 1]` with `i = -1`)
    let src_neg_idx = "
        state buffer buf[8]: i32;
        export fn f(i: i32) -> i32 {
            buf[0] = 77;
            buf[1] = 88;
            buf[i + 1]
        }
    ";
    let (r0, r2) = eval_o0_and_o2(src_neg_idx, "f", &[-1], false);
    assert_eq!(r0.unwrap(), 77);
    assert_eq!(r2.unwrap(), 77);

    // F8: Assignment inside `IfExpr` must not be hoisted out of loop by LICM
    let src_ifexpr_mut = "
        export fn f(n: i32) -> i32 {
            let mut x: i32 = 1;
            let mut i: i32 = 0;
            let mut acc: i32 = 0;
            while i < n {
                let t: i32 = x + 10;
                let v: i32 = if i == 1 { x = 5; 1 } else { 2 };
                acc = acc + t + v;
                i = i + 1;
            }
            acc
        }
    ";
    let (r0, r2) = eval_o0_and_o2(src_ifexpr_mut, "f", &[4], false);
    assert_eq!(r0.unwrap(), r2.unwrap());

    // F9: Unchecked OOB store into buffer `a` aliasing buffer `b` must not be forwarded across
    let src_oob_alias = "
        state buffer a[4]: i32;
        state buffer b[4]: i32;
        export fn f(idx: i32) -> i32 {
            b[0] = 11;
            a[idx] = 99;
            b[0]
        }
    ";
    let (r0, r2) = eval_o0_and_o2(src_oob_alias, "f", &[4], false);
    assert_eq!(r0.unwrap(), r2.unwrap());
}

#[test]
fn section_h_checked_slice_bounds_and_short_circuit_runtime() {
    let src = "
        state buffer grid[2][4]: i32;
        fn read_at(s: &[i32], idx: i32) -> i32 {
            s[idx]
        }
        fn read_sub(s: &[i32], off: i32, idx: i32) -> i32 {
            let sub_v: i32 = read_at(&s[off], idx);
            sub_v
        }
        export fn safe_read(idx: i32) -> i32 {
            grid[0][0] = 10;
            grid[0][3] = 30;
            grid[1][0] = 99;
            read_at(&grid[0], idx)
        }
        export fn safe_sub(off: i32, idx: i32) -> i32 {
            grid[0][2] = 22;
            grid[0][3] = 33;
            read_sub(&grid[0], off, idx)
        }
    ";
    // Under `--checked`, row 0 has length 4, so idx=3 succeeds, idx=4 traps, idx=-1 traps!
    let (r0_ok, r2_ok) = eval_o0_and_o2(src, "safe_read", &[3], true);
    assert_eq!(r0_ok.unwrap(), 30);
    assert_eq!(r2_ok.unwrap(), 30);

    let (r0_oob, r2_oob) = eval_o0_and_o2(src, "safe_read", &[4], true);
    assert!(r0_oob.is_err(), "-O0 --checked must trap on slice OOB idx=4");
    assert!(r2_oob.is_err(), "-O2 --checked must trap on slice OOB idx=4");

    let (r0_neg, r2_neg) = eval_o0_and_o2(src, "safe_read", &[-1], true);
    assert!(r0_neg.is_err(), "-O0 --checked must trap on slice OOB idx=-1");
    assert!(r2_neg.is_err(), "-O2 --checked must trap on slice OOB idx=-1");

    // Sub-slice `&s[2]` has length 2 -> idx=1 succeeds (grid[0][3]=33), idx=2 traps!
    let (s0_ok, s2_ok) = eval_o0_and_o2(src, "safe_sub", &[2, 1], true);
    assert_eq!(s0_ok.unwrap(), 33);
    assert_eq!(s2_ok.unwrap(), 33);

    let (s0_oob, s2_oob) = eval_o0_and_o2(src, "safe_sub", &[2, 2], true);
    assert!(s0_oob.is_err(), "-O0 --checked must trap on sub-slice OOB");
    assert!(s2_oob.is_err(), "-O2 --checked must trap on sub-slice OOB");
}

#[test]
fn section_j4_const_div_intrinsics_execute_in_wasmtime() {
    // Compile actual `.Wrela` code using `div_const`, `mod_const`, `div_u_const`, `mod_u_const`,
    // `div_exact_const`, `is_div_const` to WASM, audit for 0 DIV/REM, and verify against Rust!
    let src = "
        export fn sdiv_7(x: i32) -> i32 { div_const(x, 7) }
        export fn smod_7(x: i32) -> i32 { mod_const(x, 7) }
        export fn sdiv_neg10(x: i32) -> i32 { div_const(x, -10) }
        export fn smod_neg10(x: i32) -> i32 { mod_const(x, -10) }
        export fn udiv_7(x: i32) -> i32 { div_u_const(x, 7) }
        export fn umod_7(x: i32) -> i32 { mod_u_const(x, 7) }
        export fn udiv_255(x: i32) -> i32 { div_u_const(x, 255) }
        export fn exact_12(x: i32) -> i32 { div_exact_const(x, 12) }
        export fn isdiv_12(x: i32) -> i32 { is_div_const(x, 12) }
    ";
    let eng = WrelaEngine::new().expect("engine");
    let opts = CompileOptions::default();
    let out = compile_source(src, "const_div_exec.Wrela", &opts).expect("compile");
    let rep = out.audit.as_ref().expect("audit");
    assert!(rep.is_compliant());
    assert_eq!(rep.forbidden_div, 0);

    let mut cart = eng.load_compiled(&out, 50_000_000).expect("load");
    let xs = [
        i32::MIN,
        i32::MIN + 1,
        -1_000_000,
        -255,
        -24,
        -12,
        -7,
        -1,
        0,
        1,
        7,
        12,
        24,
        255,
        1_000_000,
        i32::MAX - 1,
        i32::MAX,
    ];
    for &x in &xs {
        assert_eq!(cart.call_i32("sdiv_7", &[x]).unwrap(), x / 7, "sdiv_7({x})");
        assert_eq!(cart.call_i32("smod_7", &[x]).unwrap(), x % 7, "smod_7({x})");
        assert_eq!(cart.call_i32("sdiv_neg10", &[x]).unwrap(), x / -10, "sdiv_neg10({x})");
        assert_eq!(cart.call_i32("smod_neg10", &[x]).unwrap(), x % -10, "smod_neg10({x})");
        let xu = x as u32;
        assert_eq!(cart.call_i32("udiv_7", &[x]).unwrap() as u32, xu / 7, "udiv_7({xu})");
        assert_eq!(cart.call_i32("umod_7", &[x]).unwrap() as u32, xu % 7, "umod_7({xu})");
        assert_eq!(cart.call_i32("udiv_255", &[x]).unwrap() as u32, xu / 255, "udiv_255({xu})");
        assert_eq!(
            cart.call_i32("isdiv_12", &[x]).unwrap(),
            if xu % 12 == 0 { 1 } else { 0 },
            "isdiv_12({xu})"
        );
        if x % 12 == 0 {
            assert_eq!(cart.call_i32("exact_12", &[x]).unwrap(), x / 12, "exact_12({x})");
        }
    }
}

struct FuzzRng(u64);
impl FuzzRng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
    fn i32_small(&mut self) -> i32 {
        let vals = [-7, -2, -1, 0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 255];
        vals[self.pick(vals.len())]
    }
}

fn gen_fuzz_expr(rng: &mut FuzzRng, vars: &[String], depth: usize) -> String {
    if depth == 0 || rng.pick(4) == 0 {
        match rng.pick(5) {
            0 => format!("{}", rng.i32_small()),
            1 | 2 => vars[rng.pick(vars.len())].clone(),
            3 => {
                let idx = vars[rng.pick(vars.len())].clone();
                format!("state_buf[({idx}) & 7]")
            }
            _ => {
                let idx = rng.pick(4);
                format!("in_buf[{idx}]")
            }
        }
    } else {
        match rng.pick(7) {
            0..=2 => {
                let ops = ["+", "-", "*", "&", "|", "^"];
                let op = ops[rng.pick(ops.len())];
                let a = gen_fuzz_expr(rng, vars, depth - 1);
                let b = gen_fuzz_expr(rng, vars, depth - 1);
                format!("({a} {op} {b})")
            }
            3 => {
                let sh = rng.pick(16);
                let op = if rng.pick(2) == 0 { "<<" } else { ">>" };
                let a = gen_fuzz_expr(rng, vars, depth - 1);
                format!("({a} {op} {sh})")
            }
            4 => {
                // Short-circuit guarded load (including potentially OOB dynamic index)
                let idx = vars[rng.pick(vars.len())].clone();
                let cmp = if rng.pick(2) == 0 { "==" } else { "!=" };
                format!("(if ({idx}) >= 0 && ({idx}) < 8 && state_buf[{idx}] {cmp} 0 {{ 1 }} else {{ 0 }})")
            }
            5 => {
                // Side-effecting helper call mixed with load in binary expression
                let a = gen_fuzz_expr(rng, vars, depth - 1);
                let idx = rng.pick(8);
                if rng.pick(2) == 0 {
                    format!("(bump({a}) + state_buf[{idx}])")
                } else {
                    format!("(state_buf[{idx}] + bump({a}))")
                }
            }
            _ => {
                let c = gen_fuzz_expr(rng, vars, depth - 1);
                let t = gen_fuzz_expr(rng, vars, depth - 1);
                let e = gen_fuzz_expr(rng, vars, depth - 1);
                format!("(if ({c}) != 0 {{ {t} }} else {{ {e} }})")
            }
        }
    }
}

fn gen_fuzz_program(seed: u64) -> String {
    let mut rng = FuzzRng(seed ^ 0xA5A5_5A5A_1234_5678);
    let mut s = String::new();
    s.push_str("state buffer state_buf[8]: i32;\n");
    s.push_str("input buffer in_buf[4]: i32;\n");
    s.push_str("output buffer out_buf[4]: i32;\n");
    s.push_str("fn bump(v: i32) -> i32 {\n");
    s.push_str("    let idx: i32 = v & 7;\n");
    s.push_str("    state_buf[idx] = state_buf[idx] + (v ^ 3);\n");
    s.push_str("    state_buf[idx]\n");
    s.push_str("}\n");
    s.push_str("inline fn helper(a: i32, b: i32) -> i32 {\n");
    s.push_str("    let t: i32 = a ^ (b + 1);\n");
    s.push_str("    t + state_buf[a & 7]\n");
    s.push_str("}\n");
    s.push_str("export fn fuzz_entry(a: i32, b: i32) -> i32 {\n");
    s.push_str("    let mut x: i32 = a;\n");
    s.push_str("    let mut y: i32 = b;\n");
    s.push_str("    let mut acc: i32 = 0;\n");
    let vars = vec!["a".to_string(), "b".to_string(), "x".to_string(), "y".to_string(), "acc".to_string()];

    let n_stmts = 5 + rng.pick(6);
    for _ in 0..n_stmts {
        match rng.pick(8) {
            0 => {
                // Shadowed let inside constant or dynamic if
                let cond = if rng.pick(2) == 0 {
                    "1 == 1".to_string()
                } else {
                    format!("({} & 1) == 0", vars[rng.pick(vars.len())])
                };
                let e1 = gen_fuzz_expr(&mut rng, &vars, 2);
                let e2 = gen_fuzz_expr(&mut rng, &vars, 1);
                s.push_str(&format!(
                    "    if {cond} {{\n        let x: i32 = {e1};\n        acc = acc + x;\n    }} else {{\n        let y: i32 = {e2};\n        acc = acc ^ y;\n    }}\n"
                ));
            }
            1 => {
                // Shadowed index local + buffer writes
                let e1 = gen_fuzz_expr(&mut rng, &vars, 1);
                let e2 = gen_fuzz_expr(&mut rng, &vars, 1);
                s.push_str(&format!(
                    "    let p: i32 = ({e1}) & 7;\n    state_buf[p] = {e2};\n    let p: i32 = (p + 1) & 7;\n    state_buf[p] = acc + 1;\n"
                ));
            }
            2 => {
                // Bounded loop with optional @unroll(4)
                let lim = 2 + rng.pick(10);
                let use_unroll = rng.pick(2) == 0;
                let body_e = gen_fuzz_expr(&mut rng, &vars, 2);
                let idx_var = format!("i_{}", rng.pick(1000));
                let unroll_attr = if use_unroll { "    @unroll(4)\n" } else { "" };
                s.push_str(&format!(
                    "    let mut {idx_var}: i32 = 0;\n{unroll_attr}    while {idx_var} < {lim} {{\n        let t: i32 = {body_e};\n        state_buf[{idx_var} & 7] = state_buf[{idx_var} & 7] ^ t;\n        acc = acc + t;\n        {idx_var} = {idx_var} + 1;\n    }}\n"
                ));
            }
            3 => {
                // IfExpr with side effect and mutation inside branch
                let e1 = gen_fuzz_expr(&mut rng, &vars, 1);
                let e2 = gen_fuzz_expr(&mut rng, &vars, 1);
                s.push_str(&format!(
                    "    let v: i32 = if (x & 3) == 0 {{ y = y + 1; {e1} }} else {{ x = x ^ 5; {e2} }};\n    acc = acc + v;\n"
                ));
            }
            4 => {
                // Short-circuit guarded load with unmasked dynamic arg `a`
                let guard = if rng.pick(2) == 0 {
                    "a >= 0 && a < 8 && state_buf[a] != 0"
                } else {
                    "b < 0 || b >= 8 || state_buf[b] == 0"
                };
                s.push_str(&format!(
                    "    if {guard} {{ out_buf[0] = acc ^ x; }} else {{ out_buf[1] = acc + y; }}\n"
                ));
            }
            5 => {
                // Inline helper call + output buffer write
                let e1 = gen_fuzz_expr(&mut rng, &vars, 1);
                let e2 = gen_fuzz_expr(&mut rng, &vars, 1);
                let oi = rng.pick(4);
                s.push_str(&format!(
                    "    let h: i32 = helper({e1}, {e2});\n    out_buf[{oi}] = h;\n    acc = acc + h;\n"
                ));
            }
            6 => {
                // Potential negative-offset addressing when masked or bounded
                let e1 = gen_fuzz_expr(&mut rng, &vars, 1);
                s.push_str(&format!(
                    "    let k: i32 = (({e1}) & 3) - 1;\n    if k >= 0 {{ state_buf[k + 1] = x + y; }}\n"
                ));
            }
            _ => {
                let e1 = gen_fuzz_expr(&mut rng, &vars, 2);
                s.push_str(&format!("    x = {e1};\n    acc = acc ^ x;\n"));
            }
        }
    }
    s.push_str("    out_buf[2] = x;\n");
    s.push_str("    out_buf[3] = y;\n");
    s.push_str("    acc + state_buf[0] + out_buf[0]\n");
    s.push_str("}\n");
    s
}

#[test]
fn section_g_grammar_differential_fuzzer_220_programs_zero_mismatches() {
    let mut verified_total = 0usize;
    let mut cfg_unchecked = VerifyConfig::default();
    cfg_unchecked.seeds = 10;
    cfg_unchecked.fuel_per_call = 5_000_000;

    let mut cfg_checked = cfg_unchecked.clone();
    cfg_checked.bounds_checked = true;

    let mut checked_map = HashMap::new();
    for seed in 1u64..=220 {
        let src = gen_fuzz_program(seed);
        let name = format!("fuzz_{seed}.Wrela");
        let rep = verify_source_o0_vs_o2(&src, &name, &cfg_unchecked).unwrap_or_else(|e| {
            panic!("FUZZ MISMATCH (unchecked) on seed {seed}: {e}\n--- SOURCE ---\n{src}");
        });
        verified_total += rep.calls_verified;

        // Also differentially verify every 4th generated program under `--checked`!
        if seed % 4 == 0 {
            let rep_c = verify_source_o0_vs_o2(&src, &name, &cfg_checked).unwrap_or_else(|e| {
                panic!("FUZZ MISMATCH (--checked) on seed {seed}: {e}\n--- SOURCE ---\n{src}");
            });
            checked_map.insert(seed, rep_c.calls_verified);
        }
    }
    assert!(verified_total >= 2000, "expected >= 2000 verified calls, got {verified_total}");
    assert_eq!(checked_map.len(), 55);
}
