//! Pure-Rust Wasmtime cartridge host, fuel sandbox, state snapshotter,
//! and `-O0` vs `-O2` differential verifier for `.Wrela`.

pub mod env3d;
pub mod wrelaverse;

use std::collections::HashMap;
use std::path::Path;

use wasmtime::{Config, Engine, ExternType, Instance, Memory, Module, Store, Val, ValType};
use wrelac::desugar::MemoryLayout;
use wrelac::egraph::Profile;
use wrelac::{
    compile_file, compile_in_memory, compile_source, CompileOptions, CompileOutput, OptLevel,
};

/// Shared Wasmtime engine configured for deterministic SIMD128 + fuel metering.
pub struct WrelaEngine {
    engine: Engine,
}

impl WrelaEngine {
    pub fn new() -> Result<Self, String> {
        let mut cfg = Config::new();
        cfg.wasm_simd(true);
        cfg.consume_fuel(true);
        let engine = Engine::new(&cfg).map_err(|e| format!("wasmtime engine init failed: {e}"))?;
        Ok(Self { engine })
    }

    /// Unmetered SIMD128 Wasmtime engine (fuel instrumentation disabled) for fair raw
    /// head-to-head execution timing (`wrelac` vs. LLVM/`rustc` `.wasm` binaries).
    pub fn new_unmetered() -> Result<Self, String> {
        let mut cfg = Config::new();
        cfg.wasm_simd(true);
        cfg.consume_fuel(false);
        let engine = Engine::new(&cfg).map_err(|e| format!("wasmtime engine init failed: {e}"))?;
        Ok(Self { engine })
    }

    pub fn load_compiled_unmetered(&self, compiled: &CompileOutput) -> Result<Cartridge, String> {
        let module = Module::new(&self.engine, &compiled.wasm_bytes)
            .map_err(|e| format!("wasmtime module compile failed: {e}"))?;
        let mut store = Store::new(&self.engine, ());
        let instance = Instance::new(&mut store, &module, &[])
            .map_err(|e| format!("wasmtime instantiation failed (0 imports expected): {e}"))?;
        let memory = instance.get_memory(&mut store, "memory");
        Ok(Cartridge {
            store,
            instance,
            memory,
            layout: compiled.layout.clone(),
        })
    }

    pub fn load_raw_wasm_unmetered(&self, wasm_bytes: &[u8]) -> Result<Cartridge, String> {
        let module = Module::new(&self.engine, wasm_bytes)
            .map_err(|e| format!("wasmtime raw module compile failed: {e}"))?;
        let mut store = Store::new(&self.engine, ());
        let instance = Instance::new(&mut store, &module, &[])
            .map_err(|e| format!("wasmtime raw instantiation failed: {e}"))?;
        let memory = instance.get_memory(&mut store, "memory");
        Ok(Cartridge {
            store,
            instance,
            memory,
            layout: MemoryLayout::default(),
        })
    }

    pub fn load_compiled(
        &self,
        compiled: &CompileOutput,
        fuel_budget: u64,
    ) -> Result<Cartridge, String> {
        let module = Module::new(&self.engine, &compiled.wasm_bytes)
            .map_err(|e| format!("wasmtime module compile failed: {e}"))?;
        let mut store = Store::new(&self.engine, ());
        store
            .set_fuel(fuel_budget)
            .map_err(|e| format!("failed to set initial fuel: {e}"))?;
        let instance = Instance::new(&mut store, &module, &[])
            .map_err(|e| format!("wasmtime instantiation failed (0 imports expected): {e}"))?;
        let memory = instance.get_memory(&mut store, "memory");
        Ok(Cartridge {
            store,
            instance,
            memory,
            layout: compiled.layout.clone(),
        })
    }

    pub fn compile_and_load_file(
        &self,
        path: &Path,
        opts: &CompileOptions,
        fuel_budget: u64,
    ) -> Result<(CompileOutput, Cartridge), String> {
        let out = compile_file(path, opts)?;
        let cart = self.load_compiled(&out, fuel_budget)?;
        Ok((out, cart))
    }

    pub fn compile_and_load_in_memory(
        &self,
        entry_name: &str,
        entry_src: &str,
        vfs: &HashMap<String, String>,
        opts: &CompileOptions,
        fuel_budget: u64,
    ) -> Result<(CompileOutput, Cartridge), String> {
        let out = compile_in_memory(entry_name, entry_src, vfs, opts)?;
        let cart = self.load_compiled(&out, fuel_budget)?;
        Ok((out, cart))
    }
}

/// Live sandboxed `.Wrela` WebAssembly cartridge running inside Wasmtime.
pub struct Cartridge {
    store: Store<()>,
    instance: Instance,
    memory: Option<Memory>,
    layout: MemoryLayout,
}

impl Cartridge {
    pub fn layout(&self) -> &MemoryLayout {
        &self.layout
    }

    pub fn set_fuel(&mut self, fuel: u64) -> Result<(), String> {
        self.store
            .set_fuel(fuel)
            .map_err(|e| format!("failed to set fuel: {e}"))
    }

    pub fn remaining_fuel(&self) -> u64 {
        self.store.get_fuel().unwrap_or(0)
    }

    fn mem(&self) -> Result<Memory, String> {
        self.memory
            .ok_or_else(|| "cartridge has no exported linear memory".into())
    }

    pub fn read_bytes(&self, offset: u32, len: u32) -> Result<&[u8], String> {
        let m = self.mem()?;
        let data = m.data(&self.store);
        let start = offset as usize;
        let end = start
            .checked_add(len as usize)
            .ok_or_else(|| "memory slice overflow".to_string())?;
        if end > data.len() {
            return Err(format!(
                "memory read out of bounds: {start}..{end} > {}",
                data.len()
            ));
        }
        Ok(&data[start..end])
    }

    pub fn write_bytes(&mut self, offset: u32, bytes: &[u8]) -> Result<(), String> {
        let m = self.mem()?;
        let data = m.data_mut(&mut self.store);
        let start = offset as usize;
        let end = start
            .checked_add(bytes.len())
            .ok_or_else(|| "memory write overflow".to_string())?;
        if end > data.len() {
            return Err(format!(
                "memory write out of bounds: {start}..{end} > {}",
                data.len()
            ));
        }
        data[start..end].copy_from_slice(bytes);
        Ok(())
    }

    /// Read-only view of the entire linear memory (covers state, input, table, output, scratch).
    pub fn all_memory_bytes(&self) -> Result<&[u8], String> {
        let Some(m) = self.memory else {
            return Ok(&[]);
        };
        Ok(m.data(&self.store))
    }

    /// Zero-copy read-only view of the contiguous `state` segment.
    pub fn state_bytes(&self) -> Result<&[u8], String> {
        if self.layout.state.len == 0 {
            return Ok(&[]);
        }
        self.read_bytes(self.layout.state.base, self.layout.state.len)
    }

    /// Fast snapshot of the contiguous `state` segment for O(1) rollback/replay.
    pub fn snapshot_state(&self) -> Result<Vec<u8>, String> {
        Ok(self.state_bytes()?.to_vec())
    }

    /// Restore a previously taken `state` snapshot bit-identically.
    pub fn restore_state(&mut self, snap: &[u8]) -> Result<(), String> {
        if snap.len() != self.layout.state.len as usize {
            return Err(format!(
                "state snapshot size mismatch: got {} bytes, expected {}",
                snap.len(),
                self.layout.state.len
            ));
        }
        if snap.is_empty() {
            return Ok(());
        }
        self.write_bytes(self.layout.state.base, snap)
    }

    /// Read all `i32` elements of a named buffer.
    pub fn read_i32_buffer(&self, name: &str) -> Result<Vec<i32>, String> {
        let bl = self
            .layout
            .buffer(name)
            .ok_or_else(|| format!("unknown buffer '{name}'"))?;
        let raw = self.read_bytes(bl.base, bl.total_bytes)?;
        if raw.len() % 4 != 0 {
            return Err(format!("buffer '{name}' byte length {} is not a multiple of 4", raw.len()));
        }
        let mut out = Vec::with_capacity(raw.len() / 4);
        for chunk in raw.chunks_exact(4) {
            out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    /// Write `i32` elements into a named buffer (e.g., host writing an `input` buffer).
    pub fn write_i32_buffer(&mut self, name: &str, vals: &[i32]) -> Result<(), String> {
        let bl = self
            .layout
            .buffer(name)
            .ok_or_else(|| format!("unknown buffer '{name}'"))?
            .clone();
        let need = vals.len() * 4;
        if need > bl.total_bytes as usize {
            return Err(format!(
                "write to buffer '{name}' overflows size ({need} > {} bytes)",
                bl.total_bytes
            ));
        }
        let mut raw = Vec::with_capacity(need);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.write_bytes(bl.base, &raw)
    }

    /// Call exported `state_hash() -> i32` if present.
    pub fn state_hash(&mut self) -> Result<i32, String> {
        self.call_i32("state_hash", &[])
    }

    /// List all exported functions with their parameter and result WASM value types.
    pub fn exported_funcs(&mut self) -> Vec<(String, Vec<ValType>, Vec<ValType>)> {
        let mut out = Vec::new();
        let exports: Vec<(String, wasmtime::Extern)> = self
            .instance
            .exports(&mut self.store)
            .map(|e| (e.name().to_string(), e.into_extern()))
            .collect();
        for (name, ext) in exports {
            if let ExternType::Func(ft) = ext.ty(&self.store) {
                out.push((name, ft.params().collect(), ft.results().collect()));
            }
        }
        out
    }

    pub fn call_raw(&mut self, name: &str, args: &[Val]) -> Result<Vec<Val>, String> {
        let func = self
            .instance
            .get_func(&mut self.store, name)
            .ok_or_else(|| format!("missing exported function '{name}'"))?;
        let n_res = func.ty(&self.store).results().len();
        let mut results = vec![Val::I32(0); n_res];
        func.call(&mut self.store, args, &mut results)
            .map_err(|e| format!("wasm call '{name}' trapped: {e}"))?;
        Ok(results)
    }

    pub fn call_void(&mut self, name: &str) -> Result<(), String> {
        let res = self.call_raw(name, &[])?;
        if !res.is_empty() {
            return Err(format!("expected void return from '{name}', got {} values", res.len()));
        }
        Ok(())
    }

    /// Zero-boxing tight-loop benchmark helper for `(i32) -> i32` WASM exports.
    pub fn bench_i32_1(&mut self, name: &str, arg0: i32, iters: usize) -> Result<(i32, u128), String> {
        let func = self
            .instance
            .get_typed_func::<i32, i32>(&mut self.store, name)
            .map_err(|e| format!("missing (i32)->i32 export '{name}': {e}"))?;
        let t0 = std::time::Instant::now();
        let mut last = 0i32;
        for _ in 0..iters {
            last = func
                .call(&mut self.store, arg0)
                .map_err(|e| format!("trap in '{name}': {e}"))?;
        }
        Ok((last, t0.elapsed().as_nanos()))
    }

    /// Zero-boxing tight-loop benchmark helper for `(i32, i32, i32, i32) -> i32` WASM exports.
    pub fn bench_i32_4(
        &mut self,
        name: &str,
        args: (i32, i32, i32, i32),
        iters: usize,
    ) -> Result<(i32, u128), String> {
        let func = self
            .instance
            .get_typed_func::<(i32, i32, i32, i32), i32>(&mut self.store, name)
            .map_err(|e| format!("missing (i32*4)->i32 export '{name}': {e}"))?;
        let t0 = std::time::Instant::now();
        let mut last = 0i32;
        for _ in 0..iters {
            last = func
                .call(&mut self.store, args)
                .map_err(|e| format!("trap in '{name}': {e}"))?;
        }
        Ok((last, t0.elapsed().as_nanos()))
    }

    /// Zero-boxing tight-loop benchmark helper for `() -> i32` WASM exports.
    pub fn bench_i32_0(&mut self, name: &str, iters: usize) -> Result<(i32, u128), String> {
        let func = self
            .instance
            .get_typed_func::<(), i32>(&mut self.store, name)
            .map_err(|e| format!("missing ()->i32 export '{name}': {e}"))?;
        let t0 = std::time::Instant::now();
        let mut last = 0i32;
        for _ in 0..iters {
            last = func
                .call(&mut self.store, ())
                .map_err(|e| format!("trap in '{name}': {e}"))?;
        }
        Ok((last, t0.elapsed().as_nanos()))
    }

    /// Write `i32` elements at a raw linear-memory byte offset (for raw LLVM/rustc WASM modules).
    pub fn write_i32_at_offset(&mut self, offset: u32, vals: &[i32]) -> Result<(), String> {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.write_bytes(offset, &raw)
    }

    /// Read `count` `i32` elements from a raw linear-memory byte offset.
    pub fn read_i32_at_offset(&self, offset: u32, count: usize) -> Result<Vec<i32>, String> {
        let raw = self.read_bytes(offset, (count * 4) as u32)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(4) {
            out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    pub fn call_i32(&mut self, name: &str, args: &[i32]) -> Result<i32, String> {
        let wargs: Vec<Val> = args.iter().map(|&v| Val::I32(v)).collect();
        let res = self.call_raw(name, &wargs)?;
        match res.as_slice() {
            [Val::I32(v)] => Ok(*v),
            other => Err(format!("expected single i32 return from '{name}', got {other:?}")),
        }
    }

    pub fn call_i64(&mut self, name: &str, args: &[i64]) -> Result<i64, String> {
        let wargs: Vec<Val> = args.iter().map(|&v| Val::I64(v)).collect();
        let res = self.call_raw(name, &wargs)?;
        match res.as_slice() {
            [Val::I64(v)] => Ok(*v),
            other => Err(format!("expected single i64 return from '{name}', got {other:?}")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct VerifyConfig {
    pub profile: Profile,
    pub seeds: usize,
    pub fuel_per_call: u64,
    pub bounds_checked: bool,
}

impl Default for VerifyConfig {
    fn default() -> Self {
        Self {
            profile: Profile::Cpu,
            seeds: 24,
            fuel_per_call: 50_000_000,
            bounds_checked: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub label: String,
    pub o0_bytes: usize,
    pub o2_bytes: usize,
    pub o0_insns: usize,
    pub o2_insns: usize,
    pub funcs_tested: usize,
    pub calls_verified: usize,
    pub traps_matched: usize,
    pub state_hashes_matched: usize,
}

fn vals_bit_equal(a: &[Val], b: &[Val]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for (x, y) in a.iter().zip(b.iter()) {
        let eq = match (x, y) {
            (Val::I32(u), Val::I32(v)) => u == v,
            (Val::I64(u), Val::I64(v)) => u == v,
            (Val::V128(u), Val::V128(v)) => u == v,
            _ => false,
        };
        if !eq {
            return false;
        }
    }
    true
}

fn classify_trap(err: &str) -> &'static str {
    let low = err.to_ascii_lowercase();
    if low.contains("out of fuel") || low.contains("all fuel consumed") {
        "out_of_fuel"
    } else if low.contains("out of bounds") {
        "out_of_bounds"
    } else if low.contains("unreachable") {
        "unreachable"
    } else if low.contains("overflow") {
        "overflow"
    } else {
        "other_trap"
    }
}

fn next_rng(rng: &mut u64) -> u64 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    *rng
}

fn gen_args(params: &[ValType], seed_idx: usize, rng: &mut u64) -> Option<Vec<Val>> {
    let edge_i32 = [
        0i32,
        1,
        -1,
        2,
        -2,
        3,
        4,
        7,
        16,
        42,
        255,
        1024,
        -4096,
        65536,
        100_000_000,
        -100_000_000,
        i32::MAX,
        i32::MIN,
    ];
    let edge_i64 = [
        0i64,
        1,
        -1,
        2,
        -2,
        42,
        i32::MAX as i64,
        i32::MIN as i64,
        i64::MAX,
        i64::MIN,
    ];
    let mut args = Vec::with_capacity(params.len());
    for (pi, pt) in params.iter().enumerate() {
        let r = next_rng(rng);
        match pt {
            ValType::I32 => {
                let v = if seed_idx < edge_i32.len() {
                    edge_i32[(seed_idx + pi) % edge_i32.len()]
                } else if (seed_idx & 1) == 0 {
                    // Mix small in-bounds values with full-range 32-bit randoms
                    (r as i32) & 0x3F
                } else {
                    r as i32
                };
                args.push(Val::I32(v));
            }
            ValType::I64 => {
                let v = if seed_idx < edge_i64.len() {
                    edge_i64[(seed_idx + pi) % edge_i64.len()]
                } else {
                    r as i64
                };
                args.push(Val::I64(v));
            }
            ValType::V128 => {
                let r2 = next_rng(rng);
                let v: u128 = match seed_idx {
                    0 => 0u128,
                    1 => u128::MAX,
                    2 => 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10u128,
                    _ => (r as u128) | ((r2 as u128) << 64),
                };
                args.push(Val::V128(v.into()));
            }
            _ => return None,
        }
    }
    Some(args)
}

fn fill_random_inputs(
    c0: &mut Cartridge,
    c2: &mut Cartridge,
    layout: &MemoryLayout,
    seed_idx: usize,
    rng: &mut u64,
) -> Result<(), String> {
    if layout.input.len == 0 || seed_idx == 0 {
        return Ok(());
    }
    let len = layout.input.len as usize;
    let mut buf = vec![0u8; len];
    for chunk in buf.chunks_mut(8) {
        let r = next_rng(rng).to_le_bytes();
        let n = chunk.len();
        chunk.copy_from_slice(&r[..n]);
    }
    c0.write_bytes(layout.input.base, &buf)?;
    c2.write_bytes(layout.input.base, &buf)?;
    Ok(())
}

fn verify_compiled_pair(
    label: &str,
    out_o0: &CompileOutput,
    out_o2: &CompileOutput,
    cfg: &VerifyConfig,
) -> Result<VerifyReport, String> {
    if out_o0.layout.state != out_o2.layout.state
        || out_o0.layout.input != out_o2.layout.input
        || out_o0.layout.table != out_o2.layout.table
        || out_o0.layout.output != out_o2.layout.output
        || out_o0.layout.scratch != out_o2.layout.scratch
        || out_o0.layout.buffers.len() != out_o2.layout.buffers.len()
    {
        return Err(format!("{label}: -O0 and -O2 produced different memory layouts"));
    }

    let engine = WrelaEngine::new()?;
    let mut c0 = engine.load_compiled(out_o0, cfg.fuel_per_call)?;
    let mut c2 = engine.load_compiled(out_o2, cfg.fuel_per_call)?;

    let f0 = c0.exported_funcs();
    let f2 = c2.exported_funcs();
    if f0.len() != f2.len() {
        return Err(format!(
            "{label}: export count mismatch (-O0={}, -O2={})",
            f0.len(),
            f2.len()
        ));
    }

    // Run any 0-arg `init*` functions once before testing other exports.
    let init_names: Vec<String> = f0
        .iter()
        .filter(|(nm, params, _)| nm.starts_with("init") && params.is_empty())
        .map(|(nm, _, _)| nm.clone())
        .collect();

    let has_state = out_o0.layout.state.len > 0;
    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut funcs_tested = 0usize;
    let mut calls_verified = 0usize;
    let mut traps_matched = 0usize;
    let mut state_hashes_matched = 0usize;

    let init_pair = |c0: &mut Cartridge, c2: &mut Cartridge, skip_nm: &str| -> Result<(), String> {
        for init_nm in &init_names {
            if init_nm != skip_nm {
                c0.set_fuel(cfg.fuel_per_call)?;
                c2.set_fuel(cfg.fuel_per_call)?;
                let _ = c0.call_raw(init_nm, &[]);
                let _ = c2.call_raw(init_nm, &[]);
            }
        }
        Ok(())
    };

    for (fname, params, _results) in &f0 {
        if matches!(fname.as_str(), "state_ptr" | "state_len" | "state_hash") {
            continue;
        }
        // Check if we can synthesize arguments for this signature
        if gen_args(params, 0, &mut rng).is_none() {
            continue;
        }
        funcs_tested += 1;

        // Fresh instances per function so state doesn't leak unpredictably across exports
        c0 = engine.load_compiled(out_o0, cfg.fuel_per_call)?;
        c2 = engine.load_compiled(out_o2, cfg.fuel_per_call)?;
        init_pair(&mut c0, &mut c2, fname)?;

        let iterations = if params.is_empty() {
            if out_o0.layout.input.len > 0 { 4 } else { 1 }
        } else {
            cfg.seeds.max(1)
        };
        for s in 0..iterations {
            let args = gen_args(params, s, &mut rng).unwrap();
            fill_random_inputs(&mut c0, &mut c2, &out_o0.layout, s, &mut rng)?;
            c0.set_fuel(cfg.fuel_per_call)?;
            c2.set_fuel(cfg.fuel_per_call)?;
            let r0 = c0.call_raw(fname, &args);
            let r2 = c2.call_raw(fname, &args);

            match (r0, r2) {
                (Ok(v0), Ok(v2)) => {
                    calls_verified += 1;
                    if !vals_bit_equal(&v0, &v2) {
                        return Err(format!(
                            "{label}: -O0 vs -O2 RETURN MISMATCH in '{fname}'({args:?}): -O0={v0:?}, -O2={v2:?}"
                        ));
                    }
                    if c0.all_memory_bytes()? != c2.all_memory_bytes()? {
                        return Err(format!(
                            "{label}: -O0 vs -O2 LINEAR MEMORY MISMATCH after '{fname}'({args:?})"
                        ));
                    }
                    if has_state {
                        c0.set_fuel(cfg.fuel_per_call)?;
                        c2.set_fuel(cfg.fuel_per_call)?;
                        let h0 = c0.state_hash()?;
                        let h2 = c2.state_hash()?;
                        if h0 != h2 {
                            return Err(format!(
                                "{label}: -O0 vs -O2 STATE HASH MISMATCH after '{fname}'({args:?}): -O0={h0:#x}, -O2={h2:#x}"
                            ));
                        }
                        state_hashes_matched += 1;
                    }
                }
                (Err(e0), Err(e2)) => {
                    let k0 = classify_trap(&e0);
                    let k2 = classify_trap(&e2);
                    if k0 == "out_of_fuel" || k2 == "out_of_fuel" {
                        // Fuel exhaustion is execution-budget dependent; reset pair and continue.
                        c0 = engine.load_compiled(out_o0, cfg.fuel_per_call)?;
                        c2 = engine.load_compiled(out_o2, cfg.fuel_per_call)?;
                        init_pair(&mut c0, &mut c2, fname)?;
                        continue;
                    }
                    calls_verified += 1;
                    if k0 != k2 {
                        return Err(format!(
                            "{label}: -O0 vs -O2 TRAP KIND MISMATCH in '{fname}'({args:?}): -O0={k0} ({e0}), -O2={k2} ({e2})"
                        ));
                    }
                    traps_matched += 1;
                    // Re-sync instances after a trap so partial trap writes don't skew later seeds
                    c0 = engine.load_compiled(out_o0, cfg.fuel_per_call)?;
                    c2 = engine.load_compiled(out_o2, cfg.fuel_per_call)?;
                    init_pair(&mut c0, &mut c2, fname)?;
                }
                (Ok(v0), Err(e2)) => {
                    if classify_trap(&e2) == "out_of_fuel" {
                        c0 = engine.load_compiled(out_o0, cfg.fuel_per_call)?;
                        c2 = engine.load_compiled(out_o2, cfg.fuel_per_call)?;
                        init_pair(&mut c0, &mut c2, fname)?;
                        continue;
                    }
                    return Err(format!(
                        "{label}: -O0 returned {v0:?} but -O2 TRAPPED in '{fname}'({args:?}): {e2}"
                    ));
                }
                (Err(e0), Ok(v2)) => {
                    if classify_trap(&e0) == "out_of_fuel" {
                        c0 = engine.load_compiled(out_o0, cfg.fuel_per_call)?;
                        c2 = engine.load_compiled(out_o2, cfg.fuel_per_call)?;
                        init_pair(&mut c0, &mut c2, fname)?;
                        continue;
                    }
                    return Err(format!(
                        "{label}: -O0 TRAPPED ({e0}) but -O2 returned {v2:?} in '{fname}'({args:?})"
                    ));
                }
            }
        }
    }

    // Multi-step stateful sequence across exports to catch cross-call state/output/scratch drift
    let seq_funcs: Vec<&(String, Vec<ValType>, Vec<ValType>)> = f0
        .iter()
        .filter(|(nm, params, _)| {
            !matches!(nm.as_str(), "state_ptr" | "state_len" | "state_hash")
                && !nm.starts_with("init")
                && gen_args(params, 0, &mut rng).is_some()
        })
        .collect();
    if !seq_funcs.is_empty() {
        c0 = engine.load_compiled(out_o0, cfg.fuel_per_call)?;
        c2 = engine.load_compiled(out_o2, cfg.fuel_per_call)?;
        init_pair(&mut c0, &mut c2, "")?;
        let seq_steps = 12usize.min(cfg.seeds.max(4));
        for step in 0..seq_steps {
            let pick = (next_rng(&mut rng) as usize) % seq_funcs.len();
            let (fname, params, _) = seq_funcs[pick];
            let args = gen_args(params, step + 1, &mut rng).unwrap();
            fill_random_inputs(&mut c0, &mut c2, &out_o0.layout, step + 1, &mut rng)?;
            c0.set_fuel(cfg.fuel_per_call)?;
            c2.set_fuel(cfg.fuel_per_call)?;
            let r0 = c0.call_raw(fname, &args);
            let r2 = c2.call_raw(fname, &args);
            match (r0, r2) {
                (Ok(v0), Ok(v2)) => {
                    calls_verified += 1;
                    if !vals_bit_equal(&v0, &v2) {
                        return Err(format!(
                            "{label}: multi-step RETURN MISMATCH at step {step} in '{fname}'({args:?}): -O0={v0:?}, -O2={v2:?}"
                        ));
                    }
                    if c0.all_memory_bytes()? != c2.all_memory_bytes()? {
                        return Err(format!(
                            "{label}: multi-step LINEAR MEMORY MISMATCH at step {step} after '{fname}'({args:?})"
                        ));
                    }
                    if has_state {
                        c0.set_fuel(cfg.fuel_per_call)?;
                        c2.set_fuel(cfg.fuel_per_call)?;
                        if c0.state_hash()? != c2.state_hash()? {
                            return Err(format!(
                                "{label}: multi-step STATE HASH MISMATCH at step {step} after '{fname}'({args:?})"
                            ));
                        }
                        state_hashes_matched += 1;
                    }
                }
                (Err(e0), Err(e2)) => {
                    let k0 = classify_trap(&e0);
                    let k2 = classify_trap(&e2);
                    if k0 == "out_of_fuel" || k2 == "out_of_fuel" {
                        break;
                    }
                    calls_verified += 1;
                    if k0 != k2 {
                        return Err(format!(
                            "{label}: multi-step TRAP KIND MISMATCH at step {step} in '{fname}'({args:?}): -O0={k0}, -O2={k2}"
                        ));
                    }
                    traps_matched += 1;
                    break;
                }
                (Ok(_), Err(e2)) if classify_trap(&e2) == "out_of_fuel" => break,
                (Err(e0), Ok(_)) if classify_trap(&e0) == "out_of_fuel" => break,
                (Ok(v0), Err(e2)) => {
                    return Err(format!(
                        "{label}: multi-step -O0 returned {v0:?} but -O2 TRAPPED at step {step} in '{fname}'({args:?}): {e2}"
                    ));
                }
                (Err(e0), Ok(v2)) => {
                    return Err(format!(
                        "{label}: multi-step -O0 TRAPPED ({e0}) but -O2 returned {v2:?} at step {step} in '{fname}'({args:?})"
                    ));
                }
            }
        }
    }

    Ok(VerifyReport {
        label: label.to_string(),
        o0_bytes: out_o0.wasm_bytes.len(),
        o2_bytes: out_o2.wasm_bytes.len(),
        o0_insns: out_o0.total_insns,
        o2_insns: out_o2.total_insns,
        funcs_tested,
        calls_verified,
        traps_matched,
        state_hashes_matched,
    })
}

/// Compile a `.Wrela` file at both `-O0` and `-O2` and differentially verify bit-exact parity.
pub fn verify_file_o0_vs_o2(path: &Path, cfg: &VerifyConfig) -> Result<VerifyReport, String> {
    let opts_o0 = CompileOptions {
        profile: cfg.profile,
        opt_level: OptLevel::O0,
        bounds_checked: cfg.bounds_checked,
        run_audit: true,
    };
    let opts_o2 = CompileOptions {
        profile: cfg.profile,
        opt_level: OptLevel::O2,
        bounds_checked: cfg.bounds_checked,
        run_audit: true,
    };
    let out_o0 = compile_file(path, &opts_o0)?;
    let out_o2 = compile_file(path, &opts_o2)?;
    verify_compiled_pair(&path.display().to_string(), &out_o0, &out_o2, cfg)
}

/// Compile an in-memory `.Wrela` source at both `-O0` and `-O2` and differentially verify parity.
pub fn verify_source_o0_vs_o2(
    src: &str,
    name: &str,
    cfg: &VerifyConfig,
) -> Result<VerifyReport, String> {
    let opts_o0 = CompileOptions {
        profile: cfg.profile,
        opt_level: OptLevel::O0,
        bounds_checked: cfg.bounds_checked,
        run_audit: true,
    };
    let opts_o2 = CompileOptions {
        profile: cfg.profile,
        opt_level: OptLevel::O2,
        bounds_checked: cfg.bounds_checked,
        run_audit: true,
    };
    let out_o0 = compile_source(src, name, &opts_o0)?;
    let out_o2 = compile_source(src, name, &opts_o2)?;
    verify_compiled_pair(name, &out_o0, &out_o2, cfg)
}
