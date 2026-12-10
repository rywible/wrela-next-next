//! Pure `i32` expression DAG -> WebAssembly 1.0 stack bytecode emitter with `local.tee` CSE.

use std::collections::{HashMap, HashSet};
use wasm_encoder::{
    CodeSection, ExportKind, ExportSection, Function, FunctionSection, Instruction, Module,
    TypeSection, ValType,
};

use crate::lower::IrExpr;

#[derive(Debug, Clone)]
pub enum WasmOp {
    LocalGet(u32),
    LocalTee(u32),
    I32Const(i32),
    I32Add,
    I32Sub,
    I32Mul,
    I32And,
    I32Or,
    I32Xor,
    I32Shl,
    I32ShrS,
    I32ShrU,
}

#[derive(Debug, Clone)]
pub struct CompiledFunc {
    pub name: String,
    pub n_params: u32,
    pub n_extra_locals: u32,
    pub ops: Vec<WasmOp>,
}

/// Compile an optimized `IrExpr` DAG into integer-only WASM stack bytecode with `local.tee` CSE.
pub fn compile_expr_to_wasm(name: &str, n_params: u32, root: &IrExpr) -> CompiledFunc {
    let mut uses: HashMap<IrExpr, usize> = HashMap::new();
    let mut visited: HashSet<IrExpr> = HashSet::new();

    fn count_uses(e: &IrExpr, uses: &mut HashMap<IrExpr, usize>, visited: &mut HashSet<IrExpr>) {
        *uses.entry(e.clone()).or_insert(0) += 1;
        if !visited.insert(e.clone()) {
            return;
        }
        match e {
            IrExpr::Var(_) | IrExpr::Const(_) => {}
            IrExpr::Add(a, b)
            | IrExpr::Sub(a, b)
            | IrExpr::Mul(a, b)
            | IrExpr::BitAnd(a, b)
            | IrExpr::BitOr(a, b)
            | IrExpr::BitXor(a, b) => {
                count_uses(a, uses, visited);
                count_uses(b, uses, visited);
            }
            IrExpr::Shl(a, _) | IrExpr::ShrS(a, _) | IrExpr::ShrU(a, _) => {
                count_uses(a, uses, visited);
            }
        }
    }
    count_uses(root, &mut uses, &mut visited);

    let mut local_slot: HashMap<IrExpr, u32> = HashMap::new();
    let mut next_local = n_params;
    let mut emitted_locals: HashSet<IrExpr> = HashSet::new();
    let mut ops = Vec::new();

    fn emit(
        e: &IrExpr,
        uses: &HashMap<IrExpr, usize>,
        local_slot: &mut HashMap<IrExpr, u32>,
        next_local: &mut u32,
        emitted: &mut HashSet<IrExpr>,
        ops: &mut Vec<WasmOp>,
    ) {
        if emitted.contains(e) {
            let slot = local_slot[e];
            ops.push(WasmOp::LocalGet(slot));
            return;
        }
        match e {
            IrExpr::Var(i) => {
                ops.push(WasmOp::LocalGet(*i as u32));
                return;
            }
            IrExpr::Const(c) => {
                ops.push(WasmOp::I32Const(*c));
                return;
            }
            IrExpr::Add(a, b) => {
                emit(a, uses, local_slot, next_local, emitted, ops);
                emit(b, uses, local_slot, next_local, emitted, ops);
                ops.push(WasmOp::I32Add);
            }
            IrExpr::Sub(a, b) => {
                emit(a, uses, local_slot, next_local, emitted, ops);
                emit(b, uses, local_slot, next_local, emitted, ops);
                ops.push(WasmOp::I32Sub);
            }
            IrExpr::Mul(a, b) => {
                emit(a, uses, local_slot, next_local, emitted, ops);
                emit(b, uses, local_slot, next_local, emitted, ops);
                ops.push(WasmOp::I32Mul);
            }
            IrExpr::BitAnd(a, b) => {
                emit(a, uses, local_slot, next_local, emitted, ops);
                emit(b, uses, local_slot, next_local, emitted, ops);
                ops.push(WasmOp::I32And);
            }
            IrExpr::BitOr(a, b) => {
                emit(a, uses, local_slot, next_local, emitted, ops);
                emit(b, uses, local_slot, next_local, emitted, ops);
                ops.push(WasmOp::I32Or);
            }
            IrExpr::BitXor(a, b) => {
                emit(a, uses, local_slot, next_local, emitted, ops);
                emit(b, uses, local_slot, next_local, emitted, ops);
                ops.push(WasmOp::I32Xor);
            }
            IrExpr::Shl(a, k) => {
                emit(a, uses, local_slot, next_local, emitted, ops);
                ops.push(WasmOp::I32Const((*k & 31) as i32));
                ops.push(WasmOp::I32Shl);
            }
            IrExpr::ShrS(a, k) => {
                emit(a, uses, local_slot, next_local, emitted, ops);
                ops.push(WasmOp::I32Const((*k & 31) as i32));
                ops.push(WasmOp::I32ShrS);
            }
            IrExpr::ShrU(a, k) => {
                emit(a, uses, local_slot, next_local, emitted, ops);
                ops.push(WasmOp::I32Const((*k & 31) as i32));
                ops.push(WasmOp::I32ShrU);
            }
        }
        if uses.get(e).copied().unwrap_or(0) > 1 {
            let slot = *next_local;
            *next_local += 1;
            local_slot.insert(e.clone(), slot);
            ops.push(WasmOp::LocalTee(slot));
            emitted.insert(e.clone());
        }
    }

    emit(
        root,
        &uses,
        &mut local_slot,
        &mut next_local,
        &mut emitted_locals,
        &mut ops,
    );

    CompiledFunc {
        name: name.to_string(),
        n_params,
        n_extra_locals: next_local - n_params,
        ops,
    }
}

/// Encode a complete freestanding, zero-import WebAssembly 1.0 module via `wasm-encoder`.
pub fn emit_wasm_module(funcs: &[CompiledFunc]) -> Vec<u8> {
    let mut module = Module::new();
    let mut types = TypeSection::new();
    let mut fn_sec = FunctionSection::new();
    let mut exports = ExportSection::new();
    let mut code = CodeSection::new();

    for (idx, f) in funcs.iter().enumerate() {
        let params: Vec<ValType> = vec![ValType::I32; f.n_params as usize];
        types.ty().function(params, vec![ValType::I32]);
        fn_sec.function(idx as u32);
        exports.export(&f.name, ExportKind::Func, idx as u32);

        let locals = if f.n_extra_locals > 0 {
            vec![(f.n_extra_locals, ValType::I32)]
        } else {
            vec![]
        };
        let mut func = Function::new(locals);
        for op in &f.ops {
            match *op {
                WasmOp::LocalGet(i) => { func.instruction(&Instruction::LocalGet(i)); }
                WasmOp::LocalTee(i) => { func.instruction(&Instruction::LocalTee(i)); }
                WasmOp::I32Const(c) => { func.instruction(&Instruction::I32Const(c)); }
                WasmOp::I32Add => { func.instruction(&Instruction::I32Add); }
                WasmOp::I32Sub => { func.instruction(&Instruction::I32Sub); }
                WasmOp::I32Mul => { func.instruction(&Instruction::I32Mul); }
                WasmOp::I32And => { func.instruction(&Instruction::I32And); }
                WasmOp::I32Or => { func.instruction(&Instruction::I32Or); }
                WasmOp::I32Xor => { func.instruction(&Instruction::I32Xor); }
                WasmOp::I32Shl => { func.instruction(&Instruction::I32Shl); }
                WasmOp::I32ShrS => { func.instruction(&Instruction::I32ShrS); }
                WasmOp::I32ShrU => { func.instruction(&Instruction::I32ShrU); }
            }
        }
        func.instruction(&Instruction::End);
        code.function(&func);
    }

    module.section(&types);
    module.section(&fn_sec);
    module.section(&exports);
    module.section(&code);
    module.finish()
}
