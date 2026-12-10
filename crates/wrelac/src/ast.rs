//! Abstract Syntax Tree for Wrela (`.Wrela`).
//!
//! Pure integer / fixed-point / SIMD128 language targeting freestanding
//! WebAssembly with zero floating-point operations, zero hardware division or
//! remainder, and zero external imports.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub file: String,
    pub line: u32,
    pub col: u32,
}

impl Span {
    pub fn new(file: impl Into<String>, line: u32, col: u32) -> Self {
        Self {
            file: file.into(),
            line,
            col,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.line > 0
    }

    pub fn format_prefix(&self) -> String {
        if self.is_valid() {
            format!("{}:{}:{}", self.file, self.line, self.col)
        } else if !self.file.is_empty() {
            self.file.clone()
        } else {
            "<unknown>".into()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ownership {
    Copy,   // Freely copyable and droppable (default)
    Affine, // Non-copyable (at-most-once use), droppable
    Linear, // Non-copyable and non-droppable (must be consumed exactly once)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FnKind {
    Normal,
    Reversible, // Janus-style bijective statements (`^=`, `+=`, `-=`, odd `*=`, `swap`); synthesizes `inv_<name>`
    Consume,    // Explicitly consumes/destructures `linear` struct parameters
    Init,       // Initialization function allowed to populate `table buffer` segments
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BufferSegment {
    State,
    Input,
    Table,
    Output,
    Scratch,
}

impl BufferSegment {
    pub fn as_str(&self) -> &'static str {
        match self {
            BufferSegment::State => "state",
            BufferSegment::Input => "input",
            BufferSegment::Table => "table",
            BufferSegment::Output => "output",
            BufferSegment::Scratch => "scratch",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RevOpKind {
    XorEq,
    AddEq,
    SubEq,
    MulEq,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Type {
    I32,
    I64,
    V128,
    U8,
    U16,
    Fix16, // Auto-widening Q16 fixed-point: `a * b` lowers to `i32((i64(a) * i64(b)) >> 16)`
    Void,
    Struct(String),
    Ref(Box<Type>),      // Read-only borrow `&T`
    RefMut(Box<Type>),   // Exclusive mutable borrow `&mut T`
    Slice(Box<Type>),    // Read-only typed buffer slice `&[T]` (lowers to i32 base address)
    SliceMut(Box<Type>), // Exclusive mutable typed buffer slice `&mut [T]` (lowers to i32 base address)
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct StructDef {
    pub ownership: Ownership,
    pub name: String,
    pub fields: Vec<(String, Type)>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct EnumVariant {
    pub name: String,
    pub fields: Vec<Type>,
}

#[derive(Debug, Clone)]
pub struct EnumDef {
    pub ownership: Ownership,
    pub name: String,
    pub variants: Vec<EnumVariant>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct MatchArm {
    pub enum_name: String,
    pub variant: String,
    pub bindings: Vec<String>,
    pub body: Block,
}

#[derive(Debug, Clone)]
pub struct ConstDef {
    pub name: String,
    pub ty: Type,
    pub expr: Expr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct BufferDef {
    pub segment: BufferSegment,
    pub name: String,
    pub dims: Vec<Expr>,
    pub elem_ty: Type,
    pub align: Option<u32>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    ShrS, // >>  (signed arithmetic shift right)
    ShrU, // >>> (unsigned logical shift right)
    Eq,
    Ne,
    LtS,
    LeS,
    GtS,
    GeS,
    LogAnd,
    LogOr,
}

#[derive(Debug, Clone)]
pub enum Expr {
    Int(i64),
    Var(String),
    Neg(Box<Expr>),
    Ref(Box<Expr>),    // &x (shared read-only borrow)
    RefMut(Box<Expr>), // &mut x (exclusive mutable borrow)
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
    StructLit(String, Vec<(String, Expr)>),
    EnumLit(String, String, Vec<Expr>),
    Field(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    IfExpr {
        cond: Box<Expr>,
        then_blk: Block,
        else_blk: Block,
    },
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
    },
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Let {
        name: String,
        ty: Option<Type>,
        expr: Expr,
    },
    Assign {
        name: String,
        expr: Expr,
    },
    AssignPlace {
        target: Expr,
        expr: Expr,
    },
    RevOp {
        op: RevOpKind,
        target: Expr,
        rhs: Expr,
    },
    Swap {
        a: Expr,
        b: Expr,
    },
    If {
        cond: Expr,
        then_blk: Block,
        else_blk: Option<Block>,
    },
    While {
        cond: Expr,
        body: Block,
        unroll: Option<u32>,
    },
    Break,
    Return(Option<Expr>),
    ExprStmt(Expr),
}

#[derive(Debug, Clone)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub tail: Option<Box<Expr>>,
}

#[derive(Debug, Clone)]
pub struct FnDef {
    pub exported: bool,
    pub inline_hint: bool,
    pub kind: FnKind,
    pub name: String,
    pub params: Vec<(String, Type)>,
    pub ret: Type,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone, Default)]
pub struct Program {
    pub imports: Vec<String>,
    pub memory_pages: Option<u32>,
    pub consts: Vec<ConstDef>,
    pub buffers: Vec<BufferDef>,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    pub fns: Vec<FnDef>,
}
