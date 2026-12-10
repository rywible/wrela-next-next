//! Lexer and recursive-descent parser for `.Wrela` source files.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::ast::*;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Ident(String),
    Int(i64),
    Str(String),
    Use,
    Memory,
    Const,
    Buffer,
    Linear,
    Affine,
    Struct,
    Enum,
    Match,
    Inline,
    Fn,
    Export,
    Let,
    Mut,
    If,
    Else,
    While,
    Break,
    Return,
    At,
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Colon,
    ColonColon,
    Semi,
    Dot,
    Arrow,
    FatArrow,
    Eq,
    PlusEq,
    MinusEq,
    CaretEq,
    StarEq,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    AmpAmp,
    PipePipe,
    Plus,
    Minus,
    Star,
    Amp,
    Pipe,
    Caret,
    Shl,
    ShrS,
    ShrU,
    Eof,
}

#[derive(Debug, Clone)]
struct SpannedTok {
    tok: Tok,
    line: u32,
    col: u32,
}

fn lex(src: &str, file: &str) -> Result<Vec<SpannedTok>, String> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut line: u32 = 1;
    let mut col: u32 = 1;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i] as char;
        if c == '\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        if c.is_ascii_whitespace() {
            i += 1;
            col += 1;
            continue;
        }
        if c == '/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
                col += 1;
            }
            continue;
        }
        let tok_line = line;
        let tok_col = col;
        if c == '/' || c == '%' {
            return Err(format!(
                "{file}:{tok_line}:{tok_col}: integer-only rule violation: operator '{c}' (division/remainder) is forbidden in Wrela; use shifts or reciprocal fixed-point math"
            ));
        }
        if c == '"' {
            i += 1;
            col += 1;
            let start = i;
            while i < b.len() && b[i] != b'"' {
                if b[i] == b'\n' {
                    line += 1;
                    col = 1;
                } else {
                    col += 1;
                }
                i += 1;
            }
            if i >= b.len() {
                return Err(format!("{file}:{tok_line}:{tok_col}: unterminated string literal"));
            }
            out.push(SpannedTok {
                tok: Tok::Str(src[start..i].to_string()),
                line: tok_line,
                col: tok_col,
            });
            i += 1;
            col += 1;
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            if c == '0' && i + 1 < b.len() && (b[i + 1] == b'x' || b[i + 1] == b'X') {
                i += 2;
                col += 2;
                let hstart = i;
                while i < b.len() && (b[i].is_ascii_hexdigit() || b[i] == b'_') {
                    i += 1;
                    col += 1;
                }
                let raw: String = src[hstart..i].chars().filter(|&ch| ch != '_').collect();
                let v = u64::from_str_radix(&raw, 16)
                    .map_err(|e| format!("{file}:{tok_line}:{tok_col}: bad hex literal '0x{raw}': {e}"))?;
                out.push(SpannedTok {
                    tok: Tok::Int(v as i64),
                    line: tok_line,
                    col: tok_col,
                });
                continue;
            }
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'_') {
                i += 1;
                col += 1;
            }
            if i < b.len() && b[i] == b'.' {
                return Err(format!(
                    "{file}:{tok_line}:{tok_col}: integer-only rule violation: floating-point literal near '{}' is forbidden in Wrela; use fixed-point integers",
                    &src[start..=(i.min(b.len() - 1))]
                ));
            }
            let raw: String = src[start..i].chars().filter(|&ch| ch != '_').collect();
            let v: i64 = raw
                .parse()
                .map_err(|e| format!("{file}:{tok_line}:{tok_col}: bad integer '{raw}': {e}"))?;
            out.push(SpannedTok {
                tok: Tok::Int(v),
                line: tok_line,
                col: tok_col,
            });
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
                col += 1;
            }
            let s = &src[start..i];
            let tok = match s {
                "use" => Tok::Use,
                "memory" => Tok::Memory,
                "const" => Tok::Const,
                "buffer" => Tok::Buffer,
                "linear" => Tok::Linear,
                "affine" => Tok::Affine,
                "struct" => Tok::Struct,
                "enum" => Tok::Enum,
                "match" => Tok::Match,
                "inline" => Tok::Inline,
                "fn" => Tok::Fn,
                "export" => Tok::Export,
                "let" => Tok::Let,
                "mut" => Tok::Mut,
                "if" => Tok::If,
                "else" => Tok::Else,
                "while" => Tok::While,
                "break" => Tok::Break,
                "return" => Tok::Return,
                _ => Tok::Ident(s.to_string()),
            };
            out.push(SpannedTok {
                tok,
                line: tok_line,
                col: tok_col,
            });
            continue;
        }
        let next = b.get(i + 1).copied().unwrap_or(0) as char;
        let next2 = b.get(i + 2).copied().unwrap_or(0) as char;
        let (tok, adv) = match c {
            '@' => (Tok::At, 1),
            '{' => (Tok::LBrace, 1),
            '}' => (Tok::RBrace, 1),
            '(' => (Tok::LParen, 1),
            ')' => (Tok::RParen, 1),
            '[' => (Tok::LBracket, 1),
            ']' => (Tok::RBracket, 1),
            ',' => (Tok::Comma, 1),
            ':' if next == ':' => (Tok::ColonColon, 2),
            ':' => (Tok::Colon, 1),
            ';' => (Tok::Semi, 1),
            '.' => (Tok::Dot, 1),
            '*' if next == '=' => (Tok::StarEq, 2),
            '*' => (Tok::Star, 1),
            '^' if next == '=' => (Tok::CaretEq, 2),
            '^' => (Tok::Caret, 1),
            '=' if next == '=' => (Tok::EqEq, 2),
            '=' if next == '>' => (Tok::FatArrow, 2),
            '=' => (Tok::Eq, 1),
            '!' if next == '=' => (Tok::BangEq, 2),
            '+' if next == '=' => (Tok::PlusEq, 2),
            '+' => (Tok::Plus, 1),
            '-' if next == '>' => (Tok::Arrow, 2),
            '-' if next == '=' => (Tok::MinusEq, 2),
            '-' => (Tok::Minus, 1),
            '&' if next == '&' => (Tok::AmpAmp, 2),
            '&' => (Tok::Amp, 1),
            '|' if next == '|' => (Tok::PipePipe, 2),
            '|' => (Tok::Pipe, 1),
            '<' if next == '<' => (Tok::Shl, 2),
            '<' if next == '=' => (Tok::Le, 2),
            '<' => (Tok::Lt, 1),
            '>' if next == '>' && next2 == '>' => (Tok::ShrU, 3),
            '>' if next == '>' => (Tok::ShrS, 2),
            '>' if next == '=' => (Tok::Ge, 2),
            '>' => (Tok::Gt, 1),
            _ => return Err(format!("{file}:{tok_line}:{tok_col}: unexpected character '{c}'")),
        };
        out.push(SpannedTok {
            tok,
            line: tok_line,
            col: tok_col,
        });
        i += adv;
        col += adv as u32;
    }
    out.push(SpannedTok {
        tok: Tok::Eof,
        line,
        col,
    });
    Ok(out)
}

struct Parser {
    toks: Vec<SpannedTok>,
    pos: usize,
    file: String,
}

impl Parser {
    fn cur_span(&self) -> Span {
        let st = &self.toks[self.pos];
        Span::new(self.file.clone(), st.line, st.col)
    }
    fn loc(&self) -> String {
        let st = &self.toks[self.pos];
        format!("{}:{}:{}", self.file, st.line, st.col)
    }
    fn err_at(&self, line: u32, col: u32, msg: impl std::fmt::Display) -> String {
        format!("{}:{}:{}: {msg}", self.file, line, col)
    }
    fn peek(&self) -> &Tok {
        &self.toks[self.pos].tok
    }
    fn peek2(&self) -> &Tok {
        self.toks.get(self.pos + 1).map(|t| &t.tok).unwrap_or(&Tok::Eof)
    }
    fn peek3(&self) -> &Tok {
        self.toks.get(self.pos + 2).map(|t| &t.tok).unwrap_or(&Tok::Eof)
    }
    fn bump_spanned(&mut self) -> SpannedTok {
        let t = self.toks[self.pos].clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }
    fn bump(&mut self) -> Tok {
        self.bump_spanned().tok
    }
    fn expect(&mut self, want: Tok) -> Result<(), String> {
        let got = self.bump_spanned();
        if got.tok == want {
            Ok(())
        } else {
            Err(self.err_at(got.line, got.col, format!("expected {:?}, got {:?}", want, got.tok)))
        }
    }
    fn expect_ident(&mut self) -> Result<String, String> {
        let got = self.bump_spanned();
        match got.tok {
            Tok::Ident(s) => Ok(s),
            other => Err(self.err_at(got.line, got.col, format!("expected identifier, got {:?}", other))),
        }
    }

    fn parse_type(&mut self) -> Result<Type, String> {
        if *self.peek() == Tok::Amp {
            self.bump();
            let is_mut = if *self.peek() == Tok::Mut {
                self.bump();
                true
            } else {
                false
            };
            if *self.peek() == Tok::LBracket {
                self.bump();
                let elem = self.parse_type()?;
                self.expect(Tok::RBracket)?;
                return Ok(if is_mut {
                    Type::SliceMut(Box::new(elem))
                } else {
                    Type::Slice(Box::new(elem))
                });
            }
            let inner = self.parse_type()?;
            return Ok(if is_mut {
                Type::RefMut(Box::new(inner))
            } else {
                Type::Ref(Box::new(inner))
            });
        }
        let st = self.bump_spanned();
        let name = match st.tok {
            Tok::Ident(s) => s,
            other => return Err(self.err_at(st.line, st.col, format!("expected type name, got {:?}", other))),
        };
        match name.as_str() {
            "i32" | "u32" | "q16" | "q14" | "q8" => Ok(Type::I32),
            "fix16" => Ok(Type::Fix16),
            "u8" => Ok(Type::U8),
            "u16" => Ok(Type::U16),
            "i64" | "u64" => Ok(Type::I64),
            "v128" | "i32x4" | "u16x8" => Ok(Type::V128),
            "void" => Ok(Type::Void),
            "f32" | "f64" => Err(self.err_at(
                st.line,
                st.col,
                format!("integer-only rule violation: floating-point type '{name}' is forbidden in Wrela"),
            )),
            _ => Ok(Type::Struct(name)),
        }
    }

    fn parse_program(&mut self) -> Result<Program, String> {
        let mut prog = Program::default();
        while *self.peek() != Tok::Eof {
            let item_span = self.cur_span();
            let mut pending_align: Option<u32> = None;
            let mut pending_kind = FnKind::Normal;
            while *self.peek() == Tok::At {
                self.bump();
                let attr_loc = self.loc();
                let attr = self.expect_ident()?;
                match attr.as_str() {
                    "align" => {
                        self.expect(Tok::LParen)?;
                        let tok = self.bump_spanned();
                        match tok.tok {
                            Tok::Int(n) if n > 0 => pending_align = Some(n as u32),
                            other => {
                                return Err(self.err_at(
                                    tok.line,
                                    tok.col,
                                    format!("expected positive int in @align, got {:?}", other),
                                ));
                            }
                        }
                        self.expect(Tok::RParen)?;
                    }
                    "reversible" => {
                        pending_kind = FnKind::Reversible;
                    }
                    "consume" => {
                        pending_kind = FnKind::Consume;
                    }
                    "init" => {
                        pending_kind = FnKind::Init;
                    }
                    other => {
                        return Err(format!("{attr_loc}: unknown attribute '@{other}'"));
                    }
                }
            }

            match self.peek() {
                Tok::Use => {
                    self.bump();
                    let tok = self.bump_spanned();
                    match tok.tok {
                        Tok::Str(p) => {
                            self.expect(Tok::Semi)?;
                            prog.imports.push(p);
                        }
                        other => {
                            return Err(self.err_at(
                                tok.line,
                                tok.col,
                                format!("expected string path after use, got {:?}", other),
                            ));
                        }
                    }
                }
                Tok::Memory => {
                    self.bump();
                    let tok = self.bump_spanned();
                    match tok.tok {
                        Tok::Int(pages) if pages > 0 => {
                            self.expect(Tok::Semi)?;
                            prog.memory_pages = Some(pages as u32);
                        }
                        other => {
                            return Err(self.err_at(
                                tok.line,
                                tok.col,
                                format!("expected positive page count after memory, got {:?}", other),
                            ));
                        }
                    }
                }
                Tok::Const => {
                    self.bump();
                    let name = self.expect_ident()?;
                    self.expect(Tok::Colon)?;
                    let ty = self.parse_type()?;
                    self.expect(Tok::Eq)?;
                    let expr = self.parse_expr()?;
                    self.expect(Tok::Semi)?;
                    prog.consts.push(ConstDef { name, ty, expr, span: item_span });
                }
                Tok::Ident(seg_kw)
                    if *self.peek2() == Tok::Buffer
                        && matches!(
                            seg_kw.as_str(),
                            "state" | "input" | "table" | "output" | "scratch"
                        ) =>
                {
                    let seg = match seg_kw.as_str() {
                        "state" => BufferSegment::State,
                        "input" => BufferSegment::Input,
                        "table" => BufferSegment::Table,
                        "output" => BufferSegment::Output,
                        "scratch" => BufferSegment::Scratch,
                        _ => unreachable!(),
                    };
                    self.bump(); // segment keyword
                    self.bump(); // buffer
                    let name = self.expect_ident()?;
                    let mut dims = Vec::new();
                    while *self.peek() == Tok::LBracket {
                        self.bump();
                        dims.push(self.parse_expr()?);
                        self.expect(Tok::RBracket)?;
                    }
                    self.expect(Tok::Colon)?;
                    let elem_ty = self.parse_type()?;
                    self.expect(Tok::Semi)?;
                    prog.buffers.push(BufferDef {
                        segment: seg,
                        name,
                        dims,
                        elem_ty,
                        align: pending_align,
                        span: item_span,
                    });
                }
                Tok::Buffer => {
                    self.bump();
                    let name = self.expect_ident()?;
                    let mut dims = Vec::new();
                    while *self.peek() == Tok::LBracket {
                        self.bump();
                        dims.push(self.parse_expr()?);
                        self.expect(Tok::RBracket)?;
                    }
                    self.expect(Tok::Colon)?;
                    let elem_ty = self.parse_type()?;
                    self.expect(Tok::Semi)?;
                    prog.buffers.push(BufferDef {
                        segment: BufferSegment::Scratch,
                        name,
                        dims,
                        elem_ty,
                        align: pending_align,
                        span: item_span,
                    });
                }
                Tok::Linear | Tok::Affine | Tok::Struct | Tok::Enum => {
                    let ownership = match self.peek() {
                        Tok::Linear => {
                            self.bump();
                            Ownership::Linear
                        }
                        Tok::Affine => {
                            self.bump();
                            Ownership::Affine
                        }
                        _ => Ownership::Copy,
                    };
                    if *self.peek() == Tok::Enum {
                        self.bump();
                        let name = self.expect_ident()?;
                        self.expect(Tok::LBrace)?;
                        let mut variants = Vec::new();
                        while *self.peek() != Tok::RBrace {
                            let vname = self.expect_ident()?;
                            let mut fields = Vec::new();
                            if *self.peek() == Tok::LParen {
                                self.bump();
                                while *self.peek() != Tok::RParen {
                                    fields.push(self.parse_type()?);
                                    if *self.peek() == Tok::Comma {
                                        self.bump();
                                    }
                                }
                                self.expect(Tok::RParen)?;
                            }
                            variants.push(EnumVariant {
                                name: vname,
                                fields,
                            });
                            if *self.peek() == Tok::Comma {
                                self.bump();
                            }
                        }
                        self.expect(Tok::RBrace)?;
                        prog.enums.push(EnumDef {
                            ownership,
                            name,
                            variants,
                            span: item_span,
                        });
                    } else {
                        self.expect(Tok::Struct)?;
                        let name = self.expect_ident()?;
                        self.expect(Tok::LBrace)?;
                        let mut fields = Vec::new();
                        while *self.peek() != Tok::RBrace {
                            let fname = self.expect_ident()?;
                            self.expect(Tok::Colon)?;
                            let fty = self.parse_type()?;
                            fields.push((fname, fty));
                            if *self.peek() == Tok::Comma {
                                self.bump();
                            }
                        }
                        self.expect(Tok::RBrace)?;
                        prog.structs.push(StructDef {
                            ownership,
                            name,
                            fields,
                            span: item_span,
                        });
                    }
                }
                Tok::Export | Tok::Inline | Tok::Fn => {
                    let mut exported = false;
                    let mut inline_hint = false;
                    loop {
                        if *self.peek() == Tok::Export {
                            self.bump();
                            exported = true;
                        } else if *self.peek() == Tok::Inline {
                            self.bump();
                            inline_hint = true;
                        } else {
                            break;
                        }
                    }
                    self.expect(Tok::Fn)?;
                    let name = self.expect_ident()?;
                    self.expect(Tok::LParen)?;
                    let mut params = Vec::new();
                    while *self.peek() != Tok::RParen {
                        let pname = self.expect_ident()?;
                        self.expect(Tok::Colon)?;
                        let pty = self.parse_type()?;
                        params.push((pname, pty));
                        if *self.peek() == Tok::Comma {
                            self.bump();
                        }
                    }
                    self.expect(Tok::RParen)?;
                    let ret = if *self.peek() == Tok::Arrow {
                        self.bump();
                        self.parse_type()?
                    } else {
                        Type::Void
                    };
                    let body = self.parse_block()?;
                    prog.fns.push(FnDef {
                        exported,
                        inline_hint,
                        kind: pending_kind,
                        name,
                        params,
                        ret,
                        body,
                        span: item_span,
                    });
                }
                other => {
                    return Err(format!(
                        "{}: unexpected top-level token {:?}",
                        self.loc(), other
                    ));
                }
            }
        }
        Ok(prog)
    }

    fn parse_block(&mut self) -> Result<Block, String> {
        self.expect(Tok::LBrace)?;
        let mut stmts = Vec::new();
        let mut tail = None;
        while *self.peek() != Tok::RBrace {
            match self.peek() {
                Tok::Let => {
                    self.bump();
                    if *self.peek() == Tok::Mut {
                        self.bump();
                    }
                    let name = self.expect_ident()?;
                    let ty = if *self.peek() == Tok::Colon {
                        self.bump();
                        Some(self.parse_type()?)
                    } else {
                        None
                    };
                    self.expect(Tok::Eq)?;
                    let expr = self.parse_expr()?;
                    self.expect(Tok::Semi)?;
                    stmts.push(Stmt::Let { name, ty, expr });
                }
                Tok::At => {
                    self.bump();
                    let attr_loc = self.loc();
                    let attr = self.expect_ident()?;
                    match attr.as_str() {
                        "unroll" => {
                            self.expect(Tok::LParen)?;
                            let tok = self.bump_spanned();
                            let factor = match tok.tok {
                                Tok::Int(n) if (2..=16).contains(&n) => n as u32,
                                other => {
                                    return Err(self.err_at(
                                        tok.line,
                                        tok.col,
                                        format!("@unroll expects constant 2..16, got {:?}", other),
                                    ));
                                }
                            };
                            self.expect(Tok::RParen)?;
                            self.expect(Tok::While)?;
                            let cond = self.parse_expr()?;
                            let body = self.parse_block()?;
                            stmts.push(Stmt::While {
                                cond,
                                body,
                                unroll: Some(factor),
                            });
                        }
                        other => {
                            return Err(format!(
                                "{attr_loc}: unknown statement attribute '@{other}'"
                            ));
                        }
                    }
                }
                Tok::While => {
                    self.bump();
                    let cond = self.parse_expr()?;
                    let body = self.parse_block()?;
                    stmts.push(Stmt::While {
                        cond,
                        body,
                        unroll: None,
                    });
                }
                Tok::Break => {
                    self.bump();
                    self.expect(Tok::Semi)?;
                    stmts.push(Stmt::Break);
                }
                Tok::Return => {
                    self.bump();
                    if *self.peek() == Tok::Semi {
                        self.bump();
                        stmts.push(Stmt::Return(None));
                    } else {
                        let e = self.parse_expr()?;
                        self.expect(Tok::Semi)?;
                        stmts.push(Stmt::Return(Some(e)));
                    }
                }
                Tok::If => {
                    let (cond, then_blk, else_blk) = self.parse_if_parts()?;
                    if *self.peek() == Tok::RBrace
                        && else_blk.is_some()
                        && then_blk.tail.is_some()
                    {
                        tail = Some(Box::new(Expr::IfExpr {
                            cond: Box::new(cond),
                            then_blk,
                            else_blk: else_blk.unwrap(),
                        }));
                        break;
                    } else {
                        if *self.peek() == Tok::Semi {
                            self.bump();
                        }
                        stmts.push(Stmt::If {
                            cond,
                            then_blk,
                            else_blk,
                        });
                    }
                }
                Tok::Match => {
                    let m = self.parse_match_expr()?;
                    if *self.peek() == Tok::RBrace {
                        let has_val = match &m {
                            Expr::Match { arms, .. } => {
                                arms.first().map(|a| a.body.tail.is_some()).unwrap_or(false)
                            }
                            _ => false,
                        };
                        if has_val {
                            tail = Some(Box::new(m));
                            break;
                        }
                    }
                    if *self.peek() == Tok::Semi {
                        self.bump();
                    }
                    stmts.push(Stmt::ExprStmt(m));
                }
                _ => {
                    let lhs = self.parse_expr()?;
                    if matches!(
                        self.peek(),
                        Tok::Eq | Tok::PlusEq | Tok::MinusEq | Tok::CaretEq | Tok::StarEq
                    ) {
                        let op = self.bump();
                        let rhs = self.parse_expr()?;
                        self.expect(Tok::Semi)?;
                        match op {
                            Tok::Eq => {
                                if let Expr::Var(name) = lhs {
                                    stmts.push(Stmt::Assign { name, expr: rhs });
                                } else {
                                    stmts.push(Stmt::AssignPlace {
                                        target: lhs,
                                        expr: rhs,
                                    });
                                }
                            }
                            Tok::PlusEq => stmts.push(Stmt::RevOp {
                                op: RevOpKind::AddEq,
                                target: lhs,
                                rhs,
                            }),
                            Tok::MinusEq => stmts.push(Stmt::RevOp {
                                op: RevOpKind::SubEq,
                                target: lhs,
                                rhs,
                            }),
                            Tok::CaretEq => stmts.push(Stmt::RevOp {
                                op: RevOpKind::XorEq,
                                target: lhs,
                                rhs,
                            }),
                            Tok::StarEq => stmts.push(Stmt::RevOp {
                                op: RevOpKind::MulEq,
                                target: lhs,
                                rhs,
                            }),
                            _ => unreachable!(),
                        }
                    } else if *self.peek() == Tok::Semi {
                        self.bump();
                        if let Expr::Call(ref nm, ref args) = lhs {
                            if nm == "swap" && args.len() == 2 {
                                stmts.push(Stmt::Swap {
                                    a: args[0].clone(),
                                    b: args[1].clone(),
                                });
                                continue;
                            }
                        }
                        stmts.push(Stmt::ExprStmt(lhs));
                    } else {
                        tail = Some(Box::new(lhs));
                        break;
                    }
                }
            }
        }
        self.expect(Tok::RBrace)?;
        Ok(Block { stmts, tail })
    }

    fn parse_if_parts(&mut self) -> Result<(Expr, Block, Option<Block>), String> {
        self.expect(Tok::If)?;
        let cond = self.parse_expr()?;
        let then_blk = self.parse_block()?;
        let else_blk = if *self.peek() == Tok::Else {
            self.bump();
            if *self.peek() == Tok::If {
                let (c2, t2, e2) = self.parse_if_parts()?;
                if e2.is_some() && t2.tail.is_some() {
                    Some(Block {
                        stmts: vec![],
                        tail: Some(Box::new(Expr::IfExpr {
                            cond: Box::new(c2),
                            then_blk: t2,
                            else_blk: e2.unwrap(),
                        })),
                    })
                } else {
                    Some(Block {
                        stmts: vec![Stmt::If {
                            cond: c2,
                            then_blk: t2,
                            else_blk: e2,
                        }],
                        tail: None,
                    })
                }
            } else {
                Some(self.parse_block()?)
            }
        } else {
            None
        };
        Ok((cond, then_blk, else_blk))
    }

    fn parse_match_expr(&mut self) -> Result<Expr, String> {
        self.expect(Tok::Match)?;
        let scrutinee = self.parse_expr()?;
        self.expect(Tok::LBrace)?;
        let mut arms = Vec::new();
        while *self.peek() != Tok::RBrace {
            let enum_name = self.expect_ident()?;
            self.expect(Tok::ColonColon)?;
            let variant = self.expect_ident()?;
            let mut bindings = Vec::new();
            if *self.peek() == Tok::LParen {
                self.bump();
                while *self.peek() != Tok::RParen {
                    bindings.push(self.expect_ident()?);
                    if *self.peek() == Tok::Comma {
                        self.bump();
                    }
                }
                self.expect(Tok::RParen)?;
            }
            self.expect(Tok::FatArrow)?;
            let body = if *self.peek() == Tok::LBrace {
                self.parse_block()?
            } else {
                let e = self.parse_expr()?;
                Block {
                    stmts: vec![],
                    tail: Some(Box::new(e)),
                }
            };
            if *self.peek() == Tok::Comma {
                self.bump();
            }
            arms.push(MatchArm {
                enum_name,
                variant,
                bindings,
                body,
            });
        }
        self.expect(Tok::RBrace)?;
        Ok(Expr::Match {
            scrutinee: Box::new(scrutinee),
            arms,
        })
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        if *self.peek() == Tok::If {
            let if_loc = self.loc();
            let (cond, then_blk, else_blk) = self.parse_if_parts()?;
            let eb = else_blk
                .ok_or_else(|| format!("{if_loc}: if expression requires else branch"))?;
            return Ok(Expr::IfExpr {
                cond: Box::new(cond),
                then_blk,
                else_blk: eb,
            });
        }
        if *self.peek() == Tok::Match {
            return self.parse_match_expr();
        }
        self.parse_log_or()
    }

    fn parse_log_or(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_log_and()?;
        while *self.peek() == Tok::PipePipe {
            self.bump();
            let rhs = self.parse_log_and()?;
            lhs = Expr::Bin(BinOp::LogOr, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_log_and(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_cmp()?;
        while *self.peek() == Tok::AmpAmp {
            self.bump();
            let rhs = self.parse_cmp()?;
            lhs = Expr::Bin(BinOp::LogAnd, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bit_or()?;
        loop {
            let op = match self.peek() {
                Tok::EqEq => BinOp::Eq,
                Tok::BangEq => BinOp::Ne,
                Tok::Lt => BinOp::LtS,
                Tok::Le => BinOp::LeS,
                Tok::Gt => BinOp::GtS,
                Tok::Ge => BinOp::GeS,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_bit_or()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_bit_or(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bit_xor()?;
        while *self.peek() == Tok::Pipe {
            self.bump();
            let rhs = self.parse_bit_xor()?;
            lhs = Expr::Bin(BinOp::Or, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_bit_xor(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bit_and()?;
        while *self.peek() == Tok::Caret {
            self.bump();
            let rhs = self.parse_bit_and()?;
            lhs = Expr::Bin(BinOp::Xor, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_bit_and(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_shift()?;
        while *self.peek() == Tok::Amp {
            self.bump();
            let rhs = self.parse_shift()?;
            lhs = Expr::Bin(BinOp::And, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Tok::Shl => BinOp::Shl,
                Tok::ShrS => BinOp::ShrS,
                Tok::ShrU => BinOp::ShrU,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_add()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_mul()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary()?;
        while *self.peek() == Tok::Star {
            self.bump();
            let rhs = self.parse_unary()?;
            lhs = Expr::Bin(BinOp::Mul, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        if *self.peek() == Tok::Amp {
            self.bump();
            if *self.peek() == Tok::Mut {
                self.bump();
                let e = self.parse_unary()?;
                return Ok(Expr::RefMut(Box::new(e)));
            }
            let e = self.parse_unary()?;
            return Ok(Expr::Ref(Box::new(e)));
        }
        if *self.peek() == Tok::Minus {
            self.bump();
            if let Tok::Int(v) = *self.peek() {
                self.bump();
                return Ok(Expr::Int(v.wrapping_neg()));
            }
            let e = self.parse_unary()?;
            return Ok(Expr::Neg(Box::new(e)));
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut e = self.parse_atom()?;
        loop {
            if *self.peek() == Tok::Dot {
                self.bump();
                let field = self.expect_ident()?;
                e = Expr::Field(Box::new(e), field);
            } else if *self.peek() == Tok::LBracket {
                self.bump();
                let idx = self.parse_expr()?;
                self.expect(Tok::RBracket)?;
                e = Expr::Index(Box::new(e), Box::new(idx));
            } else {
                break;
            }
        }
        Ok(e)
    }

    fn parse_atom(&mut self) -> Result<Expr, String> {
        let st = self.bump_spanned();
        match st.tok {
            Tok::Int(v) => Ok(Expr::Int(v)),
            Tok::LParen => {
                let e = self.parse_expr()?;
                self.expect(Tok::RParen)?;
                Ok(e)
            }
            Tok::Ident(name) => {
                if *self.peek() == Tok::ColonColon {
                    self.bump();
                    let variant = self.expect_ident()?;
                    let mut args = Vec::new();
                    if *self.peek() == Tok::LParen {
                        self.bump();
                        while *self.peek() != Tok::RParen {
                            args.push(self.parse_expr()?);
                            if *self.peek() == Tok::Comma {
                                self.bump();
                            }
                        }
                        self.expect(Tok::RParen)?;
                    }
                    Ok(Expr::EnumLit(name, variant, args))
                } else if *self.peek() == Tok::LParen {
                    self.bump();
                    let mut args = Vec::new();
                    while *self.peek() != Tok::RParen {
                        args.push(self.parse_expr()?);
                        if *self.peek() == Tok::Comma {
                            self.bump();
                        }
                    }
                    self.expect(Tok::RParen)?;
                    Ok(Expr::Call(name, args))
                } else if *self.peek() == Tok::LBrace
                    && matches!(self.peek2(), Tok::Ident(_))
                    && *self.peek3() == Tok::Colon
                {
                    self.bump();
                    let mut fields = Vec::new();
                    while *self.peek() != Tok::RBrace {
                        let fname = self.expect_ident()?;
                        self.expect(Tok::Colon)?;
                        let fval = self.parse_expr()?;
                        fields.push((fname, fval));
                        if *self.peek() == Tok::Comma {
                            self.bump();
                        }
                    }
                    self.expect(Tok::RBrace)?;
                    Ok(Expr::StructLit(name, fields))
                } else {
                    Ok(Expr::Var(name))
                }
            }
            other => Err(self.err_at(st.line, st.col, format!("unexpected token in expr: {:?}", other))),
        }
    }
}

pub fn parse_source(src: &str, name: &str) -> Result<Program, String> {
    let toks = lex(src, name)?;
    let mut parser = Parser {
        toks,
        pos: 0,
        file: name.to_string(),
    };
    parser.parse_program()
}

pub fn load_program(entry_path: &Path) -> Result<Program, String> {
    let mut visited = HashSet::new();
    let mut combined = Program::default();
    load_rec(entry_path, &mut visited, &mut combined)?;
    Ok(combined)
}

fn load_rec(
    path: &Path,
    visited: &mut HashSet<PathBuf>,
    combined: &mut Program,
) -> Result<(), String> {
    let canon = fs::canonicalize(path)
        .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    if !visited.insert(canon.clone()) {
        return Ok(());
    }
    let src = fs::read_to_string(&canon)
        .map_err(|e| format!("failed to read {}: {e}", canon.display()))?;
    let prog = parse_source(&src, &canon.display().to_string())?;

    let dir = canon.parent().unwrap_or_else(|| Path::new("."));
    for imp in &prog.imports {
        load_rec(&dir.join(imp), visited, combined)?;
    }
    if prog.memory_pages.is_some() {
        combined.memory_pages = prog.memory_pages;
    }
    combined.consts.extend(prog.consts);
    combined.buffers.extend(prog.buffers);
    combined.structs.extend(prog.structs);
    combined.enums.extend(prog.enums);
    combined.fns.extend(prog.fns);
    Ok(())
}

fn normalize_virtual_path(base_file: &str, rel_import: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    if let Some((dir, _)) = base_file.rsplit_once('/') {
        for p in dir.split('/') {
            if !p.is_empty() && p != "." {
                parts.push(p);
            }
        }
    }
    for p in rel_import.split('/') {
        match p {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

/// Parse and resolve `use "..."` imports completely in memory using a virtual filesystem map.
pub fn load_program_in_memory(
    entry_name: &str,
    entry_src: &str,
    vfs: &HashMap<String, String>,
) -> Result<Program, String> {
    let mut visited = HashSet::new();
    let mut combined = Program::default();

    fn load_mem_rec(
        vpath: &str,
        src: &str,
        vfs: &HashMap<String, String>,
        visited: &mut HashSet<String>,
        combined: &mut Program,
    ) -> Result<(), String> {
        if !visited.insert(vpath.to_string()) {
            return Ok(());
        }
        let prog = parse_source(src, vpath)?;
        for imp in &prog.imports {
            let norm = normalize_virtual_path(vpath, imp);
            let resolved = if let Some(s) = vfs.get(&norm) {
                (norm, s.as_str())
            } else if let Some(s) = vfs.get(imp) {
                (imp.clone(), s.as_str())
            } else if let Some(basename) = imp.rsplit('/').next() {
                if let Some(s) = vfs.get(basename) {
                    (basename.to_string(), s.as_str())
                } else {
                    return Err(format!(
                        "{vpath}: unresolved in-memory import '{imp}' (tried '{norm}', '{imp}', '{basename}')"
                    ));
                }
            } else {
                return Err(format!("{vpath}: unresolved in-memory import '{imp}'"));
            };
            load_mem_rec(&resolved.0, resolved.1, vfs, visited, combined)?;
        }
        if prog.memory_pages.is_some() {
            combined.memory_pages = prog.memory_pages;
        }
        combined.consts.extend(prog.consts);
        combined.buffers.extend(prog.buffers);
        combined.structs.extend(prog.structs);
        combined.enums.extend(prog.enums);
        combined.fns.extend(prog.fns);
        Ok(())
    }

    load_mem_rec(entry_name, entry_src, vfs, &mut visited, &mut combined)?;
    Ok(combined)
}
