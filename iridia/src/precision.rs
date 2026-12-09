//! Immutable DXBC source inventory and module-local precision producer receipts.
#![allow(missing_docs)]
use dxbc_reader::decode::Instruction;
use naga::{Expression, Handle};
use std::sync::Arc;

pub const RECEIPT_REVISION: u32 = 17;
mod modifier849b;
pub use modifier849b::*;
mod round_ni849;
mod compare865;
mod frac865d;
mod max865e;
mod tolerance865c;
mod sat865d;
pub use sat865d::*;
pub use tolerance865c::*;
pub use max865e::*;
pub use frac865d::*;
pub use compare865::*;
pub use round_ni849::*;
mod sample648;
pub use sample648::*;
mod raw582;
pub use raw582::*;
mod bits;
pub use bits::*;
mod unary;
pub use unary::*;
mod exact;
pub mod exact_eval;
pub use exact::*;
mod scope1204;
mod transform;
pub use transform::*;
pub const POLICY_REVISION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecisionReason {
    RefactoringAllowed,
    ExplicitMask,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProducerRole {
    SampleExplicitLod648,
    RawLoad582,
    RegisterCopy,
    LogicalShift,
    Exp2Scalar,
    /// Precise `round_ni`: one f32 Floor producer over every written lane.
    RoundNi,
    /// Precise `lt`: one controlled f32 Less over every written lane, on flushed operands.
    CompareLess,
    /// Precise `movc`: one uncontrolled u32 Select (raw conditional move) over every written lane.
    ConditionalMove,
    /// Precise `frc` (865d): the controlled f32 Floor of the flushed input, over every written lane.
    FracFloor,
    /// Precise `frc` (865d): the controlled f32 `x - floor(x)`, over every written lane.
    FracSubtract,
    /// Precise `max` (865e): the controlled f32 `flush(src1) < flush(src0)` over every written lane.
    MaxCompare,
    /// Precise `sincos` sin / cos destination, `rsq`, `div` by the measured l(30.0) (865c): one
    /// intrinsic under `ToleranceF32NoRefactoringV1` with WARP-exact integer edge selection.
    ToleranceSin,
    ToleranceCos,
    ToleranceRsq,
    ToleranceDiv,
    /// Precise `add_sat` (865d, carrier rule R4): one strict f32 Add, then an exact u32 saturate.
    SaturateAdd,
    Elementwise,
    LowMultiply,
    DotBroadcast,
}

#[derive(Clone, Debug)]
pub struct SourceInstruction {
    pub source_sha: String,
    pub chunk: [u8; 4],
    /// Offset in 32-bit words from the start of this code chunk, not container bytes.
    pub word: usize,
    pub words: Vec<u32>,
    pub digest: String,
    pub instruction: Instruction,
    pub flags: Vec<u32>,
    pub destinations: Vec<Destination>,
    pub reason: PrecisionReason,
}
#[derive(Clone, Debug)]
pub struct Destination {
    pub ordinal: usize,
    pub null: bool,
    pub mask: u8,
    pub lanes: Vec<u8>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FunctionOwner {
    EntryPoint { index: usize, name: String },
    Function(Handle<naga::Function>),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedExpression {
    pub module_revision: u32,
    pub owner: FunctionOwner,
    pub expression: Handle<Expression>,
}
#[derive(Clone, Debug)]
pub struct ProducerBinding {
    pub source_word: usize,
    pub instance: u32,
    pub producer: OwnedExpression,
    pub operands: Vec<OwnedExpression>,
    pub kind: crate::build::Kind,
    pub width: crate::build::Width,
    pub input_widths: Vec<crate::build::Width>,
    pub scalar_bytes: u8,
    pub destination: usize,
    pub original_lanes: Vec<u8>,
    pub packed_positions: Vec<u8>,
    pub controlled: bool,
    pub role: ProducerRole,
}
#[derive(Clone, Debug, Default)]
pub struct PrecisionReceipt {
    raw_declarations582: Vec<RawDeclaration582>,
    unary_proofs: Vec<UnaryProof>,
    dead_unary_uses: Vec<DeadUnaryUse>,
    records: Arc<[SourceInstruction]>,
    bindings: Vec<ProducerBinding>,
    visited: Vec<usize>,
    revision: u32,
    module_identity: Option<String>,
    dead: Vec<DeadProducer>,
    transforms: Vec<ReceiptTransform>,
    exact_moves: Vec<DischargedExactImmediate>,
    exact_proofs: Vec<ExactOwnerProof>,
    dead_exact_uses: Vec<DeadExactUse>,
}
impl PrecisionReceipt {
    pub fn new(records: Vec<SourceInstruction>) -> Self {
        Self {
            records: records.into(),
            ..Self::default()
        }
    }
    pub fn records(&self) -> &[SourceInstruction] {
        &self.records
    }
    pub fn bindings(&self) -> &[ProducerBinding] {
        &self.bindings
    }
    /// Source instructions actually dispatched. Others remain inventoried but unlowered.
    pub fn visited(&self) -> &[usize] {
        &self.visited
    }
    pub fn visit(&mut self, word: usize) {
        self.visited.push(word);
    }
    pub fn bind(&mut self, binding: ProducerBinding) {
        self.bindings.push(binding);
    }
    pub fn is_precision_bearing(&self) -> bool {
        self.records
            .iter()
            .any(|r| r.instruction.precise_mask() != 0)
    }
    /// Refuse a transform without a checked receipt method. Complete Program clones preserve identity.
    pub fn require_unmapped_transform(&self, transform: &str) -> Result<(), String> {
        if self.is_precision_bearing() {
            Err(format!(
                "PreciseReceiptRemapUnavailable: {transform}; receipt={RECEIPT_REVISION}; policy={POLICY_REVISION}"
            ))
        } else {
            Ok(())
        }
    }
    /// Verify exact owner/producer/ordered-operand correspondence without inventing a remap.
    pub fn validate(&self, module: &naga::Module, source_sha: Option<&str>) -> Result<(), String> {
        let _scope = scope1204::ModuleScope::enter(module);
        if self
            .records
            .iter()
            .any(|r| Some(r.source_sha.as_str()) != source_sha)
        {
            return Err("PreciseSourceHashMismatch".into());
        }
        if self.is_precision_bearing()
            && self
                .module_identity
                .as_ref()
                .is_some_and(|id| *id != module_identity(module))
        {
            return Err("PreciseStaleModuleIdentity".into());
        }
        self.validate_coverage()?;
        self.validate_exact(module)?;
        self.validate_unary(module)?;
        for b in &self.bindings {
            let f = match &b.producer.owner {
                FunctionOwner::EntryPoint { index, name } => module
                    .entry_points
                    .get(*index)
                    .filter(|e| &e.name == name)
                    .map(|e| &e.function),
                FunctionOwner::Function(h) => module.functions.try_get(*h).ok(),
            }
            .ok_or("PreciseReceiptOwnerMismatch")?;
            let source = self
                .records
                .iter()
                .find(|r| r.word == b.source_word)
                .ok_or("PreciseSourceRecordMissing")?;
            if b.producer.module_revision != self.revision
                || b.operands.iter().any(|a| {
                    a.owner != b.producer.owner || a.module_revision != b.producer.module_revision
                })
            {
                return Err("PreciseReceiptRemapUnavailable: changed owner/revision".into());
            }
            let args: Vec<_> = b.operands.iter().map(|a| a.expression).collect();
            let e = f
                .expressions
                .try_get(b.producer.expression)
                .map_err(|_| "PreciseProducerMissing")?;
            let agrees = match e {
                _ if b.role == ProducerRole::SampleExplicitLod648 => check_sample648(self,module,f,b,source)?,
                _ if b.role == ProducerRole::RawLoad582 => check_raw_load582(self, module, f, b, source)?,
                _ if b.role == ProducerRole::RegisterCopy => check_register_copy(module, f, b, source)?,
                _ if matches!(b.role, ProducerRole::FracFloor | ProducerRole::FracSubtract) => {
                    source.instruction.name() == "frc" && check_frac(module, f, &self.bindings, b, source)?
                }
                _ if b.role == ProducerRole::SaturateAdd => {
                    source.instruction.name() == "add" && check_add_sat(module, f, b, source)?
                }
                _ if ToleranceOp::of_role(b.role).is_some() => {
                    matches!(source.instruction.name(), "sincos" | "rsq" | "div") && check_tolerance(module, f, b, source)?
                }
                _ if b.role == ProducerRole::MaxCompare => {
                    source.instruction.name() == "max" && check_max(module, f, b, source)?
                }
                _ if b.role == ProducerRole::ConditionalMove => {
                    source.instruction.name() == "movc" && check_conditional_move(module, f, b, source)?
                }
                _ if b.role == ProducerRole::CompareLess => {
                    source.instruction.name() == "lt" && check_less(module, f, b, source)?
                }
                _ if b.role == ProducerRole::RoundNi => {
                    source.instruction.name() == "round_ni" && check_round_ni(module, f, b, source)?
                }
                Expression::Binary { op: naga::BinaryOperator::ShiftLeft, left, right }
                    if b.role == ProducerRole::LogicalShift => {
                        args == [*left, *right] && check_logical_shift(f, b, source)?
                    },
                Expression::Math {
                    fun: naga::MathFunction::Exp2,
                    arg,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                } => args == [*arg] && source.instruction.name() == "exp",
                Expression::Binary { op, left, right }
                    if matches!(
                        source.instruction.name(),
                        "add" | "mul" | "iadd" | "imul" | "umul"
                    ) =>
                {
                    args == [*left, *right]
                        && *op
                            == if matches!(source.instruction.name(), "add" | "iadd") {
                                naga::BinaryOperator::Add
                            } else {
                                naga::BinaryOperator::Multiply
                            }
                        && check_source_modifiers(module, f, b, source)?
                }
                Expression::Math {
                    fun: naga::MathFunction::Dot,
                    arg,
                    arg1: Some(right),
                    ..
                } => {
                    args == [*arg, *right]
                        && source.instruction.name().starts_with("dp")
                        && check_source_modifiers(module, f, b, source)?
                }
                _ => false,
            };
            check_binding_type(module, f, b)?;
            if !agrees || f.expression_controls.get(&b.producer.expression).copied() != b.control()
            {
                return Err("PreciseProducerMismatch".into());
            }
        }
        for (index, e) in module.entry_points.iter().enumerate() {
            let owner = FunctionOwner::EntryPoint {
                index,
                name: e.name.clone(),
            };
            for h in e.function.expression_controls.keys() {
                if !self.bindings.iter().any(|b| {
                    b.controlled && b.producer.owner == owner && b.producer.expression == *h
                }) {
                    return Err("PreciseControlWithoutReceipt".into());
                }
            }
        }
        for (h, f) in module.functions.iter() {
            for e in f.expression_controls.keys() {
                if !self.bindings.iter().any(|b| {
                    b.controlled
                        && b.producer.owner == FunctionOwner::Function(h)
                        && b.producer.expression == *e
                }) {
                    return Err("PreciseControlWithoutReceipt".into());
                }
            }
        }
        Ok(())
    }
}
