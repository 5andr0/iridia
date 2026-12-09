//! map-foliage865c: tolerance-checked precise transcendental class (`sincos`, `rsq`, `div` by a
//! measured immediate). No arithmetic evaluation.
//!
//! Admission evidence (865c, WARP d3d10warp.dll 10.0.26100.9818, fxc cs_5_0
//! `sincos/rsq/div [precise]`, all 2^32 inputs; `div` for the original divisor l(30.0)):
//! * documented tolerances (Microsoft Learn instruction reference): sincos "maximum absolute error
//!   is 0.0008 in the interval from -100*Pi to +100*Pi"; rsq "maximum relative error is 2^-21";
//!   div: D3D11.3 FS 3.1.3.2 ("x*(1.0f/y)" with "0.5 ULP for multiply, 1.0 ULP for reciprocal",
//!   or a direct divide of at least that accuracy);
//! * WARP measured: sin 2.674e-5 / cos 2.692e-5 maximum absolute error inside +-100*pi; rsq at most
//!   1 ULP (relative 2^-23.4); x/30 correctly rounded (0 ULP);
//! * WARP edge results, reproduced here exactly in u32 operations (never by the intrinsic):
//!   NaN -> input | 0x00400000; +-Inf -> sin/cos 0xffc00000, rsq +0 / 0xffc00000, div +-Inf;
//!   +-0 and +-denormal -> sin +-0, cos 1.0, rsq +-Inf, div +-0; rsq of a negative normal ->
//!   0xffc00000; a denormal result -> the zero of its sign (none observed for finite inputs).
//!
//! The finite normal path is the intrinsic under `ToleranceF32NoRefactoringV1` (strict
//! FPFastMathMode None, HLSL noinline precise helper). Its accuracy on a consumer is a gate the
//! measured tolerance qualifies; it is not a bit-exact claim.
use super::*;
use dxbc_reader::decode::{Register, Selection};

pub const TOL_EXPONENT_MASK: u32 = 0x7f80_0000;
pub const TOL_SIGN_MASK: u32 = 0x8000_0000;
pub const TOL_MANTISSA_MASK: u32 = 0x007f_ffff;
pub const TOL_QUIET_BIT: u32 = 0x0040_0000;
pub const TOL_INVALID_NAN: u32 = 0xffc0_0000;
/// The only divisor whose `div` was measured exhaustively (original VS SHEX1494 l(30.0)).
pub const TOL_MEASURED_DIVISOR: u32 = 0x41f0_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToleranceOp {
    Sin,
    Cos,
    Rsq,
    Div,
}
impl ToleranceOp {
    /// (negative, positive) results for a +-0 or +-denormal input.
    pub fn zero(self) -> (u32, u32) {
        match self {
            Self::Sin | Self::Div => (0x8000_0000, 0),
            Self::Cos => (0x3f80_0000, 0x3f80_0000),
            Self::Rsq => (0xff80_0000, 0x7f80_0000),
        }
    }
    /// (negative, positive) results for a +-Inf input.
    pub fn infinity(self) -> (u32, u32) {
        match self {
            Self::Sin | Self::Cos => (TOL_INVALID_NAN, TOL_INVALID_NAN),
            Self::Rsq => (TOL_INVALID_NAN, 0),
            Self::Div => (0xff80_0000, 0x7f80_0000),
        }
    }
    pub fn role(self) -> ProducerRole {
        match self {
            Self::Sin => ProducerRole::ToleranceSin,
            Self::Cos => ProducerRole::ToleranceCos,
            Self::Rsq => ProducerRole::ToleranceRsq,
            Self::Div => ProducerRole::ToleranceDiv,
        }
    }
    pub fn of_role(role: ProducerRole) -> Option<Self> {
        Some(match role {
            ProducerRole::ToleranceSin => Self::Sin,
            ProducerRole::ToleranceCos => Self::Cos,
            ProducerRole::ToleranceRsq => Self::Rsq,
            ProducerRole::ToleranceDiv => Self::Div,
            _ => return None,
        })
    }
}

/// An admitted tolerance instruction: op, destination ordinal, (lane, source component) per lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToleranceLanes {
    pub op: ToleranceOp,
    pub destination: usize,
    pub lanes: Vec<(u8, u8)>,
}

pub fn tolerance_lanes(r: &SourceInstruction) -> Result<ToleranceLanes, String> {
    let i = &r.instruction;
    let mut words = vec![0x50050, (r.words.len() + 2) as u32];
    words.extend(&r.words);
    let decoded = dxbc_reader::decode::decode(&words).map_err(|_| "ToleranceRawDecodeMismatch")?;
    let mut actual = decoded.instructions.first().ok_or("ToleranceRawDecodeMismatch")?.clone();
    actual.word = i.word;
    if decoded.instructions.len() != 1 || format!("{actual:?}") != format!("{i:?}") {
        return Err("ToleranceRawDecodeMismatch".into());
    }
    let (op, arity) = match i.name() {
        "sincos" => (None, 3),
        "rsq" => (Some(ToleranceOp::Rsq), 2),
        "div" => (Some(ToleranceOp::Div), 3),
        _ => return Err("TolerancePolicyUnsupported".into()),
    };
    if i.operands.len() != arity || r.flags.len() != 1 || r.flags[0] & 1 == 0 || r.reason != PrecisionReason::ExplicitMask {
        return Err("TolerancePolicyUnsupported".into());
    }
    if i.control & !0xf04 != 0
        || !i.extensions.is_empty()
        || i.saturate
        || i.operands.iter().any(|o| o.modifier != 0 || o.precision != 0 || o.non_uniform || o.indices.iter().any(|x| x.relative.is_some()))
    {
        return Err("ToleranceModifierOrControlUnsupported".into());
    }
    // sincos: exactly one non-null destination (sin = 0, cos = 1).
    let (op, destination) = match op {
        Some(op) => (op, 0),
        None => {
            let live: Vec<usize> = (0..2).filter(|k| i.operands[*k].register != Register::Null).collect();
            if live.len() != 1 {
                return Err("ToleranceDestinationUnsupported".into());
            }
            (if live[0] == 0 { ToleranceOp::Sin } else { ToleranceOp::Cos }, live[0])
        }
    };
    let d = &i.operands[destination];
    let Selection::Mask(mask) = d.selection else { return Err("ToleranceDestinationUnsupported".into()) };
    if mask == 0 || mask & !15 != 0 || d.register != Register::Temp || d.indices.len() != 1 {
        return Err("ToleranceDestinationUnsupported".into());
    }
    if i.precise_mask() != mask {
        return Err("TolerancePartialPrecisionUnsupported".into());
    }
    let s = &i.operands[if i.name() == "sincos" { 2 } else { 1 }];
    if s.register != Register::Temp || s.indices.len() != 1 || s.components != 4 {
        return Err("ToleranceInputDomainUnsupported".into());
    }
    let lanes_of: Vec<u8> = (0..4).filter(|l| mask & (1 << l) != 0).collect();
    let dest = r.destinations.iter().find(|x| x.ordinal == destination).ok_or("ToleranceDestinationInventoryMismatch")?;
    if dest.null || dest.mask != mask || dest.lanes != lanes_of || r.destinations.iter().any(|x| x.ordinal != destination && !x.null) {
        return Err("ToleranceDestinationInventoryMismatch".into());
    }
    let pick = |o: &dxbc_reader::decode::Operand, lane: u8| -> Result<u8, String> {
        match o.selection {
            Selection::Scalar(c) if c < 4 => Ok(c),
            Selection::Swizzle(sw) if sw[lane as usize] < 4 => Ok(sw[lane as usize]),
            Selection::Mask(_) if o.register == Register::Immediate => Ok(lane),
            _ => Err("ToleranceSelectionUnsupported".into()),
        }
    };
    if op == ToleranceOp::Div {
        let v = &i.operands[2];
        if v.register != Register::Immediate || !v.indices.is_empty() {
            return Err("ToleranceDivisorDomainUnsupported".into());
        }
        for &l in &lanes_of {
            let c = if v.components == 1 { 0 } else { pick(v, l)? };
            if v.immediate.get(c as usize) != Some(&TOL_MEASURED_DIVISOR) {
                return Err("ToleranceDivisorNotMeasured".into());
            }
        }
    }
    let lanes = lanes_of.iter().map(|&l| Ok((l, pick(s, l)?))).collect::<Result<Vec<_>, String>>()?;
    Ok(ToleranceLanes { op, destination, lanes })
}

fn lit(f: &naga::Function, h: Handle<Expression>) -> Option<u32> {
    match f.expressions[h] {
        Expression::Literal(naga::Literal::U32(v)) => Some(v),
        Expression::Literal(naga::Literal::F32(v)) => Some(v.to_bits()),
        Expression::Splat { value, .. } => lit(f, value),
        Expression::Compose { ref components, .. } => {
            let v = components.iter().map(|c| lit(f, *c)).collect::<Option<Vec<_>>>()?;
            (!v.is_empty() && v.iter().all(|x| *x == v[0])).then(|| v[0])
        }
        _ => None,
    }
}

/// The admitted graph around the controlled producer `r`: returns (source bits, divisor, result).
pub fn tolerance_graph(
    f: &naga::Function,
    op: ToleranceOp,
    r: Handle<Expression>,
) -> Option<(Handle<Expression>, Option<Handle<Expression>>, Handle<Expression>)> {
    let (x, divisor) = match (op, &f.expressions[r]) {
        (ToleranceOp::Sin, &Expression::Math { fun: naga::MathFunction::Sin, arg, arg1: None, .. })
        | (ToleranceOp::Cos, &Expression::Math { fun: naga::MathFunction::Cos, arg, arg1: None, .. })
        | (ToleranceOp::Rsq, &Expression::Math { fun: naga::MathFunction::InverseSqrt, arg, arg1: None, .. }) => (arg, None),
        (ToleranceOp::Div, &Expression::Binary { op: naga::BinaryOperator::Divide, left, right }) => (left, Some(right)),
        _ => return None,
    };
    if divisor.is_some_and(|d| lit(f, d) != Some(TOL_MEASURED_DIVISOR)) {
        return None;
    }
    let Expression::As { expr: bits, kind: naga::ScalarKind::Float, convert: None } = f.expressions[x] else { return None };
    let and = |h: Handle<Expression>, of: Handle<Expression>, mask: u32| {
        matches!(f.expressions[h], Expression::Binary { op: naga::BinaryOperator::And, left, right } if left == of && lit(f, right) == Some(mask))
    };
    let eq = |h: Handle<Expression>, of: &dyn Fn(Handle<Expression>) -> bool, value: u32| {
        matches!(f.expressions[h], Expression::Binary { op: naga::BinaryOperator::Equal, left, right } if of(left) && lit(f, right) == Some(value))
    };
    if uses865(f, r) != 1 || uses865(f, x) != 1 {
        return None;
    }
    let (rb, _) = f.expressions.iter().find(|(_, e)| matches!(e, Expression::As { expr, kind: naga::ScalarKind::Uint, convert: None } if *expr == r))?;
    // rflush = Select((rb & EXP) == 0, rb & SIGN, rb)
    let (rflush, _) = f.expressions.iter().find(|(_, e)| matches!(**e, Expression::Select { condition, accept, reject }
        if reject == rb && and(accept, rb, TOL_SIGN_MASK) && eq(condition, &|h| and(h, rb, TOL_EXPONENT_MASK), 0)))?;
    if uses865(f, rb) != 3 || uses865(f, rflush) != 1 {
        return None;
    }
    let neg_test = |h: Handle<Expression>| matches!(f.expressions[h], Expression::Binary { op: naga::BinaryOperator::NotEqual, left, right }
        if and(left, bits, TOL_SIGN_MASK) && lit(f, right) == Some(0));
    let finite = if op == ToleranceOp::Rsq {
        let (h, _) = f.expressions.iter().find(|(_, e)| matches!(**e, Expression::Select { condition, accept, reject }
            if reject == rflush && neg_test(condition) && lit(f, accept) == Some(TOL_INVALID_NAN)))?;
        h
    } else {
        rflush
    };
    let pair = |h: Handle<Expression>, (n, p): (u32, u32)| matches!(f.expressions[h], Expression::Select { condition, accept, reject }
        if neg_test(condition) && lit(f, accept) == Some(n) && lit(f, reject) == Some(p));
    // inner = Select(zden, zero, finite) ; result = Select(special, nan, inner)
    let (inner, _) = f.expressions.iter().find(|(_, e)| matches!(**e, Expression::Select { condition, accept, reject }
        if reject == finite && pair(accept, op.zero()) && eq(condition, &|h| and(h, bits, TOL_EXPONENT_MASK), 0)))?;
    let (result, _) = f.expressions.iter().find(|(_, e)| matches!(**e, Expression::Select { condition, accept, reject }
        if reject == inner && eq(condition, &|h| and(h, bits, TOL_EXPONENT_MASK), TOL_EXPONENT_MASK)
            && matches!(f.expressions[accept], Expression::Select { condition: c, accept: q, reject: inf }
                if matches!(f.expressions[c], Expression::Binary { op: naga::BinaryOperator::NotEqual, left, right }
                    if and(left, bits, TOL_MANTISSA_MASK) && lit(f, right) == Some(0))
                && matches!(f.expressions[q], Expression::Binary { op: naga::BinaryOperator::InclusiveOr, left, right }
                    if left == bits && lit(f, right) == Some(TOL_QUIET_BIT))
                && pair(inf, op.infinity()))))?;
    (uses865(f, finite) == 1 && uses865(f, inner) == 1).then_some((bits, divisor, result))
}

pub(super) fn check_tolerance(module: &naga::Module, f: &naga::Function, b: &ProducerBinding, r: &SourceInstruction) -> Result<bool, String> {
    let lanes = tolerance_lanes(r)?;
    let n = lanes.lanes.len();
    let arity = if lanes.op == ToleranceOp::Div { 2 } else { 1 };
    if !b.controlled
        || b.role != lanes.op.role()
        || b.kind != crate::build::Kind::F
        || b.scalar_bytes != 4
        || b.destination != lanes.destination
        || b.operands.len() != arity
        || b.width.get() as usize != n
        || b.input_widths.iter().any(|w| w.get() as usize != n)
        || b.original_lanes != lanes.lanes.iter().map(|l| l.0).collect::<Vec<_>>()
        || b.packed_positions != (0..n as u8).collect::<Vec<_>>()
    {
        return Ok(false);
    }
    let Some((bits, divisor, _)) = tolerance_graph(f, lanes.op, b.producer.expression) else { return Ok(false) };
    let x = match f.expressions[b.producer.expression] {
        Expression::Math { arg, .. } => arg,
        Expression::Binary { left, .. } => left,
        _ => return Ok(false),
    };
    if b.operands[0].expression != x || divisor.is_some_and(|d| b.operands.get(1).map(|o| o.expression) != Some(d)) {
        return Ok(false);
    }
    let src = &r.instruction.operands[if r.instruction.name() == "sincos" { 2 } else { 1 }];
    let comps: Vec<u8> = lanes.lanes.iter().map(|l| l.1).collect();
    if !register_read865(f, bits, src, &comps, false) {
        return Ok(false);
    }
    super::transform::check_binding_type(module, f, b)?;
    Ok(true)
}
