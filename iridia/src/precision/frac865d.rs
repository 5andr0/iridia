//! map-foliage865d: source precise `frc` domain and producer shape. No arithmetic evaluation.
//!
//! Normative evidence is a measurement, not a document reading: the D3D12 WARP adapter
//! (Microsoft Basic Render Driver, d3d10warp.dll 10.0.26100.9818) running fxc `frc [precise]`
//! (DXBC cs_5_0) over all 2^32 input bit patterns matches, with zero mismatches, exactly:
//!
//! ```text
//! special  = (bits & 0x7f800000) == 0x7f800000          // +-Inf or NaN
//! flushed  = (bits & 0x7f800000) == 0 ? bits & 0x80000000 : bits   // denormal -> signed zero
//! x        = asfloat(flushed)
//! d        = x - floor(x)                               // f32, round to nearest even
//! clamped  = asuint(d) == 0x3f800000 ? 0x3f7fffff : asuint(d)
//! nan      = (bits & 0x007fffff) != 0 ? bits | 0x00400000 : 0xffc00000
//! result   = special ? nan : clamped
//! ```
//!
//! Learn's formula `src0 - round_ni(src0)` alone gives 1.0 for 859,832,320 negative inputs
//! (where 1 + x rounds up); WARP returns 0x3f7fffff there, the table's `[+0 to 1)`. The lifter
//! builds exactly this graph: a controlled f32 Floor (`FloorF32NoRefactoringV1`) and a controlled
//! f32 Subtract (`NoContraction`); everything else is u32 bit selection, exact on every target.
//! Admitted: every written lane precise, temp destination and source, no modifier, saturate,
//! minimum precision, extension or relative index.
use super::*;
use dxbc_reader::decode::{Register, Selection};

pub const FRAC_EXPONENT_MASK: u32 = 0x7f80_0000;
pub const FRAC_SIGN_MASK: u32 = 0x8000_0000;
pub const FRAC_MANTISSA_MASK: u32 = 0x007f_ffff;
pub const FRAC_QUIET_BIT: u32 = 0x0040_0000;
pub const FRAC_ONE: u32 = 0x3f80_0000;
pub const FRAC_BELOW_ONE: u32 = 0x3f7f_ffff;
pub const FRAC_INFINITY_NAN: u32 = 0xffc0_0000;

/// One admitted lane: (destination lane, source component).
pub type FracLane = (u8, u8);

/// Re-decode the retained raw words and check the admitted precise `frc` shape.
pub fn frac_lanes(r: &SourceInstruction) -> Result<Vec<FracLane>, String> {
    let i = &r.instruction;
    let mut words = vec![0x50050, (r.words.len() + 2) as u32];
    words.extend(&r.words);
    let decoded = dxbc_reader::decode::decode(&words).map_err(|_| "FracRawDecodeMismatch")?;
    let mut actual = decoded.instructions.first().ok_or("FracRawDecodeMismatch")?.clone();
    actual.word = i.word;
    if decoded.instructions.len() != 1 || format!("{actual:?}") != format!("{i:?}") {
        return Err("FracRawDecodeMismatch".into());
    }
    if i.name() != "frc"
        || i.operands.len() != 2
        || r.flags.len() != 1
        || r.flags[0] & 1 == 0
        || r.reason != PrecisionReason::ExplicitMask
    {
        return Err("FracPolicyUnsupported".into());
    }
    if i.control & !0xf04 != 0
        || !i.extensions.is_empty()
        || i.saturate
        || i.operands.iter().any(|o| {
            o.modifier != 0 || o.precision != 0 || o.non_uniform || o.indices.iter().any(|x| x.relative.is_some())
        })
    {
        return Err("FracModifierOrControlUnsupported".into());
    }
    let d = &i.operands[0];
    let s = &i.operands[1];
    let Selection::Mask(mask) = d.selection else {
        return Err("FracDestinationUnsupported".into());
    };
    if mask == 0 || mask & !15 != 0 || d.register != Register::Temp || d.indices.len() != 1 {
        return Err("FracDestinationUnsupported".into());
    }
    if i.precise_mask() != mask {
        return Err("FracPartialPrecisionUnsupported".into());
    }
    if s.register != Register::Temp || s.indices.len() != 1 || s.components != 4 {
        return Err("FracInputDomainUnsupported".into());
    }
    let lanes: Vec<u8> = (0..4).filter(|l| mask & (1 << l) != 0).collect();
    if r.destinations.len() != 1
        || r.destinations[0].ordinal != 0
        || r.destinations[0].null
        || r.destinations[0].mask != mask
        || r.destinations[0].lanes != lanes
    {
        return Err("FracDestinationInventoryMismatch".into());
    }
    lanes
        .iter()
        .map(|&lane| {
            let c = match s.selection {
                Selection::Scalar(c) => c,
                Selection::Swizzle(sw) => sw[lane as usize],
                _ => return Err("FracSelectionUnsupported".to_string()),
            };
            if c > 3 {
                return Err("FracSelectionUnsupported".into());
            }
            Ok((lane, c))
        })
        .collect()
}

fn lit(f: &naga::Function, h: Handle<Expression>) -> Option<u32> {
    match f.expressions[h] {
        Expression::Literal(naga::Literal::U32(v)) => Some(v),
        Expression::Splat { value, .. } => lit(f, value),
        _ => None,
    }
}

/// Number of expressions (and Store/Return statements, recursively) that use `h` as an operand.
pub fn uses865(f: &naga::Function, h: Handle<Expression>) -> usize {
    let mut n = 0;
    for (_, e) in f.expressions.iter() {
        n += match *e {
            Expression::Select { condition, accept, reject } => {
                [condition, accept, reject].iter().filter(|x| **x == h).count()
            }
            Expression::Binary { left, right, .. } => [left, right].iter().filter(|x| **x == h).count(),
            Expression::Unary { expr, .. }
            | Expression::As { expr, .. }
            | Expression::Relational { argument: expr, .. }
            | Expression::Swizzle { vector: expr, .. }
            | Expression::AccessIndex { base: expr, .. }
            | Expression::Splat { value: expr, .. }
            | Expression::Load { pointer: expr } => usize::from(expr == h),
            Expression::Access { base, index } => [base, index].iter().filter(|x| **x == h).count(),
            Expression::Compose { ref components, .. } => components.iter().filter(|x| **x == h).count(),
            Expression::Math { arg, arg1, arg2, arg3, .. } => {
                usize::from(arg == h) + [arg1, arg2, arg3].iter().filter(|x| **x == Some(h)).count()
            }
            _ => 0,
        };
    }
    fn block(b: &naga::Block, h: Handle<Expression>) -> usize {
        b.iter()
            .map(|s| match s {
                naga::Statement::Store { pointer, value } => usize::from(*pointer == h) + usize::from(*value == h),
                naga::Statement::Return { value } => usize::from(*value == Some(h)),
                naga::Statement::If { condition, accept, reject } => {
                    usize::from(*condition == h) + block(accept, h) + block(reject, h)
                }
                naga::Statement::Block(b) => block(b, h),
                _ => 0,
            })
            .sum()
    }
    n + block(&f.body, h)
}

/// The admitted per-lane graph around a controlled Subtract `d = x - floor(x)`: returns the source
/// value (before the flush) and the final u32 result if every node is exactly as documented and
/// the float result `d` reaches nothing but the clamp.
pub fn frac_graph(f: &naga::Function, d: Handle<Expression>) -> Option<(Handle<Expression>, Handle<Expression>)> {
    let Expression::Binary { op: naga::BinaryOperator::Subtract, left: x, right: fl } = f.expressions[d] else {
        return None;
    };
    let Expression::Math { fun: naga::MathFunction::Floor, arg, arg1: None, arg2: None, arg3: None } = f.expressions[fl] else {
        return None;
    };
    let source = flushed_input(f, x)?;
    if arg != x {
        return None;
    }
    // bits = As(u32, source): the flush chain's own reinterpretation.
    let Expression::As { expr: select, .. } = f.expressions[x] else { return None };
    let Expression::Select { condition: zero_test, reject: bits, .. } = f.expressions[select] else { return None };
    let Expression::Binary { left: exponent, .. } = f.expressions[zero_test] else { return None };
    // Exactly one use of d: its u32 reinterpretation.
    if uses865(f, d) != 1 || uses865(f, fl) != 1 {
        return None;
    }
    let (db, _) = f
        .expressions
        .iter()
        .find(|(_, e)| matches!(e, Expression::As { expr, kind: naga::ScalarKind::Uint, convert: None } if *expr == d))?;
    // 865d (R3): d is never negative; its sign bit (an NSZ zero-sign flip under R2) is masked off.
    let (db_abs, _) = f.expressions.iter().find(|(_, e)| matches!(**e, Expression::Binary { op: naga::BinaryOperator::And, left, right }
        if left == db && lit(f, right) == Some(0x7fff_ffff)))?;
    if uses865(f, db) != 1 {
        return None;
    }
    let db = db_abs;
    // clamped = Select(db == 0x3f800000, 0x3f7fffff, db); db used exactly by that test and select.
    let (clamped, test) = f.expressions.iter().find_map(|(h, e)| match *e {
        Expression::Select { condition, accept, reject } if reject == db => Some((h, (condition, accept))),
        _ => None,
    })?;
    let one_test = matches!(f.expressions[test.0], Expression::Binary { op: naga::BinaryOperator::Equal, left, right }
        if left == db && lit(f, right) == Some(FRAC_ONE));
    if !one_test || lit(f, test.1) != Some(FRAC_BELOW_ONE) || uses865(f, db) != 2 || uses865(f, test.0) != 1 {
        return None;
    }
    // result = Select(special, nan, clamped); clamped used only there.
    let (result, special, nan) = f.expressions.iter().find_map(|(h, e)| match *e {
        Expression::Select { condition, accept, reject } if reject == clamped => Some((h, condition, accept)),
        _ => None,
    })?;
    let special_ok = matches!(f.expressions[special], Expression::Binary { op: naga::BinaryOperator::Equal, left, right }
        if left == exponent && lit(f, right) == Some(FRAC_EXPONENT_MASK));
    let Expression::Select { condition: is_nan, accept: quiet, reject: infinity } = f.expressions[nan] else { return None };
    let nan_ok = matches!(f.expressions[is_nan], Expression::Binary { op: naga::BinaryOperator::NotEqual, left, right }
        if lit(f, right) == Some(0) && matches!(f.expressions[left], Expression::Binary { op: naga::BinaryOperator::And, left: b, right: m }
            if b == bits && lit(f, m) == Some(FRAC_MANTISSA_MASK)))
        && matches!(f.expressions[quiet], Expression::Binary { op: naga::BinaryOperator::InclusiveOr, left, right }
            if left == bits && lit(f, right) == Some(FRAC_QUIET_BIT))
        && lit(f, infinity) == Some(FRAC_INFINITY_NAN);
    (special_ok && nan_ok && uses865(f, clamped) == 1).then_some((source, result))
}

/// Receipt check for both bindings of an admitted precise `frc`.
pub(super) fn check_frac(
    module: &naga::Module,
    f: &naga::Function,
    receipt_bindings: &[ProducerBinding],
    b: &ProducerBinding,
    r: &SourceInstruction,
) -> Result<bool, String> {
    let lanes = frac_lanes(r)?;
    let n = lanes.len();
    let positions: Vec<u8> = (0..n as u8).collect();
    if !b.controlled
        || b.kind != crate::build::Kind::F
        || b.scalar_bytes != 4
        || b.destination != 0
        || b.width.get() as usize != n
        || b.input_widths.iter().any(|w| w.get() as usize != n)
        || b.original_lanes != lanes.iter().map(|l| l.0).collect::<Vec<_>>()
        || b.packed_positions != positions
    {
        return Ok(false);
    }
    let sub = match b.role {
        ProducerRole::FracSubtract => b.producer.expression,
        ProducerRole::FracFloor => {
            let subs: Vec<_> = receipt_bindings
                .iter()
                .filter(|x| x.source_word == b.source_word && x.role == ProducerRole::FracSubtract)
                .collect();
            if subs.len() != 1 || subs[0].operands.get(1).map(|o| o.expression) != Some(b.producer.expression) {
                return Ok(false);
            }
            subs[0].producer.expression
        }
        _ => return Ok(false),
    };
    let Some((source, _)) = frac_graph(f, sub) else { return Ok(false) };
    let Expression::Binary { left: x, right: fl, .. } = f.expressions[sub] else { return Ok(false) };
    let operands_ok = match b.role {
        ProducerRole::FracFloor => b.operands.len() == 1 && b.operands[0].expression == x && b.producer.expression == fl,
        _ => b.operands.len() == 2 && b.operands[0].expression == x && b.operands[1].expression == fl,
    };
    let comps: Vec<u8> = lanes.iter().map(|l| l.1).collect();
    if !operands_ok || !register_read865(f, source, &r.instruction.operands[1], &comps, false) {
        return Ok(false);
    }
    super::transform::check_binding_type(module, f, b)?;
    Ok(true)
}
