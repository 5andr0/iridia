//! map-foliage865e: source precise `max` domain and producer shape. No arithmetic evaluation.
//!
//! D3D11.3 FS 3.1.3.2 leaves two choices open ("min or max operations must flush denorms for
//! comparison, but the result may or may not be denorm flushed"; comparing zeros may depend on
//! operand order) and 3.1.3.1 fixes `max(x, NaN) == max(NaN, x) == x`. The admitted lowering
//! reproduces the measured D3D12 WARP result (d3d10warp.dll 10.0.26100.9818, fxc cs_5_0
//! `max [precise]`) for DXBC `max dest, src0, src1`:
//!
//! ```text
//! f0, f1 = flush(src0), flush(src1)            // integer: denormal -> zero of the same sign
//! pick   = asfloat(f1) < asfloat(f0) ? f0 : f1 // ordered; ties (+0/-0) and NaN src0 take f1
//! result = (src1 & 0x7fffffff) > 0x7f800000 ? src0 : pick   // NaN src1 returns raw src0
//! ```
//!
//! Evidence: zero mismatches on 1,573,440 measured pairs (24x24 special classes, 1M random,
//! 512K sign/exponent neighbours) and on all 2^32 `max r, x, l(0)` (the original VS shape).
//! The comparison carries `LessF32NoRefactoringV1` (865a); everything else is u32 bit selection.
//! Admitted: every written lane precise, temp destination and src0, temp or immediate src1, no
//! modifier, saturate, minimum precision, extension or relative index.
use super::*;
use dxbc_reader::decode::{Register, Selection};

pub const MAX_MAGNITUDE_MASK: u32 = 0x7fff_ffff;
pub const MAX_INFINITY: u32 = 0x7f80_0000;

/// One admitted lane: (destination lane, src0 component, src1 component).
pub type MaxLane = (u8, u8, u8);

pub fn max_lanes(r: &SourceInstruction) -> Result<Vec<MaxLane>, String> {
    let i = &r.instruction;
    let mut words = vec![0x50050, (r.words.len() + 2) as u32];
    words.extend(&r.words);
    let decoded = dxbc_reader::decode::decode(&words).map_err(|_| "MaxRawDecodeMismatch")?;
    let mut actual = decoded.instructions.first().ok_or("MaxRawDecodeMismatch")?.clone();
    actual.word = i.word;
    if decoded.instructions.len() != 1 || format!("{actual:?}") != format!("{i:?}") {
        return Err("MaxRawDecodeMismatch".into());
    }
    if i.name() != "max" || i.operands.len() != 3 || r.flags.len() != 1 || r.flags[0] & 1 == 0 || r.reason != PrecisionReason::ExplicitMask {
        return Err("MaxPolicyUnsupported".into());
    }
    if i.control & !0xf04 != 0
        || !i.extensions.is_empty()
        || i.saturate
        || i.operands.iter().any(|o| o.modifier != 0 || o.precision != 0 || o.non_uniform || o.indices.iter().any(|x| x.relative.is_some()))
    {
        return Err("MaxModifierOrControlUnsupported".into());
    }
    let d = &i.operands[0];
    let Selection::Mask(mask) = d.selection else { return Err("MaxDestinationUnsupported".into()) };
    if mask == 0 || mask & !15 != 0 || d.register != Register::Temp || d.indices.len() != 1 {
        return Err("MaxDestinationUnsupported".into());
    }
    if i.precise_mask() != mask {
        return Err("MaxPartialPrecisionUnsupported".into());
    }
    let temp = |o: &dxbc_reader::decode::Operand| o.register == Register::Temp && o.indices.len() == 1 && o.components == 4;
    let immediate = |o: &dxbc_reader::decode::Operand| {
        o.register == Register::Immediate && o.indices.is_empty() && o.components == 4 && matches!(o.selection, Selection::Mask(_))
    };
    if !temp(&i.operands[1]) || !(temp(&i.operands[2]) || immediate(&i.operands[2])) {
        return Err("MaxInputDomainUnsupported".into());
    }
    let lanes: Vec<u8> = (0..4).filter(|l| mask & (1 << l) != 0).collect();
    if r.destinations.len() != 1 || r.destinations[0].ordinal != 0 || r.destinations[0].null || r.destinations[0].mask != mask || r.destinations[0].lanes != lanes {
        return Err("MaxDestinationInventoryMismatch".into());
    }
    let pick = |o: &dxbc_reader::decode::Operand, lane: u8| -> Result<u8, String> {
        match o.selection {
            Selection::Mask(_) if o.register == Register::Immediate => Ok(lane),
            Selection::Scalar(c) if c < 4 => Ok(c),
            Selection::Swizzle(sw) if sw[lane as usize] < 4 => Ok(sw[lane as usize]),
            _ => Err("MaxSelectionUnsupported".into()),
        }
    };
    lanes.iter().map(|&l| Ok((l, pick(&i.operands[1], l)?, pick(&i.operands[2], l)?))).collect()
}

fn lit(f: &naga::Function, h: Handle<Expression>) -> Option<u32> {
    match f.expressions[h] {
        Expression::Literal(naga::Literal::U32(v)) => Some(v),
        Expression::Splat { value, .. } => lit(f, value),
        _ => None,
    }
}

/// `sel` is exactly the integer denormal flush of `bits`; returns `bits`.
pub fn flush_select865(f: &naga::Function, sel: Handle<Expression>) -> Option<Handle<Expression>> {
    let Expression::Select { condition, accept, reject: bits } = f.expressions[sel] else { return None };
    let Expression::Binary { op: naga::BinaryOperator::Equal, left: e, right: zero } = f.expressions[condition] else { return None };
    let and = |h, mask| matches!(f.expressions[h], Expression::Binary { op: naga::BinaryOperator::And, left, right } if left == bits && lit(f, right) == Some(mask));
    (and(e, LESS_EXPONENT_MASK) && and(accept, LESS_SIGN_MASK) && lit(f, zero) == Some(0)).then_some(bits)
}

/// The admitted graph around the controlled `Less(x1, x0)`: returns (src0 bits, src1 bits, result).
pub fn max_graph(f: &naga::Function, less: Handle<Expression>) -> Option<(Handle<Expression>, Handle<Expression>, Handle<Expression>)> {
    let Expression::Binary { op: naga::BinaryOperator::Less, left: x1, right: x0 } = f.expressions[less] else { return None };
    let flushed = |x| match f.expressions[x] {
        Expression::As { expr, kind: naga::ScalarKind::Float, convert: None } => Some(expr),
        _ => None,
    };
    let (s1, s0) = (flushed(x1)?, flushed(x0)?);
    let (b1, b0) = (flush_select865(f, s1)?, flush_select865(f, s0)?);
    if uses865(f, less) != 1 || uses865(f, x0) != 1 || uses865(f, x1) != 1 {
        return None;
    }
    let (pick, _) = f.expressions.iter().find(|(_, e)| matches!(e, Expression::Select { condition, accept, reject } if *condition == less && *accept == s0 && *reject == s1))?;
    if uses865(f, pick) != 1 {
        return None;
    }
    let (result, nan1) = f.expressions.iter().find_map(|(h, e)| match *e {
        Expression::Select { condition, accept, reject } if reject == pick && accept == b0 => Some((h, condition)),
        _ => None,
    })?;
    let nan_ok = matches!(f.expressions[nan1], Expression::Binary { op: naga::BinaryOperator::Greater, left, right }
        if lit(f, right) == Some(MAX_INFINITY)
            && matches!(f.expressions[left], Expression::Binary { op: naga::BinaryOperator::And, left: b, right: m } if b == b1 && lit(f, m) == Some(MAX_MAGNITUDE_MASK)));
    nan_ok.then_some((b0, b1, result))
}

pub(super) fn check_max(module: &naga::Module, f: &naga::Function, b: &ProducerBinding, r: &SourceInstruction) -> Result<bool, String> {
    let lanes = max_lanes(r)?;
    let n = lanes.len();
    let Expression::Binary { op: naga::BinaryOperator::Less, left, right } = f.expressions[b.producer.expression] else { return Ok(false) };
    if !b.controlled
        || b.role != ProducerRole::MaxCompare
        || b.kind != crate::build::Kind::B
        || b.destination != 0
        || b.operands.len() != 2
        || b.operands[0].expression != left
        || b.operands[1].expression != right
        || b.width.get() as usize != n
        || b.input_widths.iter().any(|w| w.get() as usize != n)
        || b.original_lanes != lanes.iter().map(|l| l.0).collect::<Vec<_>>()
        || b.packed_positions != (0..n as u8).collect::<Vec<_>>()
    {
        return Ok(false);
    }
    let Some((b0, b1, _)) = max_graph(f, b.producer.expression) else { return Ok(false) };
    let ops = &r.instruction.operands;
    let c0: Vec<u8> = lanes.iter().map(|l| l.1).collect();
    let c1: Vec<u8> = lanes.iter().map(|l| l.2).collect();
    if !register_read865(f, b0, &ops[1], &c0, false) || !register_read865(f, b1, &ops[2], &c1, false) {
        return Ok(false);
    }
    super::transform::check_binding_type(module, f, b)?;
    Ok(true)
}
