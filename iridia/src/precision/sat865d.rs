//! map-foliage865d: source precise `add_sat` (carrier rule R4). No arithmetic evaluation.
//!
//! Admitted shape: `add_sat [precise] rD, rS, l(c)` with every written lane precise and the
//! immediate equal to a WARP-measured constant (0x3e4ccccd = 0.2, the original VS SHEX1626).
//! WARP (d3d10warp.dll 10.0.26100.9818, fxc `add_sat [precise]`, all 2^32 inputs) returns exactly
//! `saturate(rn(x + 0.2f))` for finite x, 0 for NaN, 1.0 for +Inf, 0 for -Inf and 0.2 for +-0 and
//! +-denormal x. Lowering: `s = x + c` under `AddF32StrictV1` (FPFastMathMode None, an exception to
//! R2), then the exact u32 saturate of `asuint(s)`:
//! `< 0x00800000 -> 0; <= 0x3f800000 -> s; <= 0x7f800000 -> 0x3f800000; else (NaN, negative) -> 0`.
use super::*;
use dxbc_reader::decode::{Register, Selection};

pub const SAT_MEASURED_ADDENDS: [u32; 1] = [0x3e4c_cccd];
pub const SAT_SMALLEST_NORMAL: u32 = 0x0080_0000;
pub const SAT_ONE: u32 = 0x3f80_0000;
pub const SAT_INFINITY: u32 = 0x7f80_0000;

/// (destination lane, src0 component) of an admitted precise `add_sat`.
pub fn add_sat_lanes(r: &SourceInstruction) -> Result<Vec<(u8, u8)>, String> {
    let i = &r.instruction;
    let mut words = vec![0x50050, (r.words.len() + 2) as u32];
    words.extend(&r.words);
    let decoded = dxbc_reader::decode::decode(&words).map_err(|_| "AddSatRawDecodeMismatch")?;
    let mut actual = decoded.instructions.first().ok_or("AddSatRawDecodeMismatch")?.clone();
    actual.word = i.word;
    if decoded.instructions.len() != 1 || format!("{actual:?}") != format!("{i:?}") {
        return Err("AddSatRawDecodeMismatch".into());
    }
    if i.name() != "add" || !i.saturate || i.operands.len() != 3 || r.flags.len() != 1 || r.flags[0] & 1 == 0 || r.reason != PrecisionReason::ExplicitMask {
        return Err("AddSatPolicyUnsupported".into());
    }
    if i.control & !0xf04 != 0
        || !i.extensions.is_empty()
        || i.operands.iter().any(|o| o.modifier != 0 || o.precision != 0 || o.non_uniform || o.indices.iter().any(|x| x.relative.is_some()))
    {
        return Err("AddSatModifierOrControlUnsupported".into());
    }
    let d = &i.operands[0];
    let Selection::Mask(mask) = d.selection else { return Err("AddSatDestinationUnsupported".into()) };
    if mask == 0 || mask & !15 != 0 || d.register != Register::Temp || d.indices.len() != 1 {
        return Err("AddSatDestinationUnsupported".into());
    }
    if i.precise_mask() != mask {
        return Err("AddSatPartialPrecisionUnsupported".into());
    }
    let s = &i.operands[1];
    let c = &i.operands[2];
    if s.register != Register::Temp || s.indices.len() != 1 || s.components != 4 || c.register != Register::Immediate || !c.indices.is_empty() {
        return Err("AddSatInputDomainUnsupported".into());
    }
    let lanes: Vec<u8> = (0..4).filter(|l| mask & (1 << l) != 0).collect();
    if r.destinations.len() != 1 || r.destinations[0].mask != mask || r.destinations[0].lanes != lanes {
        return Err("AddSatDestinationInventoryMismatch".into());
    }
    let pick = |o: &dxbc_reader::decode::Operand, lane: u8| -> Result<u8, String> {
        match o.selection {
            Selection::Scalar(x) if x < 4 => Ok(x),
            Selection::Swizzle(sw) if sw[lane as usize] < 4 => Ok(sw[lane as usize]),
            Selection::Mask(_) if o.register == Register::Immediate => Ok(if o.components == 1 { 0 } else { lane }),
            _ => Err("AddSatSelectionUnsupported".into()),
        }
    };
    lanes
        .iter()
        .map(|&l| {
            let k = pick(c, l)?;
            if !c.immediate.get(k as usize).is_some_and(|v| SAT_MEASURED_ADDENDS.contains(v)) {
                return Err("AddSatAddendNotMeasured".to_string());
            }
            Ok((l, pick(s, l)?))
        })
        .collect()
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

/// The admitted graph around the strict add `s`: returns (x, addend, result).
pub fn add_sat_graph(f: &naga::Function, s: Handle<Expression>) -> Option<(Handle<Expression>, Handle<Expression>, Handle<Expression>)> {
    let Expression::Binary { op: naga::BinaryOperator::Add, left: x, right: c } = f.expressions[s] else { return None };
    if !lit(f, c).is_some_and(|v| SAT_MEASURED_ADDENDS.contains(&v)) || uses865(f, s) != 1 {
        return None;
    }
    let (rb, _) = f.expressions.iter().find(|(_, e)| matches!(e, Expression::As { expr, kind: naga::ScalarKind::Uint, convert: None } if *expr == s))?;
    let cmp = |h: Handle<Expression>, op: naga::BinaryOperator, v: u32| matches!(f.expressions[h], Expression::Binary { op: o, left, right } if o == op && left == rb && lit(f, right) == Some(v));
    let (r3, _) = f.expressions.iter().find(|(_, e)| matches!(**e, Expression::Select { condition, accept, reject }
        if cmp(condition, naga::BinaryOperator::LessEqual, SAT_INFINITY) && lit(f, accept) == Some(SAT_ONE) && lit(f, reject) == Some(0)))?;
    let (r2, _) = f.expressions.iter().find(|(_, e)| matches!(**e, Expression::Select { condition, accept, reject }
        if cmp(condition, naga::BinaryOperator::LessEqual, SAT_ONE) && accept == rb && reject == r3))?;
    let (result, _) = f.expressions.iter().find(|(_, e)| matches!(**e, Expression::Select { condition, accept, reject }
        if cmp(condition, naga::BinaryOperator::Less, SAT_SMALLEST_NORMAL) && lit(f, accept) == Some(0) && reject == r2))?;
    (uses865(f, rb) == 4 && uses865(f, r3) == 1 && uses865(f, r2) == 1).then_some((x, c, result))
}

pub(super) fn check_add_sat(module: &naga::Module, f: &naga::Function, b: &ProducerBinding, r: &SourceInstruction) -> Result<bool, String> {
    let lanes = add_sat_lanes(r)?;
    let n = lanes.len();
    if !b.controlled
        || b.role != ProducerRole::SaturateAdd
        || b.kind != crate::build::Kind::F
        || b.destination != 0
        || b.operands.len() != 2
        || b.width.get() as usize != n
        || b.original_lanes != lanes.iter().map(|l| l.0).collect::<Vec<_>>()
        || b.packed_positions != (0..n as u8).collect::<Vec<_>>()
    {
        return Ok(false);
    }
    let Some((x, c, _)) = add_sat_graph(f, b.producer.expression) else { return Ok(false) };
    let comps: Vec<u8> = lanes.iter().map(|l| l.1).collect();
    if b.operands[0].expression != x || b.operands[1].expression != c || !register_read865(f, x, &r.instruction.operands[1], &comps, true) {
        return Ok(false);
    }
    super::transform::check_binding_type(module, f, b)?;
    Ok(true)
}
