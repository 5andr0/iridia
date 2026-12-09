//! map-foliage865: source precise `lt` (D3D float less-than) domain and producer shape.
//! No arithmetic evaluation.
//!
//! D3D semantics (Microsoft Learn "lt (sm4 - asm)"; D3D11.3 Functional Specification 3.1.3.1
//! and 3.1.3.2): per component, the result is 0xFFFFFFFF where `src0 < src1` holds and 0
//! otherwise; "Denorms are flushed before comparison; original source registers are
//! untouched"; "+0 equals -0"; "Comparison with NaN returns false".
//!
//! Admitted lowering, per lane, built by the lifter and re-checked here:
//!
//! ```text
//! bits    = bitcast<u32>(x)
//! flushed = bitcast<f32>(select(bits & 0x80000000, bits, (bits & 0x7f800000) != 0))
//!           -- written as Select { condition: (bits & 0x7f800000) == 0,
//!                                  accept: bits & 0x80000000, reject: bits }
//! less    = flushed(src0) < flushed(src1)      -- controlled LessF32NoRefactoringV1
//! result  = select(0xFFFFFFFF, 0, less)        -- the D3D mask
//! ```
//!
//! The flush is integer-only (exact on every target, independent of the device FP32 denormal
//! mode); it maps every denormal to the zero of the same sign and leaves every other bit
//! pattern (zeros, normals, infinities, NaNs) unchanged. The ordered `<` then never sees a
//! denormal. Admitted: every written lane precise, temp destination, temp sources, no
//! modifier, saturate, minimum precision, extension or relative index. Anything else refuses.
use super::*;
use dxbc_reader::decode::{Register, Selection};

/// One admitted lane: (destination lane, src0 component, src1 component).
pub type LessLane = (u8, u8, u8);

pub const LESS_EXPONENT_MASK: u32 = 0x7f80_0000;
pub const LESS_SIGN_MASK: u32 = 0x8000_0000;

/// Re-decode the retained raw words and check the admitted precise `lt` shape.
pub fn less_lanes(r: &SourceInstruction) -> Result<Vec<LessLane>, String> {
    let i = &r.instruction;
    let mut words = vec![0x50050, (r.words.len() + 2) as u32];
    words.extend(&r.words);
    let decoded = dxbc_reader::decode::decode(&words).map_err(|_| "LessRawDecodeMismatch")?;
    let mut actual = decoded
        .instructions
        .first()
        .ok_or("LessRawDecodeMismatch")?
        .clone();
    actual.word = i.word;
    if decoded.instructions.len() != 1 || format!("{actual:?}") != format!("{i:?}") {
        return Err("LessRawDecodeMismatch".into());
    }
    if i.name() != "lt"
        || i.operands.len() != 3
        || r.flags.len() != 1
        || r.flags[0] & 1 == 0
        || r.reason != PrecisionReason::ExplicitMask
    {
        return Err("LessPolicyUnsupported".into());
    }
    if i.control & !0xf04 != 0
        || !i.extensions.is_empty()
        || i.saturate
        || i.operands.iter().any(|o| {
            o.modifier != 0
                || o.precision != 0
                || o.non_uniform
                || o.indices.iter().any(|x| x.relative.is_some())
        })
    {
        return Err("LessModifierOrControlUnsupported".into());
    }
    let d = &i.operands[0];
    let Selection::Mask(mask) = d.selection else {
        return Err("LessDestinationUnsupported".into());
    };
    if mask == 0 || mask & !15 != 0 || d.register != Register::Temp || d.indices.len() != 1 {
        return Err("LessDestinationUnsupported".into());
    }
    if i.precise_mask() != mask {
        return Err("LessPartialPrecisionUnsupported".into());
    }
    if i.operands[1..]
        .iter()
        .any(|s| s.register != Register::Temp || s.indices.len() != 1 || s.components != 4)
    {
        return Err("LessInputDomainUnsupported".into());
    }
    let lanes: Vec<u8> = (0..4).filter(|l| mask & (1 << l) != 0).collect();
    if r.destinations.len() != 1
        || r.destinations[0].ordinal != 0
        || r.destinations[0].null
        || r.destinations[0].mask != mask
        || r.destinations[0].lanes != lanes
    {
        return Err("LessDestinationInventoryMismatch".into());
    }
    let pick = |s: &dxbc_reader::decode::Operand, lane: u8| -> Result<u8, String> {
        let c = match s.selection {
            Selection::Scalar(c) => c,
            Selection::Swizzle(sw) => sw[lane as usize],
            _ => return Err("LessSelectionUnsupported".into()),
        };
        if c > 3 {
            return Err("LessSelectionUnsupported".into());
        }
        Ok(c)
    };
    lanes
        .iter()
        .map(|&lane| Ok((lane, pick(&i.operands[1], lane)?, pick(&i.operands[2], lane)?)))
        .collect()
}

/// u32 literal lanes of `h`: a literal, or a splat of one.
fn u32_literal(f: &naga::Function, h: Handle<Expression>) -> Option<u32> {
    match f.expressions[h] {
        Expression::Literal(naga::Literal::U32(v)) => Some(v),
        Expression::Splat { value, .. } => u32_literal(f, value),
        _ => None,
    }
}

/// If `h` is exactly the admitted integer denormal flush of some f32 value, return that value.
pub fn flushed_input(f: &naga::Function, h: Handle<Expression>) -> Option<Handle<Expression>> {
    let Expression::As { expr: select, kind: naga::ScalarKind::Float, convert: None } = f.expressions[h]
    else {
        return None;
    };
    let Expression::Select { condition, accept, reject: bits } = f.expressions[select] else {
        return None;
    };
    // 865d (R3): the flushed bits are the raw u32 register read itself (no float reinterpretation).
    let x = bits;
    let Expression::Binary { op: naga::BinaryOperator::Equal, left: exponent, right: zero } =
        f.expressions[condition]
    else {
        return None;
    };
    let Expression::Binary { op: naga::BinaryOperator::And, left: b1, right: em } = f.expressions[exponent]
    else {
        return None;
    };
    let Expression::Binary { op: naga::BinaryOperator::And, left: b2, right: sm } = f.expressions[accept]
    else {
        return None;
    };
    (b1 == bits
        && b2 == bits
        && u32_literal(f, em) == Some(LESS_EXPONENT_MASK)
        && u32_literal(f, sm) == Some(LESS_SIGN_MASK)
        && u32_literal(f, zero) == Some(0))
    .then_some(x)
}

/// Every Select whose condition is `producer` must be the exact D3D mask, and there is one.
pub fn mask_consumers(f: &naga::Function, producer: Handle<Expression>) -> usize {
    let mut good = 0;
    for (_, e) in f.expressions.iter() {
        match *e {
            Expression::Select { condition, accept, reject } if condition == producer => {
                if u32_literal(f, accept) == Some(u32::MAX) && u32_literal(f, reject) == Some(0) {
                    good += 1;
                } else {
                    return usize::MAX;
                }
            }
            Expression::Select { accept, reject, .. } if accept == producer || reject == producer => {
                return usize::MAX
            }
            Expression::Binary { left, right, .. } if left == producer || right == producer => {
                return usize::MAX
            }
            Expression::Unary { expr, .. }
            | Expression::As { expr, .. }
            | Expression::Relational { argument: expr, .. }
            | Expression::Swizzle { vector: expr, .. }
            | Expression::AccessIndex { base: expr, .. }
            | Expression::Splat { value: expr, .. }
                if expr == producer =>
            {
                return usize::MAX
            }
            Expression::Compose { ref components, .. } if components.contains(&producer) => {
                return usize::MAX
            }
            _ => {}
        }
    }
    good
}

/// The receipt binding for an admitted source `lt`: one controlled f32 Less over all lanes, with
/// flushed operands, consumed only as the D3D mask.
pub(super) fn check_less(
    module: &naga::Module,
    f: &naga::Function,
    b: &ProducerBinding,
    r: &SourceInstruction,
) -> Result<bool, String> {
    let lanes = less_lanes(r)?;
    let Expression::Binary { op: naga::BinaryOperator::Less, left, right } =
        f.expressions[b.producer.expression]
    else {
        return Ok(false);
    };
    let positions: Vec<u8> = (0..lanes.len() as u8).collect();
    if !b.controlled
        || b.role != ProducerRole::CompareLess
        || b.kind != crate::build::Kind::B
        || b.scalar_bytes != 4
        || b.destination != 0
        || b.operands.len() != 2
        || b.operands[0].expression != left
        || b.operands[1].expression != right
        || flushed_input(f, left).is_none()
        || flushed_input(f, right).is_none()
        || b.width.get() as usize != lanes.len()
        || b.input_widths.iter().map(|w| w.get()).collect::<Vec<_>>() != [lanes.len() as u8; 2]
        || b.original_lanes != lanes.iter().map(|l| l.0).collect::<Vec<_>>()
        || b.packed_positions != positions
        || mask_consumers(f, b.producer.expression) != 1
        || !(0..2).all(|k| {
            let comps = lanes.iter().map(|l| if k == 0 { l.1 } else { l.2 }).collect::<Vec<_>>();
            flushed_input(f, b.operands[k].expression).is_some_and(|x| {
                register_read865(f, x, &r.instruction.operands[k + 1], &comps, false)
            })
        })
    {
        return Ok(false);
    }
    super::transform::check_binding_type(module, f, b)?;
    Ok(true)
}
