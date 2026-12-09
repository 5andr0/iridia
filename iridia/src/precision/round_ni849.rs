//! Source precise `round_ni` (D3D round toward -inf, `floor`) domain. No arithmetic evaluation.
//!
//! Admitted: every written lane precise, no saturate/modifier/minimum precision/extension,
//! a temp destination, and a temp or immediate source. Anything else is refused, never relaxed.
use super::*;
use dxbc_reader::decode::{Register, Selection};

/// One admitted lane: (destination lane, selected source component).
pub type RoundNiLane = (u8, u8);

/// Re-decode the retained raw words and check the admitted `round_ni` shape.
pub fn round_ni_lanes(r: &SourceInstruction) -> Result<Vec<RoundNiLane>, String> {
    let i = &r.instruction;
    let mut words = vec![0x50050, (r.words.len() + 2) as u32];
    words.extend(&r.words);
    let decoded = dxbc_reader::decode::decode(&words).map_err(|_| "RoundNiRawDecodeMismatch")?;
    let mut actual = decoded
        .instructions
        .first()
        .ok_or("RoundNiRawDecodeMismatch")?
        .clone();
    actual.word = i.word;
    if decoded.instructions.len() != 1 || format!("{actual:?}") != format!("{i:?}") {
        return Err("RoundNiRawDecodeMismatch".into());
    }
    if i.name() != "round_ni"
        || i.operands.len() != 2
        || r.flags.len() != 1
        || r.flags[0] & 1 == 0
        || r.reason != PrecisionReason::ExplicitMask
    {
        return Err("RoundNiPolicyUnsupported".into());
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
        return Err("RoundNiModifierOrControlUnsupported".into());
    }
    let d = &i.operands[0];
    let s = &i.operands[1];
    let Selection::Mask(mask) = d.selection else {
        return Err("RoundNiDestinationUnsupported".into());
    };
    if mask == 0 || mask & !15 != 0 || d.register != Register::Temp || d.indices.len() != 1 {
        return Err("RoundNiDestinationUnsupported".into());
    }
    if i.precise_mask() != mask {
        // A partially precise write would need an ordinary/controlled split; not admitted.
        return Err("RoundNiPartialPrecisionUnsupported".into());
    }
    if !((s.register == Register::Temp && s.indices.len() == 1)
        || (s.register == Register::Immediate && s.indices.is_empty()))
    {
        return Err("RoundNiInputDomainUnsupported".into());
    }
    let lanes: Vec<u8> = (0..4).filter(|l| mask & (1 << l) != 0).collect();
    if r.destinations.len() != 1
        || r.destinations[0].ordinal != 0
        || r.destinations[0].null
        || r.destinations[0].mask != mask
        || r.destinations[0].lanes != lanes
    {
        return Err("RoundNiDestinationInventoryMismatch".into());
    }
    lanes
        .iter()
        .map(|&lane| {
            let selected = match s.selection {
                Selection::Mask(_) if s.register == Register::Immediate => lane,
                Selection::Scalar(c) => c,
                Selection::Swizzle(sw) => sw[lane as usize],
                _ => return Err("RoundNiSelectionUnsupported".to_string()),
            };
            if selected > 3
                || (s.register == Register::Immediate && s.immediate.get(selected as usize).is_none())
            {
                return Err("RoundNiSelectionUnsupported".into());
            }
            Ok((lane, selected))
        })
        .collect()
}

/// The receipt binding for an admitted source `round_ni`: one controlled f32 Floor over all lanes.
pub(super) fn check_round_ni(
    module: &naga::Module,
    f: &naga::Function,
    b: &ProducerBinding,
    r: &SourceInstruction,
) -> Result<bool, String> {
    let lanes = round_ni_lanes(r)?;
    let Expression::Math {
        fun: naga::MathFunction::Floor,
        arg,
        arg1: None,
        arg2: None,
        arg3: None,
    } = f.expressions[b.producer.expression]
    else {
        return Ok(false);
    };
    let positions: Vec<u8> = (0..lanes.len() as u8).collect();
    if !b.controlled
        || b.role != ProducerRole::RoundNi
        || b.kind != crate::build::Kind::F
        || b.scalar_bytes != 4
        || b.destination != 0
        || b.operands.len() != 1
        || b.operands[0].expression != arg
        || b.width.get() as usize != lanes.len()
        || b.input_widths.iter().map(|w| w.get()).collect::<Vec<_>>() != [lanes.len() as u8]
        || b.original_lanes != lanes.iter().map(|l| l.0).collect::<Vec<_>>()
        || b.packed_positions != positions
    {
        return Ok(false);
    }
    super::transform::check_binding_type(module, f, b)?;
    Ok(true)
}
