//! map-foliage849b: float source-operand modifiers on precise add/mul/dp. No arithmetic evaluation.
//!
//! D3D11.3 Functional Specification 22.18: for floating point instructions `_abs` forces the
//! sign positive and negate flips the sign, including on INF; NaN stays NaN with an undefined
//! bit pattern; `-x_abs` is abs first, then negate. These are sign-only operations applied to the
//! source operand before the instruction, so they are carried as explicit `Abs`/`Negate` operand
//! expressions in front of the controlled producer, never folded into it. Integer negate (2's
//! complement), `_sat` and minimum precision are not covered here and stay refused.
use super::*;

/// D3D source modifier codes: none, negate, abs, abs-then-negate.
pub const MODIFIER_NONE: u32 = 0;
pub const MODIFIER_NEG: u32 = 1;
pub const MODIFIER_ABS: u32 = 2;
pub const MODIFIER_ABS_NEG: u32 = 3;

/// Modifiers of the source operands (in source order) of an admitted precise float instruction.
/// Destinations never carry a modifier; integer instructions admit none.
pub fn source_modifiers(r: &SourceInstruction) -> Result<Vec<u32>, &'static str> {
    let i = &r.instruction;
    let (destinations, sources) = i
        .destinations_and_sources()
        .ok_or("PreciseCompoundModifierUnresolved")?;
    if destinations.iter().any(|d| d.modifier != 0) {
        return Err("PreciseCompoundModifierUnresolved");
    }
    let float = matches!(i.name(), "add" | "mul" | "dp2" | "dp3" | "dp4");
    let modifiers: Vec<u32> = sources.iter().map(|s| s.modifier as u32).collect();
    if modifiers.iter().all(|m| *m == MODIFIER_NONE) {
        return Ok(modifiers);
    }
    if !float || modifiers.iter().any(|m| *m > MODIFIER_ABS_NEG) {
        return Err("PreciseCompoundModifierUnresolved");
    }
    // Re-decode the retained raw words: the admitted modifier is the source token's, not a copy.
    let mut words = vec![0x50050, (r.words.len() + 2) as u32];
    words.extend(&r.words);
    let decoded =
        dxbc_reader::decode::decode(&words).map_err(|_| "PreciseSourceModifierDecodeMismatch")?;
    let mut actual = decoded
        .instructions
        .first()
        .ok_or("PreciseSourceModifierDecodeMismatch")?
        .clone();
    actual.word = i.word;
    if decoded.instructions.len() != 1 || format!("{actual:?}") != format!("{i:?}") {
        return Err("PreciseSourceModifierDecodeMismatch");
    }
    Ok(modifiers)
}

/// Peel at most one lane selection that the lifter adds for a partially precise write
/// (a swizzle, or a single-lane index of a vector value).
fn selected(f: &naga::Function, h: Handle<Expression>) -> Handle<Expression> {
    match f.expressions[h] {
        Expression::Swizzle { vector, .. } => vector,
        Expression::AccessIndex { base, .. } => base,
        _ => h,
    }
}

/// The exact modifier chain an operand expression carries, as a D3D modifier code.
pub fn operand_modifier(f: &naga::Function, operand: Handle<Expression>) -> u32 {
    let neg = |h| match f.expressions[h] {
        Expression::Unary { op: naga::UnaryOperator::Negate, expr } => Some(expr),
        _ => None,
    };
    let abs = |h| {
        matches!(
            f.expressions[h],
            Expression::Math { fun: naga::MathFunction::Abs, arg1: None, arg2: None, arg3: None, .. }
        )
    };
    let h = selected(f, operand);
    match neg(h) {
        Some(inner) if abs(inner) => MODIFIER_ABS_NEG,
        Some(inner) if neg(inner).is_some() => u32::MAX, // never produced by a single modifier
        Some(_) => MODIFIER_NEG,
        None if abs(h) => MODIFIER_ABS,
        None => MODIFIER_NONE,
    }
}

/// Every bound operand carries exactly its source operand's modifier and stays the same f32 type.
pub(super) fn check_source_modifiers(
    module: &naga::Module,
    f: &naga::Function,
    b: &ProducerBinding,
    r: &SourceInstruction,
) -> Result<bool, String> {
    let modifiers = source_modifiers(r)?;
    // Low multiply binds its two sources too (integer: always unmodified).
    let sources = modifiers;
    if sources.len() != b.operands.len() {
        return Ok(false);
    }
    let mut t = naga::front::Typifier::new();
    let ctx = naga::proc::ResolveContext::with_locals(module, &f.local_variables, &f.arguments);
    for (k, a) in b.operands.iter().enumerate() {
        if operand_modifier(f, a.expression) != sources[k] {
            return Ok(false);
        }
        if sources[k] == MODIFIER_NONE {
            continue;
        }
        // The modifier chain is f32 and type-preserving from the register value to the operand.
        let h = selected(f, a.expression);
        let mut chain = vec![h];
        if let Expression::Unary { expr, .. } = f.expressions[h] {
            chain.push(expr);
        }
        if let Some(&last) = chain.last() {
            if let Expression::Math { arg, .. } = f.expressions[last] {
                chain.push(arg);
            }
        }
        let mut ty = None;
        for h in chain {
            t.grow(h, &f.expressions, &ctx).map_err(|e| e.to_string())?;
            let inner = t.get(h, &module.types).clone();
            let f32 = matches!(
                inner,
                naga::TypeInner::Scalar(naga::Scalar::F32)
                    | naga::TypeInner::Vector { scalar: naga::Scalar::F32, .. }
            );
            if !f32 || ty.as_ref().is_some_and(|t| *t != inner) {
                return Ok(false);
            }
            ty = Some(inner);
        }
    }
    Ok(true)
}
