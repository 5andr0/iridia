use super::*;
use dxbc_reader::decode::{Register, Selection};
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactLane {
    pub destination: u8,
    pub selected_source: u8,
    pub bits: u32,
    pub marked: bool,
}
/// Checked ordinary-temp immediate domain; all written lanes are retained, including unmarked lanes.
pub fn exact_immediate_lanes(r: &SourceInstruction) -> Result<Vec<ExactLane>, String> {
    let i = &r.instruction;
    let mut tokens = vec![0x50050, (r.words.len() + 2) as u32];
    tokens.extend_from_slice(&r.words);
    let decoded = dxbc_reader::decode::decode(&tokens).map_err(|_| "ExactMoveRawDecodeMismatch")?;
    if decoded.instructions.len() != 1 {
        return Err("ExactMoveRawDecodeMismatch".into());
    }
    let mut actual = decoded.instructions[0].clone();
    actual.word = i.word;
    if format!("{actual:?}") != format!("{i:?}") {
        return Err("ExactMoveRawDecodeMismatch".into());
    }
    if r.flags.len() != 1 || r.flags[0] & 1 == 0 {
        return Err("ExactMoveSourcePolicyMismatch".into());
    }

    if i.name() != "mov" || i.operands.len() != 2 || i.precise_mask() == 0 {
        return Err("ExactMoveOpcodeUnsupported".into());
    }
    if i.control & !0xf04 != 0
        || !i.extensions.is_empty()
        || i.saturate
        || i.operands.iter().any(|o| o.modifier != 0 || o.non_uniform)
    {
        return Err("ExactMoveModifierUnsupported".into());
    }
    if i.operands.iter().any(|o| o.precision != 0) {
        return Err("ExactMoveMinimumPrecisionUnsupported".into());
    }
    let d = &i.operands[0];
    let s = &i.operands[1];
    if d.register != Register::Temp
        || d.indices.len() != 1
        || d.indices[0].relative.is_some()
        || s.register != Register::Immediate
        || !s.indices.is_empty()
    {
        return Err("ExactMoveOperandDomainUnsupported".into());
    }
    let Selection::Mask(mask) = d.selection else {
        return Err("ExactMoveDestinationUnsupported".into());
    };
    if mask == 0 || mask & !15 != 0 || i.precise_mask() & !mask != 0 {
        return Err("ExactMoveMaskUnsupported".into());
    }
    let expected_lanes = (0..4u8)
        .filter(|l| mask & (1 << l) != 0)
        .collect::<Vec<_>>();
    if r.reason != PrecisionReason::ExplicitMask
        || r.destinations.len() != 1
        || r.destinations[0].ordinal != 0
        || r.destinations[0].null
        || r.destinations[0].mask != mask
        || r.destinations[0].lanes != expected_lanes
    {
        return Err("ExactMoveDestinationInventoryMismatch".into());
    }
    let mut lanes = vec![];
    for destination in 0..4u8 {
        if mask & (1 << destination) != 0 {
            let selected_source = match s.selection {
                Selection::Mask(_) => destination,
                Selection::Scalar(c) => c,
                Selection::Swizzle(sw) => sw[destination as usize],
                Selection::None => return Err("ExactMoveSelectionUnsupported".into()),
            };
            let bits = *s
                .immediate
                .get(selected_source as usize)
                .ok_or("ExactMoveSelectionUnsupported")?;
            // 849c: a DXBC immediate mov is a raw 32-bit copy (D3D11 float rules: data movement
            // does not manipulate the data). The lifter stores u32 literal bits, so +0/-0,
            // denormals, INF and NaN payloads are carried bit-exactly; consumers keep their own
            // source semantics. No exponent class is refused here any more.
            lanes.push(ExactLane {
                destination,
                selected_source,
                bits,
                marked: i.precise_mask() & (1 << destination) != 0,
            });
        }
    }
    Ok(lanes)
}
#[derive(Clone, Debug)]
pub struct ExactAssignment {
    pub pointer: OwnedExpression,
    pub value: OwnedExpression,
    pub lanes: Vec<ExactLane>,
}
#[derive(Clone, Debug)]
pub struct DischargedExactImmediate {
    pub source_word: usize,
    pub assignments: Vec<ExactAssignment>,
    pub dispositions: Vec<ExactLaneDisposition>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactOwnerProof {
    pub owner: FunctionOwner,
    pub analysis: exact_eval::Analysis,
}
impl PrecisionReceipt {
    pub fn exact_moves(&self) -> &[DischargedExactImmediate] {
        &self.exact_moves
    }
    pub fn dead_exact_uses(&self) -> &[DeadExactUse] {
        &self.dead_exact_uses
    }
    pub fn exact_proofs(&self) -> &[ExactOwnerProof] {
        &self.exact_proofs
    }
    /// Trusted lifter construction only, like bind(). Sealing independently checks actual statements and bits.
    pub fn bind_exact_assignment(
        &mut self,
        source_word: usize,
        pointer: OwnedExpression,
        value: OwnedExpression,
        lanes: Vec<ExactLane>,
    ) {
        let i = if let Some(i) = self
            .exact_moves
            .iter()
            .position(|m| m.source_word == source_word)
        {
            i
        } else {
            self.exact_moves.push(DischargedExactImmediate {
                source_word,
                assignments: vec![],
                dispositions: vec![],
            });
            self.exact_moves.len() - 1
        };
        self.exact_moves[i].assignments.push(ExactAssignment {
            pointer,
            value,
            lanes,
        });
    }
    pub(super) fn analyze_exact(&self, m: &naga::Module) -> Result<Vec<ExactOwnerProof>, String> {
        let mut owners = vec![];
        for mov in &self.exact_moves {
            let r = self
                .records
                .iter()
                .find(|r| r.word == mov.source_word)
                .ok_or("ExactMoveSourceMissing")?;
            if !self.visited.contains(&r.word) {
                return Err("ExactMoveUnvisitedBinding".into());
            }
            let expected = exact_immediate_lanes(r)?;
            let mut actual = vec![];
            for a in &mov.assignments {
                if a.pointer.owner != a.value.owner
                    || a.pointer.module_revision != self.revision
                    || a.value.module_revision != self.revision
                {
                    return Err("ExactMoveOwnerRevisionMismatch".into());
                }
                if !owners.contains(&a.pointer.owner) {
                    owners.push(a.pointer.owner.clone())
                }
                actual.extend(a.lanes.clone());
            }
            if actual != expected {
                return Err("ExactMoveSourceLaneCoverageMismatch".into());
            }
        }
        let mut proofs = vec![];
        for owner in owners {
            let f = super::transform::function(m, &owner)?;
            let mut seeds = vec![];
            for mov in &self.exact_moves {
                for a in &mov.assignments {
                    if a.pointer.owner == owner {
                        // No numerical convert or inferred float literal is an assignment proof.
                        fn raw(
                            f: &naga::Function,
                            h: Handle<Expression>,
                            lane: usize,
                        ) -> Option<u32> {
                            match &f.expressions[h] {
                                Expression::Literal(naga::Literal::U32(b)) if lane == 0 => Some(*b),
                                Expression::Compose { components, .. } => {
                                    raw(f, *components.get(lane)?, 0)
                                }
                                Expression::AccessIndex { base, index } => {
                                    raw(f, *base, *index as usize)
                                }
                                _ => None,
                            }
                        }
                        let destination_first = match f.expressions[a.pointer.expression] {
                            Expression::LocalVariable(_) => 0,
                            Expression::AccessIndex { base, index }
                                if matches!(f.expressions[base], Expression::LocalVariable(_)) =>
                            {
                                index as u8
                            }
                            _ => return Err("ExactMoveAssignmentPointerUnsupported".into()),
                        };
                        for (k, l) in a.lanes.iter().enumerate() {
                            if raw(f, a.value.expression, k) != Some(l.bits)
                                || destination_first + k as u8 != l.destination
                            {
                                return Err("ExactMoveAssignmentLiteralOrLaneMismatch".into());
                            }
                        }
                        seeds.push(exact_eval::Seed {
                            pointer: a.pointer.expression,
                            value: a.value.expression,
                            lanes: a
                                .lanes
                                .iter()
                                .enumerate()
                                .map(|(k, l)| (k as u8, l.bits, mov.source_word, l.destination))
                                .collect(),
                        });
                    }
                }
            }
            proofs.push(ExactOwnerProof {
                owner: owner.clone(),
                analysis: self.analyze_resources648(m,&owner,&seeds,&[])?,
            });
        }
        Ok(proofs)
    }
    pub(super) fn validate_exact(&self, m: &naga::Module) -> Result<(), String> {
        let actual = self.analyze_exact(m)?;
        if actual != self.exact_proofs {
            return Err("ExactMoveReachingUseMismatch".into());
        }
        let mut expected = self.clone();
        expected.refresh_exact(m)?;
        if self
            .exact_moves
            .iter()
            .zip(&expected.exact_moves)
            .any(|(a, b)| a.dispositions != b.dispositions)
        {
            return Err("ExactMoveDispositionMismatch".into());
        }
        Ok(())
    }
    pub(super) fn refresh_exact(&mut self, m: &naga::Module) -> Result<(), String> {
        self.exact_proofs = self.analyze_exact(m)?;
        for mov in &mut self.exact_moves {
            mov.dispositions = mov
                .assignments
                .iter()
                .flat_map(|a| &a.lanes)
                .map(|l| {
                    let uses = self
                        .exact_proofs
                        .iter()
                        .flat_map(|p| &p.analysis.uses)
                        .filter(|u| u.atom.origin == Some((mov.source_word, l.destination)))
                        .count();
                    if uses == 0 {
                        ExactLaneDisposition::DeadPureCopy {
                            destination: l.destination,
                        }
                    } else {
                        ExactLaneDisposition::ArithmeticUses {
                            destination: l.destination,
                            uses,
                        }
                    }
                })
                .collect();
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct DeadExactUse {
    pub owner: FunctionOwner,
    pub usage: exact_eval::Use,
    pub removed_at_revision: u32,
    pub pre_module: String,
}

/// DeadPureCopy is a proof of no escaping/observed arithmetic use, not a claim that a store was removed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExactLaneDisposition {
    ArithmeticUses { destination: u8, uses: usize },
    DeadPureCopy { destination: u8 },
}
