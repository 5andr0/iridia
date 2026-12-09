//! Source scalar EXP and opaque reaching-use proof. No exponential evaluation.
use super::*;
use dxbc_reader::decode::{Register, Selection};
impl ProducerBinding {
    pub fn control(&self) -> Option<naga::ArithmeticControl> {
        (self.controlled && !matches!(self.role, ProducerRole::SampleExplicitLod648 | ProducerRole::RawLoad582 | ProducerRole::RegisterCopy | ProducerRole::ConditionalMove | ProducerRole::LogicalShift))
            .then_some(if self.role == ProducerRole::Exp2Scalar {
                naga::ArithmeticControl::Exp2F32NoRefactoringV1
            } else if matches!(self.role, ProducerRole::RoundNi | ProducerRole::FracFloor) {
                naga::ArithmeticControl::FloorF32NoRefactoringV1
            } else if self.role == ProducerRole::SaturateAdd {
                naga::ArithmeticControl::AddF32StrictV1
            } else if ToleranceOp::of_role(self.role).is_some() {
                naga::ArithmeticControl::ToleranceF32NoRefactoringV1
            } else if matches!(self.role, ProducerRole::CompareLess | ProducerRole::MaxCompare) {
                naga::ArithmeticControl::LessF32NoRefactoringV1
            } else {
                naga::ArithmeticControl::NoContraction
            })
    }
}
pub fn scalar_exp_lane(r: &SourceInstruction) -> Result<(u8, u8), String> {
    let i = &r.instruction;
    let mut words = vec![0x50050, (r.words.len() + 2) as u32];
    words.extend(&r.words);
    let decoded = dxbc_reader::decode::decode(&words).map_err(|_| "ExpRawDecodeMismatch")?;
    let mut actual = decoded
        .instructions
        .first()
        .ok_or("ExpRawDecodeMismatch")?
        .clone();
    actual.word = i.word;
    if decoded.instructions.len() != 1 || format!("{actual:?}") != format!("{i:?}") {
        return Err("ExpRawDecodeMismatch".into());
    }
    if i.name() != "exp"
        || i.operands.len() != 2
        || r.flags.len() != 1
        || r.flags[0] & 1 == 0
        || r.reason != PrecisionReason::ExplicitMask
    {
        return Err("ExpPolicyUnsupported".into());
    }
    if i.control & !0xf04 != 0
        || !i.extensions.is_empty()
        || i.saturate
        || i.operands.iter().any(|o| {
            o.modifier != 0
                || o.precision != 0
                || o.non_uniform
                || o.indices.iter().any(|i| i.relative.is_some())
        })
    {
        return Err("ExpModifierOrControlUnsupported".into());
    }
    let d = &i.operands[0];
    let s = &i.operands[1];
    let Selection::Mask(mask) = d.selection else {
        return Err("ExpDestinationUnsupported".into());
    };
    if mask.count_ones() != 1
        || mask & !15 != 0
        || i.precise_mask() != mask
        || d.register != Register::Temp
        || d.indices.len() != 1
    {
        return Err("ExpScalarShapeUnsupported".into());
    }
    if !((s.register == Register::Temp && s.indices.len() == 1)
        || (s.register == Register::Immediate && s.indices.is_empty()))
    {
        return Err("ExpInputDomainUnsupported".into());
    }
    let lane = mask.trailing_zeros() as u8;
    let selected = selected_lane(s.selection, lane)?;
    if selected > 3
        || (s.register == Register::Immediate && s.immediate.get(selected as usize).is_none())
    {
        return Err("ExpSelectionUnsupported".into());
    }
    if r.destinations.len() != 1
        || r.destinations[0].ordinal != 0
        || r.destinations[0].null
        || r.destinations[0].mask != mask
        || r.destinations[0].lanes != [lane]
    {
        return Err("ExpDestinationInventoryMismatch".into());
    }
    Ok((lane, selected))
}
fn selected_lane(s: Selection, lane: u8) -> Result<u8, String> {
    Ok(match s {
        Selection::Mask(_) => lane,
        Selection::Scalar(c) => c,
        Selection::Swizzle(sw) => sw[lane as usize],
        Selection::None => return Err("ExpSelectionUnsupported".into()),
    })
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnaryUse {
    pub source_word: usize,
    pub source_operand: usize,
    pub source_lane: u8,
    pub edge: exact_eval::Use,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnaryDisposition {
    ProtectedConsumers,
    DeadPureCopy,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnaryProof {
    pub producer: OwnedExpression,
    pub source_word: usize,
    pub destination_lane: u8,
    pub input_lane: u8,
    pub uses: Vec<UnaryUse>,
    pub disposition: UnaryDisposition,
    pub analysis: exact_eval::Analysis,
}
#[derive(Clone, Debug)]
pub struct DeadUnaryUse {
    pub proof: UnaryProof,
    pub usage: UnaryUse,
    pub removed_at_revision: u32,
    pub pre_module: String,
}
impl PrecisionReceipt {
    pub fn unary_proofs(&self) -> &[UnaryProof] {
        &self.unary_proofs
    }
    pub fn dead_unary_uses(&self) -> &[DeadUnaryUse] {
        &self.dead_unary_uses
    }
    pub(super) fn analyze_unary(&self, m: &naga::Module) -> Result<Vec<UnaryProof>, String> {
        let mut out = vec![];
        for b in self
            .bindings
            .iter()
            .filter(|b| matches!(b.role,ProducerRole::Exp2Scalar|ProducerRole::SampleExplicitLod648))
        {
            let source = self
                .records
                .iter()
                .find(|r| r.word == b.source_word)
                .ok_or("ExpSourceMissing")?;
            let (destination_lane, input_lane) = if b.role==ProducerRole::SampleExplicitLod648{sample_source648(source)?;(source.destinations[0].lanes[0],0)}else{scalar_exp_lane(source)?};
            let analysis = self.analyze_resources648(m,&b.producer.owner,&[],&[b.producer.expression])?;
            let mut uses = vec![];
            for edge in analysis.uses.iter().filter(|u| u.atom.opaque.is_some()) {
                let consumer = self
                    .bindings
                    .iter()
                    .find(|c| {
                        c.producer.owner == b.producer.owner
                            && c.producer.expression == edge.producer
                            && c.control() == Some(naga::ArithmeticControl::NoContraction)
                    })
                    .ok_or("ExpConsumerWithoutSourceControl")?;
                if consumer.operands.get(edge.ordinal).map(|a| a.expression) != Some(edge.operand) {
                    return Err("ExpConsumerOperandMismatch".into());
                }
                let r = self
                    .records
                    .iter()
                    .find(|r| r.word == consumer.source_word)
                    .ok_or("ExpConsumerSourceMissing")?;
                let (destinations, sources) = r
                    .instruction
                    .destinations_and_sources()
                    .ok_or("ExpConsumerSourceUnsupported")?;
                let lane = if consumer.role == ProducerRole::DotBroadcast {
                    edge.lane
                } else {
                    *consumer
                        .original_lanes
                        .get(edge.lane as usize)
                        .ok_or("ExpConsumerLaneMismatch")?
                };
                let operand = sources
                    .get(edge.ordinal)
                    .ok_or("ExpConsumerOperandMissing")?;
                if operand.modifier != 0
                    || operand.precision != 0
                    || operand.non_uniform
                    || operand.indices.iter().any(|i| i.relative.is_some())
                {
                    return Err("ExpConsumerModifierUnsupported".into());
                }
                uses.push(UnaryUse {
                    source_word: r.word,
                    source_operand: destinations.len() + edge.ordinal,
                    source_lane: selected_lane(operand.selection, lane)?,
                    edge: edge.clone(),
                });
            }
            let disposition = if uses.is_empty() {
                UnaryDisposition::DeadPureCopy
            } else {
                UnaryDisposition::ProtectedConsumers
            };
            out.push(UnaryProof {
                producer: b.producer.clone(),
                source_word: b.source_word,
                destination_lane,
                input_lane,
                uses,
                disposition,
                analysis,
            });
        }
        Ok(out)
    }
    pub(super) fn refresh_unary(&mut self, m: &naga::Module) -> Result<(), String> {
        self.unary_proofs = self.analyze_unary(m)?;
        Ok(())
    }
    pub(super) fn validate_unary(&self, m: &naga::Module) -> Result<(), String> {
        if self.unary_proofs != self.analyze_unary(m)? {
            return Err("ExpReachingUseMismatch".into());
        }
        Ok(())
    }
    pub(super) fn check_unary_compaction(
        &self,
        next: &mut Self,
        post: &naga::Module,
        remap: &impl Fn(&OwnedExpression) -> Result<Option<OwnedExpression>, String>,
        pre: &naga::Module,
    ) -> Result<(), String> {
        let mut expected = vec![];
        for p in &self.unary_proofs {
            let origin = remap(&p.producer)?;
            for u in &p.uses {
                let mut old = p.producer.clone();
                old.expression = u.edge.producer;
                if let Some(consumer) = remap(&old)? {
                    let origin = origin.as_ref().ok_or("ExpLiveOriginRemoved")?;
                    old.expression = u.edge.operand;
                    let operand = remap(&old)?.ok_or("ExpLiveOperandRemoved")?;
                    if origin.owner != consumer.owner || operand.owner != consumer.owner {
                        return Err("ExpCompactionOwnerMismatch".into());
                    }
                    let mut u = u.clone();
                    u.edge.producer = consumer.expression;
                    u.edge.operand = operand.expression;
                    u.edge.atom.opaque = Some(origin.expression);
                    expected.push((p.source_word, u));
                } else {
                    next.dead_unary_uses.push(DeadUnaryUse {
                        proof: p.clone(),
                        usage: u.clone(),
                        removed_at_revision: self.revision + 1,
                        pre_module: module_identity(pre),
                    });
                }
            }
        }
        let actual = next
            .analyze_unary(post)?
            .into_iter()
            .flat_map(|p| p.uses.into_iter().map(move |u| (p.source_word, u)))
            .collect::<Vec<_>>();
        if actual != expected {
            return Err("ExpCompactionUseMismatch".into());
        }
        Ok(())
    }
}
