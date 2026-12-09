use super::*;
use naga::correspondence::{Disposition, ExpressionRef, Owner};

/// Execution-local fingerprint; package/source identities pin the Debug representation.
pub fn module_identity(module: &naga::Module) -> String {
    super::scope1204::identity(module, || {
        super::scope1204::hash_text(format!("{module:?}").as_bytes())
    })
}
#[derive(Clone, Debug)]
pub struct DeadProducer {
    pub binding: ProducerBinding,
    pub removed_at_revision: u32,
    pub pre_module: String,
    pub reason: &'static str,
}
#[derive(Clone, Debug)]
pub enum TransformKind {
    VertexBody {
        entry: usize,
        function: Handle<naga::Function>,
    },
    Compaction,
    ResourceBindings,
    Interface,
    ExactZeroLod,
    CallerNull,
}
#[derive(Clone, Debug)]
pub struct ReceiptTransform {
    pub kind: TransformKind,
    pub pre_module: String,
    pub post_module: String,
    pub pre_receipt: String,
    pub post_receipt: String,
    pub revision: u32,
    pub replacements: Vec<Replacement>,
    pub resources: Vec<ResourceChange>,
}
#[derive(Clone, Debug)]
pub struct ResourceChange {
    pub global: Handle<naga::GlobalVariable>,
    pub old: naga::GlobalVariable,
    pub new: naga::GlobalVariable,
    pub old_type: naga::TypeInner,
    pub new_type: naga::TypeInner,
}
#[derive(Clone, Debug)]
pub struct Replacement {
    pub reference: OwnedExpression,
    pub old: Expression,
    pub new: Expression,
}
pub fn reference(r: &OwnedExpression) -> ExpressionRef {
    ExpressionRef {
        owner: match r.owner {
            FunctionOwner::Function(h) => Owner::Function(h),
            FunctionOwner::EntryPoint { index, .. } => Owner::EntryPoint(index),
        },
        expression: r.expression,
    }
}
pub(super) fn function<'a>(
    m: &'a naga::Module,
    o: &FunctionOwner,
) -> Result<&'a naga::Function, String> {
    match o {
        FunctionOwner::Function(h) => m.functions.try_get(*h).map_err(|_| "owner missing".into()),
        FunctionOwner::EntryPoint { index, name } => m
            .entry_points
            .get(*index)
            .filter(|e| e.name == *name)
            .map(|e| &e.function)
            .ok_or("entry missing".into()),
    }
}
fn owner(m: &naga::Module, o: Owner) -> Result<FunctionOwner, String> {
    Ok(match o {
        Owner::Function(h) => {
            m.functions
                .try_get(h)
                .map_err(|_| "mapped function missing")?;
            FunctionOwner::Function(h)
        }
        Owner::EntryPoint(index) => FunctionOwner::EntryPoint {
            index,
            name: m
                .entry_points
                .get(index)
                .ok_or("mapped entry missing")?
                .name
                .clone(),
        },
    })
}
pub(super) fn check_binding_type(
    m: &naga::Module,
    f: &naga::Function,
    b: &ProducerBinding,
) -> Result<(), String> {
    super::scope1204::with_types(m, f, b.producer.expression, |t| {
        for (h, width) in std::iter::once((b.producer.expression, b.width)).chain(
            b.operands
                .iter()
                .zip(&b.input_widths)
                .map(|(a, w)| (a.expression, *w)),
        ) {
            let (scalar, n) = match t.get(h, &m.types) {
                naga::TypeInner::Scalar(s) => (*s, 1),
                naga::TypeInner::Vector { size, scalar } => (*scalar, *size as u8),
                _ => return Err("PreciseBindingTypeMismatch".into()),
            };
            if matches!(b.role, ProducerRole::CompareLess | ProducerRole::MaxCompare) {
                // 865: bool comparison result over f32 operands of the same lane count.
                let producer = h == b.producer.expression;
                let ok = if producer {
                    scalar.kind == naga::ScalarKind::Bool && scalar.width == naga::BOOL_WIDTH
                } else {
                    scalar == naga::Scalar::F32
                };
                if b.kind != crate::build::Kind::B || b.scalar_bytes != 4 || !ok || n != width.get() {
                    return Err("PreciseBindingTypeMismatch".into());
                }
                continue;
            }
            let expected = match b.kind {
                crate::build::Kind::F => naga::ScalarKind::Float,
                crate::build::Kind::U => naga::ScalarKind::Uint,
                _ => return Err("unsupported receipt kind".into()),
            };
            if scalar.kind != expected || scalar.width != b.scalar_bytes || n != width.get() {
                return Err("PreciseBindingTypeMismatch".into());
            }
        }
        Ok(())
    })
}
impl PrecisionReceipt {
    pub fn revision(&self) -> u32 {
        self.revision
    }
    pub fn dead(&self) -> &[DeadProducer] {
        &self.dead
    }
    pub fn transforms(&self) -> &[ReceiptTransform] {
        &self.transforms
    }
    pub fn identity(&self) -> String {
        // Self-digests are omitted to avoid circular hashing; the complete transition data is included.
        let mut history = self.transforms.clone();
        // Raw source declarations are immutable source identity, never remapped handles.
        let raw = format!("{:?}", self.raw_declarations582);
        for t in &mut history {
            t.post_receipt.clear();
        }
        super::scope1204::hash_text(
            format!(
                "{:?}{:?}{:?}{:?}{:?}{:?}{:?}{:?}{:?}{:?}{:?}{:?}{raw}",
                self.unary_proofs,
                self.dead_unary_uses,
                self.dead_exact_uses,
                self.exact_moves,
                self.exact_proofs,
                self.records,
                self.bindings,
                self.visited,
                self.dead,
                self.revision,
                self.module_identity,
                history
            )
            .as_bytes(),
        )
    }
    pub fn seal_initial(&mut self, m: &naga::Module, source: Option<&str>) -> Result<(), String> {
        if self.module_identity.is_some() || self.revision != 0 {
            return Err("receipt already sealed".into());
        }
        let mut next = self.clone();
        next.refresh_exact(m)?;
        next.refresh_unary(m)?;
        next.validate(m, source)?;
        *self = next;
        self.module_identity = Some(module_identity(m));
        Ok(())
    }
    fn begin(&self, pre: &naga::Module) -> Result<(), String> {
        if self.is_precision_bearing() && self.module_identity.is_none() {
            return Err("PreciseUnsealedReceipt".into());
        }
        self.validate(pre, self.records.first().map(|r| r.source_sha.as_str()))
    }
    fn finish(
        &mut self,
        pre: &naga::Module,
        post: &naga::Module,
        kind: TransformKind,
        old_id: String,
        replacements: Vec<Replacement>,
    ) -> Result<(), String> {
        let _post = super::scope1204::ModuleScope::enter(post);
        self.revision = self
            .revision
            .checked_add(1)
            .ok_or("receipt revision overflow")?;
        for b in &mut self.bindings {
            b.producer.module_revision = self.revision;
            for a in &mut b.operands {
                a.module_revision = self.revision;
            }
        }
        for mov in &mut self.exact_moves {
            for a in &mut mov.assignments {
                a.pointer.module_revision = self.revision;
                a.value.module_revision = self.revision;
            }
        }
        self.refresh_exact(post)?;
        self.refresh_unary(post)?;
        self.module_identity = Some(module_identity(post));
        self.validate(post, self.records.first().map(|r| r.source_sha.as_str()))?;
        let post_receipt = String::new();
        let resources = if matches!(kind, TransformKind::ResourceBindings) {
            pre.global_variables
                .iter()
                .filter_map(|(h, g)| {
                    post.global_variables
                        .try_get(h)
                        .ok()
                        .filter(|n| format!("{g:?}") != format!("{n:?}"))
                        .map(|n| ResourceChange {
                            global: h,
                            old: g.clone(),
                            new: n.clone(),
                            old_type: pre.types[g.ty].inner.clone(),
                            new_type: post.types[n.ty].inner.clone(),
                        })
                })
                .collect()
        } else {
            vec![]
        };
        self.transforms.push(ReceiptTransform {
            kind,
            pre_module: module_identity(pre),
            post_module: module_identity(post),
            pre_receipt: old_id,
            post_receipt,
            revision: self.revision,
            replacements,
            resources,
        });
        let digest = self.identity();
        self.transforms.last_mut().unwrap().post_receipt = digest;
        Ok(())
    }
    /// Exact source-body clone, with only entry bindings removed; wrapper has no source controls.
    pub fn relocate_vertex_body(
        &self,
        pre: &naga::Module,
        post: &naga::Module,
        entry: usize,
        h: Handle<naga::Function>,
    ) -> Result<Self, String> {
        let _pre = super::scope1204::ModuleScope::enter(pre);
        self.begin(pre)?;
        if self.is_precision_bearing()
            && self
                .transforms
                .iter()
                .any(|t| matches!(t.kind, TransformKind::VertexBody { .. }))
        {
            return Err("PreciseRepeatedStageWrapperLifecycleUnsupported".into());
        }
        for (h, t) in pre.types.iter() {
            if post.types.get_handle(h).ok() != Some(t) {
                return Err("PreciseRelocationTypeMutation".into());
            }
        }
        for (h, g) in pre.global_variables.iter() {
            if format!("{g:?}")
                != format!(
                    "{:?}",
                    post.global_variables
                        .try_get(h)
                        .map_err(|_| "global missing")?
                )
            {
                return Err("PreciseRelocationGlobalMutation".into());
            }
        }
        let ep = pre.entry_points.get(entry).ok_or("old entry missing")?;
        if ep.stage != naga::ShaderStage::Vertex {
            return Err("unsupported phase relocation".into());
        }
        let mut expected = ep.function.clone();
        expected.name = Some("d2r_original_vertex_body52".into());
        for a in &mut expected.arguments {
            a.binding = None;
        }
        if let Some(r) = &mut expected.result {
            r.binding = None;
        }
        if format!("{expected:?}")
            != format!(
                "{:?}",
                post.functions
                    .try_get(h)
                    .map_err(|_| "relocated function missing")?
            )
            || !post.entry_points[entry]
                .function
                .expression_controls
                .is_empty()
        {
            return Err("PreciseBodyRelocationMismatch".into());
        }
        // Other original owners cannot be changed as part of an entry-body relocation.
        for (old_h, old_f) in pre.functions.iter() {
            if format!("{old_f:?}")
                != format!(
                    "{:?}",
                    post.functions
                        .try_get(old_h)
                        .map_err(|_| "old function missing")?
                )
            {
                return Err("PreciseUnmappedOtherOwnerMutation".into());
            }
        }
        let wrapper = &post.entry_points[entry].function;
        let calls = wrapper
            .body
            .iter()
            .filter_map(|s| {
                if let naga::Statement::Call {
                    function,
                    arguments,
                    result,
                } = s
                {
                    Some((*function, arguments, result))
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        if calls.len() != 1 || calls[0].0 != h || calls[0].1.len() != expected.arguments.len() {
            return Err("PreciseRelocationWrapperCallMismatch".into());
        }
        if !matches!(wrapper.body.last(),Some(naga::Statement::Return{value}) if value==calls[0].2)
        {
            return Err("PreciseRelocationWrapperReturnMismatch".into());
        }
        let mut next = self.clone();
        for b in &mut next.bindings {
            if b.producer.owner
                == (FunctionOwner::EntryPoint {
                    index: entry,
                    name: ep.name.clone(),
                })
            {
                b.producer.owner = FunctionOwner::Function(h);
                for a in &mut b.operands {
                    a.owner = FunctionOwner::Function(h);
                }
            }
        }
        for mov in &mut next.exact_moves {
            for a in &mut mov.assignments {
                if a.pointer.owner
                    == (FunctionOwner::EntryPoint {
                        index: entry,
                        name: ep.name.clone(),
                    })
                {
                    a.pointer.owner = FunctionOwner::Function(h);
                    a.value.owner = FunctionOwner::Function(h);
                }
            }
        }
        next.finish(
            pre,
            post,
            TransformKind::VertexBody { entry, function: h },
            self.identity(),
            vec![],
        )?;
        Ok(next)
    }
    /// Runs the actual compactor itself: a caller cannot submit a stale/fabricated report.
    pub fn compact(
        &self,
        pre: &naga::Module,
        keep: naga::compact::KeepUnused,
    ) -> Result<(naga::Module, Self, naga::correspondence::CompactionReport), String> {
        let _pre = super::scope1204::ModuleScope::enter(pre);
        self.begin(pre)?;
        let mut post = pre.clone();
        let report = naga::compact::compact_with_report(&mut post, keep);
        if report.revision != 2 {
            return Err("compaction report revision".into());
        }
        let remap = |r: &OwnedExpression| -> Result<Option<OwnedExpression>, String> {
            let old = reference(r);
            let row = report
                .owners
                .iter()
                .find(|x| x.old == old.owner)
                .ok_or("owner map missing")?;
            match row
                .expressions
                .iter()
                .find(|(h, _)| *h == r.expression)
                .ok_or("expression map missing")?
                .1
            {
                Disposition::Removed => Ok(None),
                Disposition::Survives(e) => Ok(Some(OwnedExpression {
                    owner: owner(&post, e.owner)?,
                    expression: e.expression,
                    module_revision: r.module_revision,
                })),
            }
        };
        let mut next = self.clone();
        next.bindings.clear();
        for mov in &mut next.exact_moves {
            for a in &mut mov.assignments {
                a.pointer =
                    remap(&a.pointer)?.ok_or("ExactMoveAssignmentPointerRemovedUnsupported")?;
                a.value = remap(&a.value)?.ok_or("ExactMoveAssignmentValueRemovedUnsupported")?;
            }
        }
        for b in &self.bindings {
            match remap(&b.producer)? {
                None => next.dead.push(DeadProducer {
                    binding: b.clone(),
                    removed_at_revision: self.revision + 1,
                    pre_module: module_identity(pre),
                    reason: "actual compaction removed pure arithmetic result",
                }),
                Some(p) => {
                    let mut b = b.clone();
                    b.producer = p;
                    b.operands = b
                        .operands
                        .iter()
                        .map(|r| remap(r)?.ok_or("live producer operand removed".into()))
                        .collect::<Result<_, String>>()?;
                    next.bindings.push(b);
                }
            }
        }
        // Map each actual use independently through the compactor, never through equal handles.
        let mut expected = vec![];
        for proof in &self.exact_proofs {
            for usage in &proof.analysis.uses {
                if usage.atom.origin.is_none() {
                    continue;
                }
                let old = OwnedExpression {
                    module_revision: self.revision,
                    owner: proof.owner.clone(),
                    expression: usage.producer,
                };
                if let Some(producer) = remap(&old)? {
                    let operand = remap(&OwnedExpression {
                        expression: usage.operand,
                        ..old
                    })?
                    .ok_or("ExactMoveLiveOperandRemoved")?;
                    if operand.owner != producer.owner {
                        return Err("ExactMoveCompactionOwnerMismatch".into());
                    }
                    let mut u = usage.clone();
                    u.producer = producer.expression;
                    u.operand = operand.expression;
                    expected.push((producer.owner, u));
                } else {
                    next.dead_exact_uses.push(DeadExactUse {
                        owner: proof.owner.clone(),
                        usage: usage.clone(),
                        removed_at_revision: self.revision + 1,
                        pre_module: module_identity(pre),
                    });
                }
            }
        }
        let actual = next
            .analyze_exact(&post)?
            .into_iter()
            .flat_map(|p| {
                p.analysis
                    .uses
                    .into_iter()
                    .filter(|u| u.atom.origin.is_some())
                    .map(move |u| (p.owner.clone(), u))
            })
            .collect::<Vec<_>>();
        if expected != actual {
            return Err("ExactMoveCompactionUseMismatch".into());
        }
        self.check_unary_compaction(&mut next, &post, &remap, pre)?;
        next.finish(
            pre,
            &post,
            TransformKind::Compaction,
            self.identity(),
            vec![],
        )?;
        Ok((post, next, report))
    }
    /// Same arenas, checked old expressions and explicit replacement policy. Existing arithmetic is never replaced.
    pub fn unchanged_arithmetic(
        &self,
        pre: &naga::Module,
        post: &naga::Module,
        kind: TransformKind,
    ) -> Result<Self, String> {
        let _pre = super::scope1204::ModuleScope::enter(pre);
        self.begin(pre)?;
        let mut replacements = vec![];
        if !self.is_precision_bearing() {
            let mut next = self.clone();
            if self.analyze_unary(pre)? != next.analyze_unary(post)? {
                return Err("OpaqueExpTransformUseChange".into());
            }
            next.finish(pre, post, kind, self.identity(), replacements)?;
            return Ok(next);
        }
        if pre.functions.len() != post.functions.len()
            || pre.entry_points.len() != post.entry_points.len()
        {
            return Err("PreciseUnmappedOwnerChange".into());
        }
        for (h, t) in pre.types.iter() {
            let n = post
                .types
                .get_handle(h)
                .map_err(|_| "unmapped type removal")?;
            if format!("{t:?}") != format!("{n:?}") {
                let mut normalized = t.clone();
                if matches!(kind, TransformKind::Interface) {
                    if let naga::TypeInner::Struct { members, .. } = &mut normalized.inner {
                        for m in members {
                            m.binding = None
                        }
                    }
                }
                if format!("{normalized:?}") != format!("{n:?}") {
                    return Err("PreciseUnmappedTypeReplacement".into());
                }
            }
        }
        for (h, g) in pre.global_variables.iter() {
            let n = post
                .global_variables
                .try_get(h)
                .map_err(|_| "unmapped global removal")?;
            let mut expected = g.clone();
            if matches!(kind, TransformKind::ResourceBindings) {
                expected.binding = n.binding.clone();
                if g.ty != n.ty {
                    match (&pre.types[g.ty].inner, &post.types[n.ty].inner) {
                        (
                            naga::TypeInner::Image {
                                dim: a,
                                arrayed: b,
                                class:
                                    naga::ImageClass::Storage {
                                        format: x,
                                        access: y,
                                    },
                            },
                            naga::TypeInner::Image {
                                dim: c,
                                arrayed: d,
                                class:
                                    naga::ImageClass::Storage {
                                        format: z,
                                        access: w,
                                    },
                            },
                        ) if a == c
                            && b == d
                            && y == w
                            && naga::Scalar::from(*x).kind == naga::Scalar::from(*z).kind =>
                        {
                            expected.ty = n.ty
                        }
                        _ => return Err("PreciseUnsupportedResourceSubstitution".into()),
                    }
                }
            }
            if format!("{expected:?}") != format!("{n:?}") {
                return Err("PreciseUnmappedGlobalReplacement".into());
            }
        }
        let owners = pre
            .functions
            .iter()
            .map(|(h, _)| FunctionOwner::Function(h))
            .chain(pre.entry_points.iter().enumerate().map(|(index, e)| {
                FunctionOwner::EntryPoint {
                    index,
                    name: e.name.clone(),
                }
            }));
        for o in owners {
            let a = function(pre, &o)?;
            let b = function(post, &o)?;
            if matches!(
                kind,
                TransformKind::ResourceBindings | TransformKind::ExactZeroLod
            ) && (format!("{:?}", a.body) != format!("{:?}", b.body)
                || format!("{:?}", a.local_variables) != format!("{:?}", b.local_variables))
            {
                return Err("PreciseUnmappedBodyOrLocalMutation".into());
            }
            for (h, e) in a.expressions.iter() {
                let n = b
                    .expressions
                    .try_get(h)
                    .map_err(|_| "PreciseUnmappedExpressionRemoval")?;
                if format!("{e:?}") == format!("{n:?}") {
                    continue;
                }
                // A NULL replacement is permitted only for operations checked by the caller's sealed capability.
                // Direct producer/operand replacement is deliberately unsupported until a reaching-use rule exists.
                if self.bindings.iter().any(|p| {
                    p.producer.owner == o
                        && (p.producer.expression == h
                            || p.operands.iter().any(|v| v.expression == h))
                }) {
                    return Err("PreciseProducerOrOperandReplacementUnsupported".into());
                }
                if matches!(kind, TransformKind::CallerNull)
                    && (!self.bindings.is_empty() || !self.exact_moves.is_empty())
                {
                    return Err("PreciseCallerNullReachingUseRemapUnavailable".into());
                }
                let allowed = match kind {
                    TransformKind::ExactZeroLod => match (e, n) {
                        (
                            Expression::ImageSample {
                                image,
                                level: naga::SampleLevel::Exact(old),
                                depth_ref: None,
                                ..
                            },
                            Expression::ImageSample {
                                level: naga::SampleLevel::Exact(new),
                                ..
                            },
                        ) => {
                            let mut normalized = n.clone();
                            if let Expression::ImageSample { level, .. } = &mut normalized {
                                *level = naga::SampleLevel::Exact(*old);
                            }
                            matches!(a.expressions[*image],Expression::GlobalVariable(g) if matches!(pre.types[pre.global_variables[g].ty].inner,naga::TypeInner::Image{class:naga::ImageClass::Depth{multi:false},..}))
                                && format!("{normalized:?}") == format!("{e:?}")
                                && matches!(a.expressions[*old],Expression::Literal(naga::Literal::F32(v)) if v.to_bits()==0)
                                && matches!(
                                    b.expressions[*new],
                                    Expression::Literal(
                                        naga::Literal::I32(0) | naga::Literal::U32(0)
                                    )
                                )
                        }
                        _ => false,
                    },
                    TransformKind::CallerNull => {
                        matches!(
                            e,
                            Expression::ImageSample { .. } | Expression::Select { .. }
                        ) && matches!(n, Expression::ZeroValue(_))
                    }
                    _ => false,
                };
                if !allowed {
                    return Err(format!("PreciseUnmappedReplacement: {o:?}/{h:?}"));
                }
                replacements.push(Replacement {
                    reference: OwnedExpression {
                        owner: o.clone(),
                        expression: h,
                        module_revision: self.revision,
                    },
                    old: e.clone(),
                    new: n.clone(),
                });
            }
        }
        let mut next = self.clone();
        let proofs = next.analyze_exact(post)?;
        for old in &self.exact_proofs {
            let new = proofs
                .iter()
                .find(|p| p.owner == old.owner)
                .ok_or("ExactMoveOwnerRemoved")?;
            if old.analysis.uses != new.analysis.uses
                || old.analysis.assignments != new.analysis.assignments
                || old.analysis.overwrites != new.analysis.overwrites
            {
                return Err("ExactMoveTransformUseChangeUnsupported".into());
            }
        }
        if self.analyze_unary(pre)? != next.analyze_unary(post)? {
            return Err("OpaqueExpTransformUseChange".into());
        }
        next.finish(pre, post, kind, self.identity(), replacements)?;
        Ok(next)
    }
}

impl PrecisionReceipt {
    pub(super) fn validate_coverage(&self) -> Result<(), String> {
        let words = self
            .records
            .iter()
            .map(|r| r.word)
            .collect::<std::collections::BTreeSet<_>>();
        let visits = self
            .visited
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        if self
            .records
            .iter()
            .any(|r| r.instruction.precise_mask() != 0)
            && (words.len() != self.records.len()
                || visits.len() != self.visited.len()
                || !visits.is_subset(&words))
        {
            return Err("PreciseSourceInventoryAmbiguous".into());
        }

        for r in self.records.iter() {
            let bytes: Vec<u8> = r.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            if super::scope1204::hash_text(&bytes) != r.digest {
                return Err("PreciseSourceDigestMismatch".into());
            }
            if r.instruction.precise_mask() == 0 {
                continue;
            }
            let bindings: Vec<_> = self
                .bindings
                .iter()
                .chain(self.dead.iter().map(|d| &d.binding))
                .filter(|b| b.source_word == r.word)
                .collect();
            if !self.visited.contains(&r.word) {
                if !bindings.is_empty() {
                    return Err("binding for unvisited source".into());
                }
                continue;
            }
            if r.instruction.name() == "mov" && register_copy_lanes(r).is_err() {
                if !bindings.is_empty()
                    || self
                        .exact_moves
                        .iter()
                        .filter(|m| m.source_word == r.word)
                        .count()
                        != 1
                {
                    return Err("ExactMoveCoverageMissing".into());
                }
                continue;
            }
            let unary = r.instruction.name() == "exp";
            if unary {
                scalar_exp_lane(r)?;
            }
            let round = r.instruction.name() == "round_ni";
            if round {
                round_ni_lanes(r)?;
            }
            let less = r.instruction.name() == "lt";
            if less {
                less_lanes(r)?;
            }
            let conditional = r.instruction.name() == "movc";
            let frac = r.instruction.name() == "frc";
            let maximum = r.instruction.name() == "max";
            if maximum {
                max_lanes(r)?;
            }
            if frac {
                frac_lanes(r)?;
            }
            if conditional {
                conditional_move_lanes(r)?;
            }
            let copy = r.instruction.name() == "mov";
            let shift = r.instruction.name() == "ishl";
            let raw = r.instruction.name() == "ld_raw";
            let sample = r.instruction.name()=="sample_l";
            if sample{sample_source648(r)?;}
            let bit_exact = copy || shift || raw || sample || conditional;
            let tolerance = if matches!(r.instruction.name(), "sincos" | "rsq" | "div") {
                Some(tolerance_lanes(r)?)
            } else {
                None
            };
            let arity = if let Some(t) = &tolerance {
                if t.op == ToleranceOp::Div { 2 } else { 1 }
            } else if unary || round || copy || raw { 1 } else if conditional { 3 } else { 2 };
            let dest = if let Some(t) = &tolerance {
                t.destination
            } else if matches!(r.instruction.name(), "imul" | "umul") {
                1
            } else {
                0
            };
            let d = r
                .destinations
                .iter()
                .find(|d| d.ordinal == dest)
                .ok_or("missing destination")?;
            let mut seen = std::collections::BTreeSet::new();
            for b in bindings {
                if b.instance != 0
                    || b.destination != dest
                    || b.operands.len() != if frac { if b.role == ProducerRole::FracFloor { 1 } else { 2 } } else { arity }
                    || b.input_widths.len() != b.operands.len()
                    || b.original_lanes.len() != b.packed_positions.len()
                {
                    return Err("PreciseSourceCoverageMismatch".into());
                }
                let dot = r.instruction.name().starts_with("dp");
                let expected_kind = if less || maximum {
                    crate::build::Kind::B
                } else if sample || matches!(
                    r.instruction.name(),
                    "exp" | "round_ni" | "frc" | "sincos" | "rsq" | "div" | "add" | "mul" | "dp2" | "dp3" | "dp4"
                ) {
                    crate::build::Kind::F
                } else {
                    crate::build::Kind::U
                };
                let expected_role = if sample {ProducerRole::SampleExplicitLod648}else if raw {
                    ProducerRole::RawLoad582
                } else if copy {
                    ProducerRole::RegisterCopy
                } else if shift {
                    ProducerRole::LogicalShift
                } else if unary {
                    ProducerRole::Exp2Scalar
                } else if round {
                    ProducerRole::RoundNi
                } else if less {
                    ProducerRole::CompareLess
                } else if conditional {
                    ProducerRole::ConditionalMove
                } else if r.instruction.name() == "add" && r.instruction.saturate {
                    add_sat_lanes(r)?;
                    ProducerRole::SaturateAdd
                } else if let Some(t) = &tolerance {
                    t.op.role()
                } else if maximum {
                    ProducerRole::MaxCompare
                } else if frac {
                    if b.role == ProducerRole::FracFloor { ProducerRole::FracFloor } else { ProducerRole::FracSubtract }
                } else if dot {
                    ProducerRole::DotBroadcast
                } else if dest == 1 {
                    ProducerRole::LowMultiply
                } else {
                    ProducerRole::Elementwise
                };
                if b.kind != expected_kind
                    || b.role != expected_role
                    || b.scalar_bytes != 4
                    || b.width.get() != if dot { 1 } else { b.original_lanes.len() as u8 }
                {
                    return Err("PreciseSourceTypeOrRoleMismatch".into());
                }
                let input_width = if raw {
                    1
                } else if copy {
                    4
                } else if dot {
                    match r.instruction.name() {
                        "dp2" => 2,
                        "dp3" => 3,
                        _ => 4,
                    }
                } else {
                    b.width.get()
                };
                if if sample {b.input_widths.iter().map(|w|w.get()).collect::<Vec<_>>()!=[2,1]}else{b.input_widths.iter().any(|w| w.get() != input_width)} {
                    return Err("PreciseSourceInputTypeMismatch".into());
                }
                for (&lane, &position) in b.original_lanes.iter().zip(&b.packed_positions) {
                    if d.lanes.get(position as usize) != Some(&lane)
                        || !seen.insert(lane + if frac && b.role == ProducerRole::FracSubtract { 16 } else { 0 })
                        || b.controlled != (!bit_exact && r.instruction.precise_mask() & (1 << lane) != 0)
                    {
                        return Err("PreciseLaneCoverageMismatch".into());
                    }
                }
            }
            // 865d: a precise frc covers every lane once with each of its two controlled producers.
            let want: Vec<u8> = if frac { d.lanes.iter().copied().chain(d.lanes.iter().map(|l| l + 16)).collect() } else { d.lanes.clone() };
            if seen.into_iter().collect::<Vec<_>>() != want {
                return Err("PreciseSourceCoverageMissing".into());
            }
        }
        Ok(())
    }
}
