//! Raw SRV read proof for the precise `ld_raw` reads of the vs_popcorn_uber_mesh_v family.
//! 1136: admission is structural. The source-hash/word tables of 582 (part0 2babfc57), 644
//! (wrist 3059305c) and 1121 (diabfire 970e7dc3) are replaced by the exact form those tables
//! contained, at any word of any source:
//! - exactly one raw/structured resource declaration, `dcl_resource_raw t4` (tokens
//!   [50331809,1077248,4]);
//! - each precise `ld_raw`: extension tokens [2147484354,1677699], no modifier, saturate,
//!   precision or relative index, a temp scalar byte address, and either a temp `.xyzw`
//!   destination reading `t4.xyzw` or a temp `.w` destination reading `t4.x` (the scalar form).
//! Evidence: every load of the three sources above and of the oblivion-knight effect VS e98c2fa1 /
//! 6a3ac76c (orbfly1136) has exactly this form. The existing uint32 graph is checked; no address,
//! read, or zero arm is replaced.
use super::*;
use dxbc_reader::decode::{Declared, Register, Selection};
/// The only admitted raw declaration: `dcl_resource_raw t4`.
const RAW_DECLARATION582: [u32; 3] = [50331809, 1077248, 4];
/// Whether a precise `ld_raw` record has the scalar `.w <- t4.x` form (destination mask `.w`).
/// [`raw_load_source582`] checks the rest of that form.
pub fn raw_scalar582(r: &SourceInstruction) -> bool {
    matches!(r.instruction.operands.first().map(|o| &o.selection), Some(Selection::Mask(8)))
}
#[derive(Clone, Debug)]
pub struct RawDeclaration582 { pub word: usize, pub words: Vec<u32>, pub source_sha: String }
pub fn raw_load_source582(r: &SourceInstruction) -> Result<(), String> {
    let i=&r.instruction;
    let scalar = raw_scalar582(r);
    let mask = if scalar {8} else {15};
    let mut words=vec![0x10050,(r.words.len()+2)as u32];words.extend(&r.words);
    let decoded=dxbc_reader::decode::decode(&words).map_err(|_|"Raw582SourceDecode")?;
    let mut actual=decoded.instructions.first().ok_or("Raw582SourceDecode")?.clone();actual.word=i.word;
    if decoded.instructions.len()!=1 || format!("{actual:?}")!=format!("{i:?}")
        || i.name()!="ld_raw" || i.operands.len()!=3
        || i.control!=(if scalar {0x800}else{0xf00}) || i.extensions!=[2147484354,1677699] || i.saturate || r.flags!=[1] || r.reason!=PrecisionReason::ExplicitMask
        || i.operands.iter().any(|o|o.modifier!=0 || o.precision!=0 || o.non_uniform || o.components!=4 || o.indices.len()!=1 || o.indices[0].relative.is_some()) {
        return Err("Raw582SourceDomainUnsupported".into());
    }
    if r.destinations.len()!=1 || r.destinations[0].ordinal!=0 || r.destinations[0].null || r.destinations[0].mask!=mask || r.destinations[0].lanes!=(if scalar {vec![3]}else{vec![0,1,2,3]})
        || crate::source_hash(&r.words.iter().flat_map(|w|w.to_le_bytes()).collect::<Vec<_>>())!=r.digest {return Err("Raw582SourceInventoryMismatch".into())}
    if i.operands[0].register!=Register::Temp || i.operands[0].selection!=Selection::Mask(mask)
        || i.operands[1].register!=Register::Temp || !matches!(i.operands[1].selection,Selection::Scalar(0..=3))
        || i.operands[2].register!=Register::Texture || i.operands[2].indices[0].base!=4
        || i.operands[2].selection!=Selection::Swizzle(if scalar {[0,0,0,0]}else{[0,1,2,3]}) {
        return Err("Raw582OperandProvenanceUnsupported".into());
    }
    Ok(())
}
impl PrecisionReceipt {
    pub fn raw_declarations582(&self)->&[RawDeclaration582]{&self.raw_declarations582}
    pub fn set_raw_declarations582(&mut self, declarations:Vec<RawDeclaration582>){self.raw_declarations582=declarations;}
    pub fn checked_raw_roots582(&self,m:&naga::Module,owner:&FunctionOwner)->Result<Vec<Handle<naga::GlobalVariable>>,String>{
        let loads=self.bindings().iter().filter(|b|b.role==ProducerRole::RawLoad582 && &b.producer.owner==owner).collect::<Vec<_>>();
        if loads.is_empty(){return Ok(vec![])}
        let f=super::transform::function(m,owner)?;
        for b in loads {let r=self.records().iter().find(|r|r.word==b.source_word).ok_or("Raw582SourceMissing")?;if !check_raw_load582(self,m,f,b,r)?{return Err("Raw582UnverifiedAnalysisRoot".into())}}
        let roots=m.global_variables.iter().filter(|(_,g)|g.name.as_deref()==Some("sb4")).map(|(h,_)|h).collect::<Vec<_>>();
        if roots.len()!=1{return Err("Raw582AnalysisRootAmbiguous".into())}Ok(roots)
    }
    pub fn check_raw_declaration582(&self)->Result<(),String>{
        if self.raw_declarations582.len()!=1{return Err("Raw582DeclarationMissingOrAmbiguous".into())}
        let d=&self.raw_declarations582[0];
        if d.words!=RAW_DECLARATION582{return Err("Raw582DeclarationProvenanceMismatch".into())}
        let mut words=vec![0x10050,5];words.extend(&d.words);let decoded=dxbc_reader::decode::decode(&words).map_err(|_|"Raw582DeclarationDecode")?;
        if decoded.declarations.len()!=1 || !matches!(decoded.declarations[0].kind,Declared::ResourceRaw{slot:4,range:None}){return Err("Raw582DeclarationKindMismatch".into())}
        Ok(())
    }
}
pub fn check_raw_load582(receipt:&PrecisionReceipt,m:&naga::Module,f:&naga::Function,b:&ProducerBinding,r:&SourceInstruction)->Result<bool,String>{
    raw_load_source582(r)?;receipt.check_raw_declaration582()?;
    if receipt.raw_declarations582[0].source_sha!=r.source_sha{return Err("Raw644DeclarationSourceMismatch".into())}
    if b.controlled || b.operands.len()!=1 || b.input_widths.first().map(|w|w.get())!=Some(1) || b.width.get()as usize!=r.destinations[0].lanes.len(){return Ok(false)}
    let offset=b.operands[0].expression;
    let Expression::AccessIndex{base,index}=f.expressions[offset] else{return Ok(false)};
    let Selection::Scalar(lane)=r.instruction.operands[1].selection else{return Ok(false)};
    let Expression::Load{pointer}=f.expressions[base] else{return Ok(false)};
    let Expression::LocalVariable(local)=f.expressions[pointer] else{return Ok(false)};
    if index!=lane as u32 || f.local_variables[local].name.as_deref()!=Some(format!("r{}",r.instruction.operands[1].indices[0].base).as_str()){return Ok(false)}
    let components=match &f.expressions[b.producer.expression]{
        Expression::Compose{components,..} if b.width.get()==4=>components.clone(),
        Expression::Select{..} if raw_scalar582(r) && b.width.get()==1=>vec![b.producer.expression],
        _=>return Ok(false),
    };
    if components.len()!=b.width.get()as usize{return Ok(false)}
    let literal=|h:Handle<Expression>,v|matches!(f.expressions[h],Expression::Literal(naga::Literal::U32(x))if x==v);
    let mut resource=None;
    for (lane,&result) in components.iter().enumerate(){
        let Expression::Select{condition,accept,reject}=f.expressions[result] else{return Ok(false)};
        if !literal(reject,0){return Ok(false)}
        let Expression::Binary{op:naga::BinaryOperator::Less,left:at,right:length}=f.expressions[condition] else{return Ok(false)};
        let Expression::ArrayLength(global_pointer)=f.expressions[length] else{return Ok(false)};
        let Expression::GlobalVariable(g)=f.expressions[global_pointer] else{return Ok(false)};
        if resource.is_some_and(|old|old!=g){return Ok(false)}resource=Some(g);
        let global=&m.global_variables[g];
        if global.name.as_deref()!=Some("sb4") || global.space!=(naga::AddressSpace::Storage{access:naga::StorageAccess::LOAD}) {return Ok(false)}
        if receipt.revision()==0 && global.binding!=Some(naga::ResourceBinding{group:1,binding:4}){return Ok(false)}
        let naga::TypeInner::Array{base,size:naga::ArraySize::Dynamic,stride:4}=m.types[global.ty].inner else{return Ok(false)};
        if m.types[base].inner!=naga::TypeInner::Scalar(naga::Scalar::U32){return Ok(false)}
        let Expression::Binary{op:naga::BinaryOperator::Add,left:word,right:component}=f.expressions[at] else{return Ok(false)};
        let Expression::Binary{op:naga::BinaryOperator::ShiftRight,left:byte,right:two}=f.expressions[word] else{return Ok(false)};
        if byte!=offset || !literal(two,2) || !literal(component,lane as u32){return Ok(false)}
        let Expression::Load{pointer}=f.expressions[accept] else{return Ok(false)};
        let Expression::Access{base,index:safe}=f.expressions[pointer] else{return Ok(false)};
        if base!=global_pointer{return Ok(false)}
        let Expression::Select{condition:c,accept:a,reject:z}=f.expressions[safe] else{return Ok(false)};
        if c!=condition || a!=at || !literal(z,0){return Ok(false)}
    }
    super::transform::check_binding_type(m,f,b)?;Ok(true)
}
