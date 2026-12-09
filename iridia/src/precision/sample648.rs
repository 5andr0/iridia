//! Checked scalar sample_l reads of the first Texture2D channel at explicit LOD +0.
use super::*;

pub fn sample_source648(r: &SourceInstruction) -> Result<(), String> {
    // All three encodings write channel x. With a .w destination the texture swizzle
    // maps w to x; with a .x destination the texture swizzle is the identity.
    let (mask, lane, coord, texture_swizzle, texture) = match (r.words.get(8), r.words.get(3)) {
        (Some(18), _) => (8u32, 3u8, 1, 0x107396, 18),
        (Some(13), Some(0x100082)) => (8u32, 3u8, 1, 0x107396, 13), // Hammer
        (Some(13), Some(0x100012)) => (1u32, 0u8, 0, 0x107e46, 13), // Succubus

        _ => return Err("Sample648SourceDomainUnsupported".into()),
    };
    let expected = [
        0x8d000048 | mask << 19, 0x800000c2, 0x155543, 0x100002 | mask << 4,
        0, 0x100046, coord, texture_swizzle, texture, 0x106000, 0, 0x4001, 0,
    ];
    if r.words != expected || r.chunk != *b"SHEX" || r.flags != [1]
        || r.reason != PrecisionReason::ExplicitMask || r.destinations.len() != 1
        || r.destinations[0].ordinal != 0 || r.destinations[0].null
        || u32::from(r.destinations[0].mask) != mask || r.destinations[0].lanes != [lane]
        || r.digest != crate::source_hash(&expected.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())
    {
        return Err("Sample648SourceDomainUnsupported".into());
    }
    let mut words = vec![0x10050, 15];
    words.extend(expected);
    let decoded = dxbc_reader::decode::decode(&words).map_err(|_| "Sample648Decode")?;
    let mut instruction = decoded.instructions[0].clone();
    instruction.word = r.word;
    if format!("{:?}", r.instruction) != format!("{instruction:?}") {
        return Err("Sample648SourceDomainUnsupported".into());
    }
    Ok(())
}
pub fn check_sample648(receipt:&PrecisionReceipt,m:&naga::Module,f:&naga::Function,b:&ProducerBinding,r:&SourceInstruction)->Result<bool,String>{
 sample_source648(r)?;
 if b.controlled||b.kind!=crate::build::Kind::F||b.width.get()!=1||b.input_widths.iter().map(|w|w.get()).collect::<Vec<_>>()!=[2,1]||b.operands.len()!=2||b.original_lanes!=r.destinations[0].lanes||b.packed_positions!=[0]{return Ok(false)}
 let (_,coordinate,lod)=exact_eval::sample_shape648(m,f,b.producer.expression)?;
 if b.operands[0].expression!=coordinate||b.operands[1].expression!=lod{return Ok(false)}
 let Expression::As{expr,kind:naga::ScalarKind::Float,convert:None}=f.expressions[coordinate]else{return Ok(false)};
 let Expression::Swizzle{size:naga::VectorSize::Bi,vector,pattern}=f.expressions[expr]else{return Ok(false)};
 if pattern[..2]!=[naga::SwizzleComponent::X,naga::SwizzleComponent::Y]{return Ok(false)}
 let Expression::Load{pointer}=f.expressions[vector]else{return Ok(false)};let Expression::LocalVariable(local)=f.expressions[pointer]else{return Ok(false)};
 let coordinate_name = format!("r{}", r.instruction.operands[1].indices[0].base);
 if f.local_variables[local].name.as_deref()!=Some(coordinate_name.as_str()){return Ok(false)}
 let Expression::AccessIndex{base,..}=f.expressions[b.producer.expression]else{return Ok(false)};
 let Expression::ImageSample{image,sampler,..}=f.expressions[base]else{return Ok(false)};
 let Expression::GlobalVariable(image)=f.expressions[image]else{return Ok(false)};let Expression::GlobalVariable(sampler)=f.expressions[sampler]else{return Ok(false)};
 let slot = r.instruction.operands[2].indices[0].base;
 let image_name = format!("t{slot}");
 if m.global_variables[image].name.as_deref()!=Some(image_name.as_str())||m.global_variables[sampler].name.as_deref()!=Some("s0"){return Ok(false)}
 if receipt.revision()==0&&(m.global_variables[image].binding!=Some(naga::ResourceBinding{group:1,binding:slot})||m.global_variables[sampler].binding!=Some(naga::ResourceBinding{group:2,binding:0})){return Ok(false)}
 super::transform::check_binding_type(m,f,b)?;Ok(true)
}
impl PrecisionReceipt{
 pub fn checked_samples648(&self,m:&naga::Module,owner:&FunctionOwner)->Result<Vec<Handle<Expression>>,String>{let f=super::transform::function(m,owner)?;let mut out=vec![];for b in self.bindings().iter().filter(|b|b.role==ProducerRole::SampleExplicitLod648&& &b.producer.owner==owner){let r=self.records().iter().find(|r|r.word==b.source_word).ok_or("Sample648SourceMissing")?;if !check_sample648(self,m,f,b,r)?{return Err("Sample648UncheckedFact".into())}out.push(b.producer.expression)}Ok(out)}
 pub(super) fn analyze_resources648(&self,m:&naga::Module,owner:&FunctionOwner,seeds:&[exact_eval::Seed],opaque:&[Handle<Expression>])->Result<exact_eval::Analysis,String>{let f=super::transform::function(m,owner)?;exact_eval::analyze_sampled648(m,f,seeds,opaque,&self.checked_raw_roots582(m,owner)?,&self.checked_samples648(m,owner)?)}
}
