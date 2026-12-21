import test from 'node:test';
import assert from 'node:assert/strict';
import { schemaToPayload, validateSchema } from '../src/schema.js';

const arbitrarySchema = () => ({schema_name:'UnrelatedDomain',version:'1.2',description:'Purpose',model:'other-model',fields:[{field_name:'arbitrary',description:'Measurement',normalisation_rules:'Preserve units',evidence_preference:'structured',priority_level:'critical',depends_on:[],validation_constraints:{type:'object',required:true,minimum:1,maximum:10,min_length:1,max_length:2,pattern:'x+',enum:[1,2],properties:{nested:{type:'integer',minimum:1}}}}]});

test('schema roundtrip preserves constraints, nested definitions and evidence policy',()=>{
  const schema=arbitrarySchema(); const transmitted=schemaToPayload(schema);
  assert.deepEqual(transmitted.fields[0],schema.fields[0]); assert.equal(transmitted.model,'other-model');
});
test('trimmed field duplicates are rejected',()=>{
  const schema=arbitrarySchema(); schema.fields.push({...schema.fields[0],field_name:' arbitrary '});
  assert.ok(validateSchema(schema).some(error=>error.includes('Duplicate')));
});
test('unknown dependencies and cycles are rejected',()=>{
  const schema=arbitrarySchema(); schema.fields[0].depends_on=['missing']; assert.ok(validateSchema(schema).length);
  schema.fields.push({...schema.fields[0],field_name:'second',depends_on:['arbitrary']}); schema.fields[0].depends_on=['second'];
  assert.ok(validateSchema(schema).some(error=>error.includes('cycle')));
});
test('invalid bounds and enum surface as errors',()=>{
  const schema=arbitrarySchema(); schema.fields[0].validation_constraints={minimum:10,maximum:1,enum:'not json array'};
  assert.equal(validateSchema(schema).length,2);
});
test('minimal schemas receive defaults without domain specific fields',()=>{
  const payload=schemaToPayload({schema_name:'Any',fields:[{field_name:'concept',description:'Meaning'}]});
  assert.deepEqual(payload.fields[0].validation_constraints,{type:'string',required:true});
  assert.equal(payload.fields[0].evidence_preference,'auto'); assert.deepEqual(validateSchema(payload),[]);
});
