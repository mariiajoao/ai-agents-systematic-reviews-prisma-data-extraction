export function emptySchema() {
  return { schema_name: "", version: "1.0", description: "", fields: [] };
}

export function schemaToPayload(schema) {
  return {
    ...schema,
    schema_name: String(schema.schema_name || "").trim(),
    version: String(schema.version || "1.0").trim(),
    description: String(schema.description || "").trim(),
    fields: (schema.fields || []).map((field) => ({
      ...field,
      field_name: String(field.field_name || "").trim(),
      description: String(field.description || "").trim(),
      normalisation_rules: String(field.normalisation_rules || "").trim(),
      priority_level: field.priority_level || "standard",
      evidence_preference: field.evidence_preference || "auto",
      depends_on: field.depends_on || [],
      validation_constraints: { type: "string", required: true, ...field.validation_constraints },
    })),
  };
}

export function validateSchema(schema) {
  const errors = [];
  if (!String(schema.schema_name || "").trim()) errors.push("Schema name is required.");
  if (!Array.isArray(schema.fields) || !schema.fields.length) return [...errors, "Add at least one field."];
  const names = schema.fields.map((field) => String(field.field_name || "").trim());
  schema.fields.forEach((field, index) => {
    const name = names[index];
    if (!name) errors.push(`Field #${index + 1}: name is required.`);
    if (!String(field.description || "").trim()) errors.push(`Field #${index + 1}: description is required.`);
    if (names.indexOf(name) !== index) errors.push(`Duplicate field name: "${name}".`);
    for (const dependency of field.depends_on || []) {
      if (!names.includes(dependency) || dependency === name) errors.push(`Invalid dependency ${name} → ${dependency}.`);
    }
    const vc = field.validation_constraints || {};
    if (vc.minimum != null && vc.maximum != null && vc.minimum > vc.maximum) errors.push(`${name}: minimum exceeds maximum.`);
    if (vc.min_length != null && vc.max_length != null && vc.min_length > vc.max_length) errors.push(`${name}: minimum length exceeds maximum length.`);
    if (vc.enum != null && !Array.isArray(vc.enum)) errors.push(`${name}: enum must be a JSON array.`);
  });
  const seen = new Set(), visiting = new Set();
  const visit = (name) => {
    if (visiting.has(name)) { errors.push(`Dependency cycle involving ${name}.`); return; }
    if (seen.has(name)) return;
    visiting.add(name);
    const field = schema.fields[names.indexOf(name)];
    for (const dependency of field?.depends_on || []) if (names.includes(dependency)) visit(dependency);
    visiting.delete(name); seen.add(name);
  };
  names.forEach(visit);
  return errors;
}
