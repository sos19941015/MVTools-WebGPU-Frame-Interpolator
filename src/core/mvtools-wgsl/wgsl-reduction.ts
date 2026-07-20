export function withOptionalSubgroupReduction(shader: string, enabled: boolean): string {
  if (!enabled) return shader;
  return `enable subgroups;\n${shader}`
    .replace(
      'var<workgroup> totalSad: atomic<u32>;',
      'var<workgroup> totalSad: atomic<u32>;\nvar<private> subgroupLane: u32;',
    )
    .replace('// SUBGROUP_PARAMETER', '@builtin(subgroup_invocation_id) subgroupLaneInput: u32,')
    .replace('// SUBGROUP_ASSIGN', 'subgroupLane = subgroupLaneInput;')
    .replace(
      'atomicAdd(&totalSad, sad);',
      'let subgroupSad = subgroupAdd(sad);\n  if (subgroupLane == 0u) { atomicAdd(&totalSad, subgroupSad); }',
    );
}
