// 参数组快照对比：新增/删除参数、形状变化、跨组迁移、超参漂移。

export function normalizeGroups(config) {
  const groups = (config?.groups ?? []).map((group, index) => ({
    id: group.id ?? `group-${index}`,
    name: group.name ?? `group-${index}`,
    params: [...(group.params ?? [])],
    options: sortRecord(group.options ?? {}),
  }));

  const paramToGroup = new Map();
  for (const group of groups) {
    for (const paramName of group.params) {
      if (paramToGroup.has(paramName)) {
        throw new TypeError(`参数 ${paramName} 同时属于多个参数组`);
      }
      paramToGroup.set(paramName, group.id);
    }
  }
  return { groups, paramToGroup };
}

function sortRecord(record) {
  return Object.fromEntries(Object.entries(record).sort(([a], [b]) => a.localeCompare(b)));
}

export function compareGroups({ checkpoint, current, currentLayout }) {
  const oldView = normalizeGroups(checkpoint.config);
  const newView = normalizeGroups(current.config);
  const currentParamNames = new Set(currentLayout.map((param) => param.name));

  const addedParams = [];
  const removedParams = [];
  const movedParams = [];
  const optionChanges = [];
  const shapeChanges = [];

  const oldGroupById = new Map(oldView.groups.map((group) => [group.id, group]));
  const newGroupById = new Map(newView.groups.map((group) => [group.id, group]));
  const checkpointShapes = new Map((checkpoint.params ?? []).map((param) => [param.name, param.shape]));

  for (const [paramName, newGroupId] of newView.paramToGroup) {
    if (!currentParamNames.has(paramName)) {
      throw new TypeError(`参数组引用了不存在的参数: ${paramName}`);
    }
    const oldShape = checkpointShapes.get(paramName);
    if (!oldView.paramToGroup.has(paramName) && oldShape === undefined) {
      addedParams.push({ param: paramName, groupId: newGroupId });
    } else if (oldView.paramToGroup.has(paramName)) {
      const oldGroupId = oldView.paramToGroup.get(paramName);
      if (oldGroupId !== newGroupId) {
        movedParams.push({ param: paramName, fromGroup: oldGroupId, toGroup: newGroupId });
      }
    }
  }

  for (const [paramName, oldGroupId] of oldView.paramToGroup) {
    if (!newView.paramToGroup.has(paramName)) {
      removedParams.push({ param: paramName, groupId: oldGroupId });
    }
  }

  for (const param of currentLayout) {
    const oldShape = checkpointShapes.get(param.name);
    if (oldShape && (oldShape.length !== param.shape.length || oldShape.some((dim, i) => dim !== param.shape[i]))) {
      shapeChanges.push({ param: param.name, oldShape: [...oldShape], newShape: [...param.shape] });
    }
  }

  for (const [groupId, newGroup] of newGroupById) {
    const oldGroup = oldGroupById.get(groupId);
    if (!oldGroup) {
      optionChanges.push({
        groupId,
        option: '*',
        oldValue: undefined,
        newValue: 'new-group',
      });
      continue;
    }
    const optionNames = new Set([...Object.keys(oldGroup.options), ...Object.keys(newGroup.options)]);
    for (const optionName of optionNames) {
      const oldValue = oldGroup.options[optionName];
      const newValue = newGroup.options[optionName];
      if (JSON.stringify(oldValue) !== JSON.stringify(newValue)) {
        optionChanges.push({ groupId, option: optionName, oldValue, newValue });
      }
    }
  }

  const removedGroups = oldView.groups
    .filter((group) => !newGroupById.has(group.id))
    .map((group) => group.id);

  return {
    addedParams,
    removedParams,
    movedParams,
    optionChanges,
    shapeChanges,
    removedGroups,
  };
}
