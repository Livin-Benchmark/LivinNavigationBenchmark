"""Inspect composed scene geometry for simulation and scoring."""
from pxr import Usd, UsdGeom


def check_scene_composition(root, source):
    """Check USD's composed prim indices, including references inside instances."""
    checked_stacks = set()
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        index = prim.GetPrimIndex()
        errors = index.localErrors
        nodes = [index.rootNode]
        while nodes and not errors:
            node = nodes.pop()
            stack = node.layerStack
            if stack not in checked_stacks:
                errors = stack.localErrors
                checked_stacks.add(stack)
            nodes.extend(node.children)
        if errors:
            raise ValueError(f"Incomplete USD composition for {source} at {prim.GetPath()}: {errors[0]}")


def scene_objects(root):
    containers = [root.GetChild(name) for name in ("Objects", "Architecture") if root.GetChild(name)]
    if containers:
        prims = [child for container in containers for child in container.GetChildren()]
    else:
        prims = [child for child in root.GetChildren()
                 if child.GetName() not in {"PhysicsScene", "Lighting"} and child.IsA(UsdGeom.Xformable)]
    result = {}
    for prim in prims:
        if prim.IsActive():
            name = prim.GetName()
            if name in result:
                raise ValueError(f"Ambiguous object name {name!r} under {root.GetPath()}")
            result[name] = prim
    return result
