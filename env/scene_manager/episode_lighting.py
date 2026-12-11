"""Preset USD composition and temporary, baseline-relative episode lighting."""
import math
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom, UsdLux


def compose_preset(scene_path, lighting_path=None):
    """Return a referenceable layer; retain the returned layer for its lifetime."""
    scene_path = str(Path(scene_path).resolve())
    source = Usd.Stage.Open(scene_path, load=Usd.Stage.LoadNone)
    if not source or not source.GetDefaultPrim():
        raise ValueError(f"Scene requires a default prim: {scene_path}")
    root_name = source.GetDefaultPrim().GetName()
    layer = Sdf.Layer.CreateAnonymous("scene-with-preset.usda")
    layer.defaultPrim = root_name
    layer.subLayerPaths = [scene_path]
    if not lighting_path:
        return layer
    lighting_path = str(Path(lighting_path).resolve())
    # A preset already composed by the scene must not be instantiated twice.
    if lighting_path in {str(Path(layer.realPath).resolve()) for layer in source.GetUsedLayers() if layer.realPath}:
        return layer
    preset = Usd.Stage.Open(lighting_path, load=Usd.Stage.LoadNone)
    if not preset:
        raise ValueError(f"Could not open lighting layer: {lighting_path}")
    roots = {spec.name for used in preset.GetLayerStack() for spec in used.rootPrims}
    if roots != {root_name}:
        raise ValueError(f"Lighting must share scene root /{root_name}; got {sorted(roots)}: {lighting_path}")
    layer.subLayerPaths = [lighting_path, scene_path]
    return layer


class EpisodeLighting:
    """Owns only its anonymous override layer; never edits authored assets."""
    def __init__(self, stage, root_path, *, paths=(), intensity_scope="all_active"):
        if intensity_scope not in ("all_active", "white_with_colored_fallback"):
            raise ValueError("Unknown lighting intensity scope")
        self.intensity_scope = intensity_scope
        self.stage = stage
        self.root_path = root_path
        root = stage.GetPrimAtPath(root_path)
        if not root:
            raise ValueError(f"Missing scene root: {root_path}")
        self.baseline = []
        self.layer = None
        selected = set(paths)
        found = set()
        for prim in Usd.PrimRange(root):
            if not prim.HasAPI(UsdLux.LightAPI):
                continue
            relative = "/World" + str(prim.GetPath())[len(root_path):]
            light = UsdLux.LightAPI(prim)
            intensity_attr = light.GetIntensityAttr()
            intensity = float(intensity_attr.Get())
            color = list(light.GetColorAttr().Get())
            visible = UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
            eligible = visible and intensity > 0 and (relative in selected if selected else (intensity_scope == "all_active" or color == [1., 1., 1.]))
            found.add(relative)
            if not math.isfinite(intensity) or intensity < 0:
                raise ValueError(f"Invalid authored light intensity: {relative}")
            self.baseline.append(dict(path=relative, type=prim.GetTypeName(), intensity=intensity,
                                      color=color, exposure=light.GetExposureAttr().Get(),
                                      normalize=light.GetNormalizeAttr().Get(),
                                      temperature=light.GetColorTemperatureAttr().Get(),
                                      temperature_enabled=light.GetEnableColorTemperatureAttr().Get(),
                                      visible=visible, eligible=eligible,
                                      authored_attributes={str(a.GetName()): str(a.Get()) for a in prim.GetAttributes()},
                                      world_transform=str(UsdGeom.XformCache().GetLocalToWorldTransform(prim)),
                                      sources=[p.layer.identifier for p in intensity_attr.GetPropertyStack()]))
        self.baseline.sort(key=lambda row: row["path"])
        if selected - found:
            raise ValueError(f"Unknown configured lights: {sorted(selected - found)}")
        self.colored_fallback = (intensity_scope == "white_with_colored_fallback" and not selected
                                 and not any(row["eligible"] for row in self.baseline))
        if self.colored_fallback:
            for row in self.baseline:
                row["eligible"] = row["visible"] and row["intensity"] > 0
        for row in self.baseline:
            prim = stage.GetPrimAtPath(root_path + row["path"][len("/World"):])
            attr = UsdLux.LightAPI(prim).GetIntensityAttr()
            if row["eligible"] and (prim.IsInstanceProxy() or attr.GetNumTimeSamples() or attr.HasAuthoredConnections()):
                raise ValueError(f"Animated, connected or instance-proxy light needs explicit support: {row['path']}")
        if not any(row["eligible"] for row in self.baseline):
            raise ValueError("No visible nonzero preset lights eligible for navigation; check scene lighting assets/light_paths")

    def apply(self, scale, *, replay=None, temperature_kelvin=None):
        if replay is not None:
            temperature_kelvin = replay.get('white_light_temperature_kelvin', temperature_kelvin)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Light scale must be positive and finite")
        if temperature_kelvin is not None and (type(temperature_kelvin) not in (int, float)
                or not math.isfinite(temperature_kelvin) or not 1000 <= temperature_kelvin <= 10000):
            raise ValueError("White light temperature must be within [1000, 10000] K")
        white_count = sum(row['eligible'] and row['color'] == [1., 1., 1.] for row in self.baseline)
        temperature_status = ('disabled' if temperature_kelvin is None else
                              'applied' if white_count else 'not_applicable_no_white_lights')
        # Keep the layer attached while physics is running. Replacing sublayers
        # sends a stage resync that invalidates existing PhysX tensor views.
        if self.layer is None:
            self.layer = Sdf.Layer.CreateAnonymous("episode-lighting.usda")
            self.stage.GetSessionLayer().subLayerPaths.insert(0, self.layer.identifier)
        rows = []
        try:
            recorded = {r["path"]: r for r in replay["lights"]} if replay else None
            if recorded is not None and set(recorded) != {r["path"] for r in self.baseline}:
                raise ValueError("Replay light set differs")
            with Usd.EditContext(self.stage, self.layer):
                for row in self.baseline:
                    path = self.root_path + row["path"][len("/World"):]
                    light = UsdLux.LightAPI(self.stage.GetPrimAtPath(path))
                    value = row["intensity"] * scale if row["eligible"] else row["intensity"]
                    if recorded is not None:
                        value = recorded[row["path"]]["applied_intensity"]
                    if not math.isfinite(value) or value < 0:
                        raise ValueError("Invalid replay light intensity")
                    if row["eligible"]:
                        light.GetIntensityAttr().Set(value)
                    enabled, temperature = row['temperature_enabled'], row['temperature']
                    temperature_eligible = row['eligible'] and row['color'] == [1., 1., 1.]
                    if temperature_eligible and temperature_kelvin is not None:
                        enabled, temperature = True, temperature_kelvin
                    if recorded is not None:
                        enabled = recorded[row['path']].get('applied_temperature_enabled', row['temperature_enabled'])
                        temperature = recorded[row['path']].get('applied_temperature_kelvin', row['temperature'])
                    changed_temperature = enabled != row['temperature_enabled'] or temperature != row['temperature']
                    if changed_temperature and (type(enabled) is not bool or not math.isfinite(temperature)
                                                or not 1000 <= temperature <= 10000):
                        raise ValueError(f'Invalid replay/authored temperature: {path}')
                    if temperature_eligible:
                        attrs = (light.GetEnableColorTemperatureAttr(), light.GetColorTemperatureAttr())
                        if any(a.GetNumTimeSamples() or a.HasAuthoredConnections() for a in attrs):
                            if temperature_kelvin is not None:
                                raise ValueError(f'Animated/connected temperature unsupported: {path}')
                        else:
                            attrs[0].Set(enabled)
                            attrs[1].Set(temperature)
                    actual_enabled = light.GetEnableColorTemperatureAttr().Get()
                    actual_temperature = float(light.GetColorTemperatureAttr().Get())
                    if actual_enabled != enabled or not math.isclose(actual_temperature, temperature, rel_tol=1e-6):
                        raise ValueError(f'Temperature override did not take effect: {path}')
                    readback = float(light.GetIntensityAttr().Get())
                    if not math.isclose(readback, value, rel_tol=1e-6, abs_tol=1e-7):
                        raise ValueError(f"Light intensity override did not take effect: {path}")
                    rows.append({**row, "applied_intensity": readback,
                                 "applied_temperature_enabled": actual_enabled,
                                 "applied_temperature_kelvin": actual_temperature})
            return dict(scale=scale,
                        intensity_scope=self.intensity_scope, colored_fallback=self.colored_fallback,
                        temperature_status=temperature_status, eligible_white_light_count=white_count,
                        white_light_temperature_kelvin=temperature_kelvin, lights=rows)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.layer is not None:
            layers = self.stage.GetSessionLayer().subLayerPaths
            if self.layer.identifier in layers:
                layers.remove(self.layer.identifier)
            self.layer = None
