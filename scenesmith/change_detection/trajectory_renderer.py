"""Drake renderer for camera trajectories: build a scene state's diagram once, then render
color, depth and labels at any sequence of camera poses.

- Uses Drake's `RenderEngineVtk` (EGL), not the Blender server: Drake's glTF export to the
  server drops the camera for SceneSmith assets, so free camera poses do not work there.
  Lights and exposure are tuned for an even look (`_DEFAULT_LIGHTS`, `_DEFAULT_EXPOSURE`).
- `drake_utils.create_plant_from_dmd` finalizes the plant, but the moving camera must be a free
  body added before `Finalize()`, so `_build_unfinalized_plant_from_dmd` repeats its directive
  loading without finalizing.
- Drake's buffer is upside down relative to our `look_at` pose, and `render()` flips it
  vertically only. Saved frames are therefore mirrored left-right with respect to the scene.
  This does not affect 2D change detection, and the released dataset was rendered this way;
  3D use needs the camera model `R_WC @ diag(1, -1, 1)`.
"""

from __future__ import annotations

import dataclasses as dc
import gc
import logging
import time

from pathlib import Path

import numpy as np

console_logger = logging.getLogger(__name__)

from pydrake.all import (
    ApplyCameraConfig,
    CameraConfig,
    DiagramBuilder,
    LightParameter,
    LoadModelDirectives,
    Parser,
    PerceptionProperties,
    ProcessModelDirectives,
    RenderEngineVtkParams,
    RenderLabel,
    Rgba,
    RigidTransform,
    Role,
    RoleAssign,
    RotationMatrix,
    SpatialInertia,
    Transform,
    UnitInertia,
)
from pydrake.multibody.plant import AddMultibodyPlantSceneGraph

_CAMERA_BODY_NAME = "camera_body"

# Label for changed objects: RenderLabel.kMaxUnreserved, far above the parser-assigned labels
# (RenderLabel rejects arbitrary large ints).
RESERVED_CHANGE_LABEL = int(RenderLabel.kMaxUnreserved)

# Two soft world-fixed directional lights plus a dim camera fill light: a single headlight
# leaves surfaces facing sideways black.
_DEFAULT_LIGHTS = [
    LightParameter(
        type="directional", color=Rgba(1, 1, 1, 1), intensity=1.2, direction=[0.3, 0.3, -1.0], frame="world"
    ),
    LightParameter(
        type="directional", color=Rgba(1, 1, 1, 1), intensity=0.8, direction=[-0.3, -0.3, -1.0], frame="world"
    ),
    LightParameter(
        type="directional", color=Rgba(1, 1, 1, 1), intensity=0.6, direction=[0, 0, 1], frame="camera"
    ),
]
_DEFAULT_EXPOSURE = 2.0


def look_at(eye: np.ndarray, target: np.ndarray, world_up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> RigidTransform:
    """Camera pose at `eye` looking at `target` (+Z forward); uses another up vector when
    `world_up` is parallel to the view direction.
    """
    eye = np.asarray(eye, dtype=float)
    target = np.asarray(target, dtype=float)
    z_cam = target - eye
    z_cam = z_cam / np.linalg.norm(z_cam)
    x_cam = np.cross(world_up, z_cam)
    if np.linalg.norm(x_cam) < 1e-6:
        x_cam = np.cross(np.array([1.0, 0.0, 0.0]), z_cam)
    x_cam = x_cam / np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    rotation = np.column_stack([x_cam, y_cam, z_cam])
    return RigidTransform(RotationMatrix(rotation), eye)


@dc.dataclass
class LabelMapEntry:
    """One geometry's RenderLabel -> owning model instance, captured at diagram-build time."""

    render_label: int
    model_instance_name: str


@dc.dataclass
class FrameImages:
    color: np.ndarray  # (H, W, 4) uint8 RGBA.
    depth: np.ndarray  # (H, W) float32 meters (nan/inf where no return).
    label: np.ndarray  # (H, W) int32 RenderLabel id per pixel.


class TrajectoryRenderer:
    """A scene state's built diagram; renders color, depth and labels at arbitrary poses.

    A diagram holds every texture of the scene decoded in memory (15-20+ GB for large houses), so
    `close()` it (or use it as a context manager) as soon as its stage is done.
    """

    def __init__(
        self,
        diagram,
        context,
        camera_body_index,
        plant,
        label_map: dict[int, LabelMapEntry],
    ):
        self._diagram = diagram
        self._context = context
        self._camera_body_index = camera_body_index
        self._plant = plant
        self.label_map = label_map

    def close(self) -> None:
        """Release the diagram (and its textures) and collect garbage; `render()` afterwards raises."""
        self._diagram = None
        self._context = None
        self._plant = None
        self.label_map = {}
        gc.collect()

    def __enter__(self) -> "TrajectoryRenderer":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def render(self, camera_X_WC: RigidTransform) -> FrameImages:
        """Render color/depth/label at the given world-frame camera pose."""
        if self._plant is None:
            raise RuntimeError("TrajectoryRenderer.render() called after close().")
        plant_context = self._plant.GetMyContextFromRoot(self._context)
        body = self._plant.get_body(self._camera_body_index)
        self._plant.SetFreeBodyPose(plant_context, body, camera_X_WC)

        color = self._diagram.GetOutputPort("color_image").Eval(self._context).data
        depth = self._diagram.GetOutputPort("depth_image").Eval(self._context).data
        label = self._diagram.GetOutputPort("label_image").Eval(self._context).data

        # See module docstring's "vertical flip" note -- apply consistently to all three.
        return FrameImages(
            color=np.array(color)[::-1, :, :],
            depth=np.array(depth).squeeze(-1)[::-1, :],
            label=np.array(label).squeeze(-1).astype(np.int32)[::-1, :],
        )


def _rss_mb() -> float:
    """Current resident memory in MB, from /proc/self/status."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return -1.0


class _PhaseProfiler:
    """Time and memory per phase of `build_trajectory_renderer`, logged at DEBUG level.

    Enable with `logging.getLogger("scenesmith.change_detection.trajectory_renderer").setLevel(logging.DEBUG)`.
    """

    def __init__(self, label: str):
        self._label = label
        self._t_start = time.perf_counter()
        self._rss_start = _rss_mb()
        self._t_last = self._t_start
        self._rss_last = self._rss_start
        self._phases: list[tuple[str, float, float]] = []  # (name, dt_s, drss_mb)

    def mark(self, phase: str) -> None:
        now = time.perf_counter()
        rss = _rss_mb()
        dt = now - self._t_last
        drss = rss - self._rss_last
        self._phases.append((phase, dt, drss))
        console_logger.debug(f"[{self._label}] {phase}: {dt:.2f}s, rss {drss:+.0f} MB (now {rss:.0f} MB)")
        self._t_last = now
        self._rss_last = rss

    def summary(self) -> None:
        total_dt = self._t_last - self._t_start
        total_drss = self._rss_last - self._rss_start
        console_logger.debug(
            f"[{self._label}] TOTAL: {total_dt:.2f}s, rss {total_drss:+.0f} MB "
            f"(start {self._rss_start:.0f} MB -> end {self._rss_last:.0f} MB)"
        )


def _build_unfinalized_plant_from_dmd(
    directive_path: Path, scene_dir: Path | None, profiler: _PhaseProfiler | None = None
) -> tuple[DiagramBuilder, object, object]:
    """Load a dmd.yaml into a plant and scene graph without finalizing (see module docstring).

    Same calls as `drake_utils.create_plant_from_dmd`. `ProcessModelDirectives` (mesh and texture
    loading) dominates the build time and memory of a scene.
    """
    builder = DiagramBuilder()
    plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=0.0)
    if profiler:
        profiler.mark("AddMultibodyPlantSceneGraph")

    parser = Parser(plant)
    parser.SetAutoRenaming(True)

    if scene_dir is None:
        for parent in directive_path.parents:
            if (parent / "package.xml").exists():
                scene_dir = parent
                break
    if scene_dir is not None:
        parser.package_map().Add("scene", str(scene_dir))
    if profiler:
        profiler.mark("Parser construction + package map")

    directives = LoadModelDirectives(directive_path)
    if profiler:
        profiler.mark("LoadModelDirectives (YAML parse only)")

    ProcessModelDirectives(directives, parser)
    if profiler:
        profiler.mark("ProcessModelDirectives (Drake mesh/texture load -- expected to dominate)")

    return builder, plant, scene_graph


def build_trajectory_renderer(
    dmd_path: Path,
    scene_dir: Path,
    width: int = 512,
    height: int = 512,
    hfov_degrees: float = 90.0,
    background_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    lights: list[LightParameter] | None = None,
    exposure: float | None = _DEFAULT_EXPOSURE,
    changed_stable_ids: set[str] | None = None,
    reserved_label: int = RESERVED_CHANGE_LABEL,
) -> TrajectoryRenderer:
    """Build the diagram for `dmd_path` once, for repeated color/depth/label renders.

    Args:
        dmd_path: The scene or state .dmd.yaml.
        scene_dir: Scene root, for package://scene/ URIs.
        width, height: Image size.
        hfov_degrees: Horizontal field of view.
        background_color: RGB in [0, 1] where no geometry is hit.
        lights: RenderEngineVtk lights; defaults to `_DEFAULT_LIGHTS`.
        exposure: RenderEngineVtk exposure; defaults to `_DEFAULT_EXPOSURE`.
        changed_stable_ids: Objects whose label is replaced by `reserved_label` before building,
            so the change mask is `label_image == reserved_label`.
        reserved_label: Label for changed objects, outside the parser's label range.
    """
    profiler = _PhaseProfiler(f"build_trajectory_renderer:{dmd_path.name}")
    builder, plant, scene_graph = _build_unfinalized_plant_from_dmd(dmd_path, scene_dir, profiler)

    # Massless free body so the camera's pose is animatable per-Context via SetFreeBodyPose --
    # see module docstring for why this can't be added via create_plant_from_dmd.
    camera_instance = plant.AddModelInstance("camera")
    trivial_inertia = SpatialInertia(
        mass=1.0, p_PScm_E=np.zeros(3), G_SP_E=UnitInertia.SolidSphere(0.01)
    )
    camera_body = plant.AddRigidBody(_CAMERA_BODY_NAME, camera_instance, trivial_inertia)
    profiler.mark("camera-body AddRigidBody")

    plant.Finalize()
    profiler.mark("plant.Finalize()")

    vtk_params = RenderEngineVtkParams(
        lights=lights if lights is not None else _DEFAULT_LIGHTS,
        exposure=exposure,
        default_clear_color=list(background_color),
        cast_shadows=False,
    )
    camera_config = CameraConfig(
        width=width,
        height=height,
        background=_rgba(background_color),
        renderer_class=vtk_params,
        clipping_near=0.05,
    )
    camera_config.focal = CameraConfig.FovDegrees(x=hfov_degrees)
    camera_config.X_PB = Transform(RigidTransform())
    camera_config.X_PB.base_frame = _CAMERA_BODY_NAME

    ApplyCameraConfig(config=camera_config, builder=builder, plant=plant, scene_graph=scene_graph)
    profiler.mark("ApplyCameraConfig")

    sensor = builder.GetSubsystemByName(f"rgbd_sensor_{camera_config.name}")
    builder.ExportOutput(sensor.color_image_output_port(), "color_image")
    builder.ExportOutput(sensor.depth_image_32F_output_port(), "depth_image")
    builder.ExportOutput(sensor.label_image_output_port(), "label_image")
    profiler.mark("sensor port export")

    # Read the label -> object map at build time (labels are per Drake geometry).
    label_map = _build_label_map(scene_graph, plant)
    profiler.mark("label-map capture")

    if changed_stable_ids:
        _override_labels_for_changed_objects(scene_graph, plant, changed_stable_ids, reserved_label)
        label_map[reserved_label] = LabelMapEntry(
            render_label=reserved_label, model_instance_name="__CHANGED__"
        )
        profiler.mark("changed-object label override")

    diagram = builder.Build()
    context = diagram.CreateDefaultContext()
    profiler.mark("builder.Build() + CreateDefaultContext()")
    profiler.summary()

    return TrajectoryRenderer(
        diagram=diagram,
        context=context,
        camera_body_index=camera_body.index(),
        plant=plant,
        label_map=label_map,
    )


def _rgba(rgb: tuple[float, float, float]) -> Rgba:
    return Rgba(rgb[0], rgb[1], rgb[2], 1.0)


def _override_labels_for_changed_objects(
    scene_graph, plant, changed_stable_ids: set[str], reserved_label: int
) -> None:
    """Overwrite every changed object's geometries' perception RenderLabel to `reserved_label`,
    in place, before the diagram is built (see `build_trajectory_renderer`'s docstring)."""
    source_id = plant.get_source_id()
    inspector = scene_graph.model_inspector()
    overridden_count = 0
    for geometry_id in inspector.GetAllGeometryIds():
        props = inspector.GetPerceptionProperties(geometry_id)
        if props is None or not props.HasProperty("label", "id"):
            continue
        frame_id = inspector.GetFrameId(geometry_id)
        body = plant.GetBodyFromFrameId(frame_id)
        model_instance_name = plant.GetModelInstanceName(body.model_instance())
        if model_instance_name not in changed_stable_ids:
            continue

        # Drake doesn't support RoleAssign.kReplace for the perception role ("does not work for
        # perception properties") -- remove then re-assign as new instead.
        new_props = PerceptionProperties(props)
        new_props.UpdateProperty("label", "id", RenderLabel(reserved_label))
        scene_graph.RemoveRole(source_id, geometry_id, Role.kPerception)
        scene_graph.AssignRole(source_id, geometry_id, new_props, RoleAssign.kNew)
        overridden_count += 1

    if overridden_count == 0 and changed_stable_ids:
        console_logger.warning(
            f"changed_stable_ids={sorted(changed_stable_ids)} matched no geometry in this "
            "scene -- either every changed object is legitimately absent from this state's "
            "dmd.yaml (already removed), or the stable_id set doesn't match this scene's model "
            "names."
        )


def _build_label_map(scene_graph, plant) -> dict[int, LabelMapEntry]:
    """geometry perception RenderLabel -> owning model instance name, for every geometry with
    an assigned label (skips the camera's own geometry, which has none)."""
    inspector = scene_graph.model_inspector()
    label_map: dict[int, LabelMapEntry] = {}
    for geometry_id in inspector.GetAllGeometryIds():
        props = inspector.GetPerceptionProperties(geometry_id)
        if props is None or not props.HasProperty("label", "id"):
            continue
        render_label = props.GetProperty("label", "id")
        label_value = int(render_label)
        if label_value in (int(RenderLabel.kDontCare), int(RenderLabel.kEmpty)):
            continue
        frame_id = inspector.GetFrameId(geometry_id)
        body = plant.GetBodyFromFrameId(frame_id)
        model_instance_name = plant.GetModelInstanceName(body.model_instance())
        label_map[label_value] = LabelMapEntry(
            render_label=label_value, model_instance_name=model_instance_name
        )
    return label_map


def time_render_calls(renderer: TrajectoryRenderer, poses: list[RigidTransform]) -> float:
    """Mean ms/frame over `poses`, evaluated sequentially on the already-built diagram."""
    start = time.perf_counter()
    for pose in poses:
        renderer.render(pose)
    elapsed = time.perf_counter() - start
    return (elapsed / len(poses)) * 1000.0


def compute_change_mask(
    label_image: np.ndarray, label_map: dict[int, LabelMapEntry], changed_stable_ids: set[str]
) -> np.ndarray:
    """0/255 mask of pixels whose object is in `changed_stable_ids`, from the label map.

    Unlike `changed_stable_ids` at build time, this lets one renderer per state serve every pair
    the state is in, so the expensive build happens once per state.
    """
    if not changed_stable_ids:
        return np.zeros(label_image.shape, dtype=np.uint8)
    changed_label_ids = [
        entry.render_label
        for entry in label_map.values()
        if entry.model_instance_name in changed_stable_ids
    ]
    if not changed_label_ids:
        return np.zeros(label_image.shape, dtype=np.uint8)
    return np.isin(label_image, changed_label_ids).astype(np.uint8) * 255


class RendererCache:
    """Reference-counted `TrajectoryRenderer`s keyed by `(dmd_path, resolution)`.

    `reserve()` each state's expected uses up front, `get_or_build` per use and `release()` after
    it; a renderer is closed when its last reserved use is released.
    """

    def __init__(self):
        self._renderers: dict[tuple, TrajectoryRenderer] = {}
        self._refcounts: dict[tuple, int] = {}

    def reserve(self, key: tuple, count: int = 1) -> None:
        """Add `count` expected uses of `key` (counts accumulate)."""
        self._refcounts[key] = self._refcounts.get(key, 0) + count

    def get_or_build(self, key: tuple, build_fn) -> TrajectoryRenderer:
        if key not in self._renderers:
            self._renderers[key] = build_fn()
            self._refcounts.setdefault(key, 0)
        return self._renderers[key]

    def release(self, key: tuple) -> None:
        """Use up one reservation of `key`; close and evict the renderer at zero."""
        remaining = self._refcounts.get(key, 0) - 1
        self._refcounts[key] = max(remaining, 0)
        if remaining <= 0 and key in self._renderers:
            self._renderers.pop(key).close()

    def close_all(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
        self._refcounts.clear()
