"""Coverage planning for one sampled state: candidate viewpoints, rendered visibility, set cover,
floor-coverage additions and route order.

Ported from HSSD-CD's planner with Drake replacing habitat-sim: visibility comes from
`TrajectoryRenderer` label renders, geodesics and the floor grid from `HouseNavmesh`, and
`reveal_fog_of_war` is a simple ray-fan fill over that grid. The renderer must be built from
the state's own dmd, so removed objects do not occlude.
"""

from __future__ import annotations

import dataclasses as dc
import json
import logging

from pathlib import Path

import numpy as np

from pydrake.math import RigidTransform

from scenesmith.change_detection.config import CoveragePlanConfig
from scenesmith.change_detection.navmesh import HouseNavmesh
from scenesmith.change_detection.trajectory_renderer import TrajectoryRenderer, look_at

console_logger = logging.getLogger(__name__)


@dc.dataclass
class Candidate:
    """One candidate viewpoint: a navmesh grid point crossed with a (yaw, pitch)."""

    index: int
    position: np.ndarray  # (3,) eye-height world position.
    floor_position: np.ndarray  # (2,) navmesh XY this candidate was built from.
    yaw_rad: float
    pitch_rad: float

    def pose(self) -> RigidTransform:
        direction = np.array(
            [
                np.cos(self.pitch_rad) * np.cos(self.yaw_rad),
                np.cos(self.pitch_rad) * np.sin(self.yaw_rad),
                np.sin(self.pitch_rad),
            ]
        )
        return look_at(self.position, self.position + direction)


def _find_valid_grid_point(
    navmesh: HouseNavmesh,
    nominal: np.ndarray,
    spacing_m: float,
    min_clearance_m: float,
    rng: np.random.Generator,
    jitter_samples: int = 8,
) -> np.ndarray | None:
    """A navigable point with enough clearance near `nominal`, or None.

    Tries the nominal point, then `jitter_samples` random offsets within `spacing_m / 2`, then the
    navmesh-snapped point if it has `min_clearance_m` (grid points often land on furniture).
    """
    if navmesh.is_navigable(nominal) and navmesh.clearance(nominal) >= min_clearance_m:
        return nominal
    for _ in range(jitter_samples):
        offset = rng.uniform(-spacing_m / 2, spacing_m / 2, size=2)
        candidate = nominal + offset
        if navmesh.is_navigable(candidate) and navmesh.clearance(candidate) >= min_clearance_m:
            return candidate
    snapped = navmesh.snap(nominal)
    if navmesh.clearance(snapped) >= min_clearance_m:
        return snapped
    return None


def sample_start_point(navmesh: HouseNavmesh, seed: int) -> np.ndarray:
    """Random navigable point at which to force the route's first stop."""
    return navmesh.random_point(np.random.default_rng(seed))


def generate_candidates(
    navmesh: HouseNavmesh,
    config: CoveragePlanConfig,
    eye_height_m: float,
    min_clearance_m: float,
    seed: int = 0,
) -> list[Candidate]:
    """Candidates: a `spacing_m` grid of valid navmesh points (`_find_valid_grid_point`) times
    `yaw_count` yaws and `pitch_degrees` pitches.
    """
    rng = np.random.default_rng(seed)
    minx, miny, maxx, maxy = navmesh.walkable.bounds
    xs = np.arange(minx, maxx, config.spacing_m)
    ys = np.arange(miny, maxy, config.spacing_m)

    yaws = [2 * np.pi * i / config.yaw_count for i in range(config.yaw_count)]
    pitches = [np.deg2rad(p) for p in config.pitch_degrees]

    candidates: list[Candidate] = []
    index = 0
    for x in xs:
        for y in ys:
            floor_point = _find_valid_grid_point(
                navmesh, np.array([x, y]), config.spacing_m, min_clearance_m, rng
            )
            if floor_point is None:
                continue
            eye_point = np.array([floor_point[0], floor_point[1], eye_height_m])
            for yaw_rad in yaws:
                for pitch_rad in pitches:
                    candidates.append(
                        Candidate(
                            index=index,
                            position=eye_point,
                            floor_position=floor_point,
                            yaw_rad=yaw_rad,
                            pitch_rad=pitch_rad,
                        )
                    )
                    index += 1
    return candidates


def compute_visibility_matrix(
    renderer: TrajectoryRenderer,
    candidates: list[Candidate],
    target_ids: list[str],
    min_pixels: int,
) -> tuple[np.ndarray, list[str]]:
    """Candidate-by-target visibility from one label render per candidate.

    Returns:
        (matrix, unobservable_ids): seen with at least `min_pixels`, and targets no candidate sees.
    """
    target_column = {stable_id: j for j, stable_id in enumerate(target_ids)}
    matrix = np.zeros((len(candidates), len(target_ids)), dtype=bool)

    for i, candidate in enumerate(candidates):
        frames = renderer.render(candidate.pose())
        labels, counts = np.unique(frames.label, return_counts=True)
        for label_value, count in zip(labels, counts):
            if count < min_pixels:
                continue
            entry = renderer.label_map.get(int(label_value))
            if entry is None:
                continue
            j = target_column.get(entry.model_instance_name)
            if j is not None:
                matrix[i, j] = True

    unobservable_ids = [sid for j, sid in enumerate(target_ids) if not matrix[:, j].any()]
    if unobservable_ids:
        console_logger.warning(
            f"{len(unobservable_ids)}/{len(target_ids)} targets unobservable from every "
            f"candidate viewpoint: {unobservable_ids}"
        )
    return matrix, unobservable_ids


def greedy_set_cover(matrix: np.ndarray) -> list[int]:
    """Standard greedy set cover (ported verbatim from the HSSD-CD reference -- pure numpy)."""
    if matrix.size == 0:
        return []
    uncovered = np.ones(matrix.shape[1], dtype=bool)
    if not matrix[:, uncovered].any(axis=0).all():
        empty_columns = np.where(~matrix.any(axis=0))[0]
        raise ValueError(
            f"matrix has {len(empty_columns)} column(s) with no covering candidate at all "
            f"(indices {empty_columns.tolist()}); drop unobservable targets first."
        )
    selected: list[int] = []
    while uncovered.any():
        gains = matrix[:, uncovered].sum(axis=1)
        best = int(np.argmax(gains))
        if gains[best] == 0:
            break
        selected.append(best)
        uncovered &= ~matrix[best]
    return selected


def exact_set_cover_ortools(
    matrix: np.ndarray, time_limit_s: float = 10.0, seed: int | None = None, num_workers: int = 8
) -> list[int] | None:
    """Exact minimum set cover via ortools CP-SAT (ported verbatim). Returns None if ortools
    isn't importable or no OPTIMAL/FEASIBLE solution is found in time."""
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        console_logger.info("ortools not importable -- falling back to greedy_set_cover.")
        return None

    if matrix.size == 0:
        return []

    num_candidates, num_targets = matrix.shape
    model = cp_model.CpModel()
    x = [model.NewBoolVar(f"x{i}") for i in range(num_candidates)]
    for j in range(num_targets):
        covering = [x[i] for i in range(num_candidates) if matrix[i, j]]
        if not covering:
            raise ValueError(f"target column {j} has no covering candidate.")
        model.Add(sum(covering) >= 1)
    model.Minimize(sum(x))

    solver = cp_model.CpSolver()
    if seed is not None:
        solver.parameters.num_workers = num_workers
        solver.parameters.interleave_search = True
        solver.parameters.random_seed = seed & 0x7FFFFFFF
        solver.parameters.max_deterministic_time = time_limit_s
    else:
        solver.parameters.max_time_in_seconds = time_limit_s
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        console_logger.warning(
            f"ortools set cover did not find OPTIMAL/FEASIBLE within {time_limit_s}s "
            f"(status={solver.StatusName(status)}) -- falling back to greedy_set_cover."
        )
        return None
    return [i for i in range(num_candidates) if solver.Value(x[i])]


def select_covering_viewpoints(
    matrix: np.ndarray, use_ortools: bool = True, time_limit_s: float = 10.0, seed: int | None = None
) -> list[int]:
    """Exact via ortools if requested/available, else greedy (ported verbatim)."""
    if use_ortools:
        result = exact_set_cover_ortools(matrix, time_limit_s, seed=seed)
        if result is not None:
            return result
    return greedy_set_cover(matrix)


def reveal_fog_of_war(
    grid: np.ndarray,
    mask: np.ndarray,
    point_rc: tuple[int, int],
    angle_rad: float,
    fov_deg: float,
    max_range_px: int,
) -> np.ndarray:
    """Ray-fan fill from `point_rc` over the navmesh grid; returns a new mask.

    `angle_rad` is a world heading (atan2(dy, dx)); the grid maps world (x, y) to (col, row), so
    no axis conversion is needed. Each ray stops at the first non-navigable cell or `max_range_px`.
    """
    new_mask = mask.copy()
    n_rows, n_cols = grid.shape
    row0, col0 = point_rc
    half_fov = np.deg2rad(fov_deg) / 2
    # Enough rays that adjacent rays are <1px apart at max range (arc length ~= range * dtheta).
    num_rays = max(int(np.deg2rad(fov_deg) * max_range_px), 8)

    for i in range(num_rays):
        theta = angle_rad - half_fov + (2 * half_fov) * i / max(num_rays - 1, 1)
        dcol, drow = np.cos(theta), np.sin(theta)
        for step in range(1, max_range_px + 1):
            r = row0 + int(round(drow * step))
            c = col0 + int(round(dcol * step))
            if not (0 <= r < n_rows and 0 <= c < n_cols):
                break
            if not grid[r, c]:
                break
            new_mask[r, c] = True
    return new_mask


def augment_for_floor_coverage(
    navmesh: HouseNavmesh,
    candidates: list[Candidate],
    all_indices: list[int],
    selected_indices: list[int],
    hfov_degrees: float,
    target_fraction: float,
    max_extra: int | None,
) -> tuple[list[int], np.ndarray]:
    """Lazy-greedy: add the candidates revealing the most new floor area to `selected_indices`.

    Returns:
        (selected_indices + added indices in pick order, final bool fog mask).
    """
    import heapq

    grid = navmesh.grid
    total_navigable = int(grid.sum())
    max_range_px = int(np.ceil(max(grid.shape) * 1.5))  # Generous -- any in-room ray terminates
    # long before this on a genuine obstacle/wall; this only bounds worst-case ray length.

    def point_rc(candidate: Candidate) -> tuple[int, int]:
        return navmesh.world_to_pixel(candidate.floor_position)

    def reveal_for(idx: int, mask: np.ndarray) -> np.ndarray:
        c = candidates[idx]
        return reveal_fog_of_war(grid, mask, point_rc(c), c.yaw_rad, hfov_degrees, max_range_px)

    fog_mask = np.zeros(grid.shape, dtype=bool)
    for idx in selected_indices:
        fog_mask = reveal_for(idx, fog_mask)

    already = set(selected_indices)
    heap = []
    current_sum = int(fog_mask.sum())
    for idx in all_indices:
        if idx in already:
            continue
        cand_mask = reveal_for(idx, fog_mask)
        gain = int(cand_mask.sum()) - current_sum
        if gain > 0:
            heapq.heappush(heap, (-gain, idx, cand_mask))

    augmented = list(selected_indices)
    stop_reason = "reached_target"
    while heap:
        achieved = current_sum / total_navigable if total_navigable > 0 else 1.0
        if achieved >= target_fraction:
            break
        if max_extra is not None and len(augmented) - len(selected_indices) >= max_extra:
            stop_reason = "hit max_extra"
            break

        neg_gain, idx, _stale_mask = heapq.heappop(heap)
        cand_mask = reveal_for(idx, fog_mask)
        actual_gain = int(cand_mask.sum()) - current_sum

        if not heap or actual_gain >= -heap[0][0]:
            if actual_gain > 0:
                augmented.append(idx)
                fog_mask = cand_mask
                current_sum += actual_gain
        else:
            heapq.heappush(heap, (-actual_gain, idx, cand_mask))
    else:
        stop_reason = "ran out of useful candidates"

    achieved = fog_mask.sum() / total_navigable if total_navigable > 0 else 1.0
    if achieved < target_fraction:
        console_logger.warning(
            f"augment_for_floor_coverage fell short of target_fraction={target_fraction:.2%}: "
            f"reached {achieved:.2%} using {len(augmented)} viewpoints ({stop_reason})."
        )
    return augmented, fog_mask


def _tour_length(tour: list[int], distance_matrix: np.ndarray) -> float:
    return float(sum(distance_matrix[tour[i], tour[i + 1]] for i in range(len(tour) - 1)))


def _greedy_open_path_from_start(start: int, distance_matrix: np.ndarray) -> list[int]:
    n = distance_matrix.shape[0]
    remaining = set(range(n)) - {start}
    tour = [start]
    while remaining:
        nxt = min(remaining, key=lambda j: distance_matrix[tour[-1], j])
        tour.append(nxt)
        remaining.discard(nxt)
    return tour


def _two_opt(tour: list[int], distance_matrix: np.ndarray, max_passes: int = 50) -> list[int]:
    tour = list(tour)
    n = len(tour)
    improved = True
    passes = 0
    while improved and passes < max_passes:
        improved = False
        passes += 1
        for i in range(n - 1):
            for j in range(i + 2, n):
                if j + 1 >= n:
                    continue
                a, b, c, d = tour[i], tour[i + 1], tour[j], tour[j + 1]
                before = distance_matrix[a, b] + distance_matrix[c, d]
                after = distance_matrix[a, c] + distance_matrix[b, d]
                if after < before - 1e-9:
                    tour[i + 1 : j + 1] = reversed(tour[i + 1 : j + 1])
                    improved = True
    return tour


def _greedy_fallback_open_path_tsp(
    distance_matrix: np.ndarray, start_index: int | None = None
) -> list[int]:
    n = distance_matrix.shape[0]
    if n <= 1:
        return list(range(n))
    starts = [start_index] if start_index is not None else range(n)
    best_tour, best_length = None, float("inf")
    for start in starts:
        tour = _greedy_open_path_from_start(start, distance_matrix)
        length = _tour_length(tour, distance_matrix)
        if length < best_length:
            best_tour, best_length = tour, length
    return _two_opt(best_tour, distance_matrix)


def solve_open_path_tsp(
    distance_matrix: np.ndarray,
    use_ortools: bool = False,
    use_elkai: bool = True,
    start_index: int | None = None,
) -> list[int]:
    """Open-path TSP via the dummy-node reduction (ported verbatim from the reference)."""
    n = distance_matrix.shape[0]
    if n <= 2:
        return list(range(n))
    if start_index is not None and not (0 <= start_index < n):
        raise ValueError(f"start_index {start_index} out of range for n={n}")

    dummy_id = n
    augmented = np.zeros((n + 1, n + 1), dtype=np.float64)
    augmented[:n, :n] = distance_matrix
    if start_index is not None:
        big_m = float(distance_matrix.sum()) + 1.0
        augmented[dummy_id, :n] = big_m
        augmented[:n, dummy_id] = big_m
        augmented[dummy_id, start_index] = 0.0
        augmented[start_index, dummy_id] = 0.0

    def orient(path: list[int]) -> list[int]:
        if start_index is None:
            return path
        if path[-1] == start_index:
            path = path[::-1]
        assert path[0] == start_index
        return path

    def extract_open_path(tour: list[int], dummy: int) -> list[int]:
        if len(tour) > 1 and tour[0] == tour[-1]:
            tour = tour[:-1]
        dummy_pos = tour.index(dummy)
        return tour[dummy_pos + 1 :] + tour[:dummy_pos]

    if use_ortools:
        try:
            tour = _solve_closed_tour_ortools(augmented)
            return orient(extract_open_path(tour, dummy_id))
        except ImportError:
            console_logger.info("ortools not importable -- trying elkai next.")

    if use_elkai:
        try:
            import elkai

            tour = elkai.DistanceMatrix(augmented.tolist()).solve_tsp()
            return orient(extract_open_path(tour, dummy_id))
        except ImportError:
            console_logger.info("elkai not importable -- falling back to greedy + 2-opt.")

    return _greedy_fallback_open_path_tsp(distance_matrix, start_index=start_index)


def _solve_closed_tour_ortools(distance_matrix: np.ndarray) -> list[int]:
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    n = distance_matrix.shape[0]
    scale = 1000
    int_matrix = (distance_matrix * scale).astype(np.int64)
    manager = pywrapcp.RoutingIndexManager(n, 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        return int(int_matrix[manager.IndexToNode(from_index), manager.IndexToNode(to_index)])

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    solution = routing.SolveWithParameters(search_parameters)
    if solution is None:
        raise RuntimeError("ortools routing found no solution.")

    tour = []
    index = routing.Start(0)
    while not routing.IsEnd(index):
        tour.append(manager.IndexToNode(index))
        index = solution.Value(routing.NextVar(index))
    tour.append(manager.IndexToNode(index))
    return tour


def compute_geodesic_distance_matrix(
    navmesh: HouseNavmesh, positions: list[np.ndarray]
) -> tuple[np.ndarray, dict[tuple[int, int], list[np.ndarray]]]:
    """Pairwise geodesic (navmesh-walking) distance between `positions`, via the
    `HouseNavmesh.shortest_path`."""
    n = len(positions)
    matrix = np.zeros((n, n), dtype=np.float64)
    polylines: dict[tuple[int, int], list[np.ndarray]] = {}
    for i in range(n):
        for j in range(i + 1, n):
            path = navmesh.shortest_path(positions[i], positions[j])
            distance = float(sum(np.linalg.norm(b - a) for a, b in zip(path[:-1], path[1:])))
            matrix[i, j] = matrix[j, i] = distance
            polylines[(i, j)] = path
    return matrix, polylines


def plan_coverage_route(
    navmesh: HouseNavmesh,
    candidates: list[Candidate],
    selected_indices: list[int],
    use_ortools_routing: bool,
    start_index: int | None = None,
) -> tuple[list[int], list[list[np.ndarray]]]:
    """Order `selected_indices` into a walkable route, free start/end by default."""
    positions = [candidates[i].floor_position for i in selected_indices]
    distance_matrix, polylines = compute_geodesic_distance_matrix(navmesh, positions)
    order = solve_open_path_tsp(distance_matrix, use_ortools=use_ortools_routing, start_index=start_index)
    ordered_candidate_indices = [selected_indices[i] for i in order]

    route_polylines = []
    for a, b in zip(order[:-1], order[1:]):
        points = polylines[(min(a, b), max(a, b))]
        route_polylines.append(points if a < b else points[::-1])
    return ordered_candidate_indices, route_polylines


@dc.dataclass
class CoveragePlan:
    """Steps 1-4's output for one (scene, state) pair: an ordered, routed viewpoint list."""

    scene_id: str
    state_index: int
    route: list[dict]  # [{"position": [x,y,z], "yaw_rad": float, "pitch_rad": float}, ...]
    route_polylines: list[list[list[float]]]
    unobservable_ids: list[str]
    floor_coverage_fraction: float
    num_candidates: int
    num_targets: int

    def to_dict(self) -> dict:
        return dc.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CoveragePlan":
        return cls(**d)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> "CoveragePlan":
        return cls.from_dict(json.loads(path.read_text()))


def build_coverage_plan(
    scene_id: str,
    state_index: int,
    navmesh: HouseNavmesh,
    renderer: TrajectoryRenderer,
    target_ids: list[str],
    config: CoveragePlanConfig,
    eye_height_m: float,
    hfov_degrees: float,
    min_clearance_m: float,
    seed: int | None = 0,
) -> CoveragePlan:
    """Plan coverage for one state: candidates, visibility, set cover, floor additions, route.

    Args:
        scene_id, state_index: Stored in the plan.
        navmesh: The scene's HouseNavmesh.
        renderer: TrajectoryRenderer built from this state's house.dmd.yaml.
        target_ids: The state's kept objects to cover.
        config: Coverage-planning settings.
        eye_height_m, hfov_degrees: Camera (hfov must match the renderer).
        min_clearance_m: Candidate clearance.
        seed: Seeds the CP-SAT solve and the forced route start. Use a different seed per state,
            or all states start their routes at the same place.
    """
    candidates = generate_candidates(navmesh, config, eye_height_m, min_clearance_m, seed=seed or 0)
    if not candidates:
        raise RuntimeError(
            f"No candidate viewpoints generated for scene '{scene_id}' state {state_index} -- "
            "navmesh too small/cluttered for the configured spacing_m/min_clearance_m."
        )

    matrix, unobservable_ids = compute_visibility_matrix(renderer, candidates, target_ids, config.min_pixels)
    observable_mask = np.array([sid not in unobservable_ids for sid in target_ids])
    obs_matrix = matrix[:, observable_mask]

    selected = select_covering_viewpoints(
        obs_matrix, use_ortools=config.use_ortools_set_cover, time_limit_s=config.set_cover_time_limit_s, seed=seed
    )

    augmented, fog_mask = augment_for_floor_coverage(
        navmesh,
        candidates,
        list(range(len(candidates))),
        selected,
        hfov_degrees=hfov_degrees,
        target_fraction=config.target_fraction,
        max_extra=config.max_extra,
    )
    floor_coverage_fraction = float(fog_mask.sum()) / float(navmesh.grid.sum())

    start_index = None
    if seed is not None:
        # Start the route near a seeded point (a free start always picks the same extremity); a
        # separate sub-seed keeps it independent of the draws above.
        start_point = sample_start_point(navmesh, seed + 1_000_003)
        start_index = min(
            range(len(augmented)),
            key=lambda k: np.linalg.norm(candidates[augmented[k]].floor_position - start_point),
        )
        console_logger.info(
            f"Scene '{scene_id}' state {state_index}, seed {seed}: forcing route start near "
            f"{start_point} -> candidate {augmented[start_index]} "
            f"({candidates[augmented[start_index]].floor_position})"
        )

    ordered_indices, route_polylines = plan_coverage_route(
        navmesh,
        candidates,
        augmented,
        use_ortools_routing=config.use_ortools_routing,
        start_index=start_index,
    )

    route = [
        {
            "position": candidates[i].position.tolist(),
            "yaw_rad": candidates[i].yaw_rad,
            "pitch_rad": candidates[i].pitch_rad,
        }
        for i in ordered_indices
    ]

    return CoveragePlan(
        scene_id=scene_id,
        state_index=state_index,
        route=route,
        route_polylines=[[p.tolist() for p in polyline] for polyline in route_polylines],
        unobservable_ids=unobservable_ids,
        floor_coverage_fraction=floor_coverage_fraction,
        num_candidates=len(candidates),
        num_targets=len(target_ids),
    )
