from __future__ import annotations

import argparse
import csv
import heapq
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_DIR / "real_pid_prm_figure8_results"


@dataclass
class FigureEightConfig:
    amp_x: float = 0.08
    amp_y: float = 0.05
    cycles: float = 1.0
    anchors_per_cycle: int = 80
    z_offset: float = 0.0
    flip_x: bool = False
    flip_y: bool = False


@dataclass
class PRMConfig:
    samples: int = 180
    neighbors: int = 12
    margin: float = 0.03
    max_edge_len: float = 0.05
    resample_spacing: float = 0.001
    seed: int = 7


@dataclass
class PIDConfig:
    dt: float = 0.02
    kp: float = 2.5
    ki: float = 0.00
    kd: float = 0.03
    draw_speed: float = 0.035
    max_correction_speed: float = 0.08
    integral_limit: float = 0.03
    lookahead_time: float = 0.10
    gain: int = 300
    servo_speed: float = 0.10
    servo_accel: float = 0.20


def make_result_dir() -> Path:
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    result_dir = RESULTS_ROOT / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    result_dir.mkdir(parents=True, exist_ok=False)
    return result_dir


def figure8_anchors(center: np.ndarray, cfg: FigureEightConfig) -> np.ndarray:
    count = max(12, int(round(cfg.anchors_per_cycle * cfg.cycles)))
    theta = np.linspace(0.0, 2.0 * math.pi * cfg.cycles, count, endpoint=True)
    x_sign = -1.0 if cfg.flip_x else 1.0
    y_sign = -1.0 if cfg.flip_y else 1.0
    x = center[0] + x_sign * cfg.amp_x * np.sin(theta)
    y = center[1] + y_sign * cfg.amp_y * np.sin(theta) * np.cos(theta)
    z = np.full_like(x, center[2] + cfg.z_offset)
    return np.column_stack([x, y, z])


class CartesianPRM:
    def __init__(self, cfg: PRMConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

    def plan(self, anchors: np.ndarray) -> np.ndarray:
        nodes = self._sample_nodes(anchors)
        graph = self._build_graph(nodes)
        path_ids: list[int] = [0]

        for start in range(len(anchors) - 1):
            segment = self._shortest_path(graph, start, start + 1)
            if segment is None:
                segment = [start, start + 1]

            if path_ids and segment[0] == path_ids[-1]:
                path_ids.extend(segment[1:])
            else:
                path_ids.extend(segment)

        path = nodes[path_ids]
        return self._resample_by_arclength(path, self.cfg.resample_spacing)

    def _sample_nodes(self, anchors: np.ndarray) -> np.ndarray:
        lo = anchors.min(axis=0) - self.cfg.margin
        hi = anchors.max(axis=0) + self.cfg.margin
        lo[2] = anchors[:, 2].mean()
        hi[2] = anchors[:, 2].mean()

        samples = self.rng.uniform(lo, hi, size=(self.cfg.samples, 3))
        samples[:, 2] = anchors[:, 2].mean()

        jitter_count = min(self.cfg.samples // 2, len(anchors))
        anchor_ids = self.rng.integers(0, len(anchors), size=jitter_count)
        jitter = self.rng.normal(0.0, [0.015, 0.015, 0.0], size=(jitter_count, 3))
        biased = anchors[anchor_ids] + jitter
        biased[:, 0] = np.clip(biased[:, 0], lo[0], hi[0])
        biased[:, 1] = np.clip(biased[:, 1], lo[1], hi[1])
        biased[:, 2] = anchors[:, 2].mean()
        return np.vstack([anchors, samples, biased])

    def _build_graph(self, nodes: np.ndarray) -> list[list[tuple[int, float]]]:
        graph: list[list[tuple[int, float]]] = [[] for _ in range(len(nodes))]

        for i, p in enumerate(nodes):
            distances = np.linalg.norm(nodes - p, axis=1)
            neighbor_ids = np.argsort(distances)[1 : self.cfg.neighbors + 1]

            for j in neighbor_ids:
                dist = float(distances[j])
                if dist <= self.cfg.max_edge_len:
                    graph[i].append((int(j), dist))
                    graph[int(j)].append((i, dist))

        return graph

    @staticmethod
    def _shortest_path(
        graph: list[list[tuple[int, float]]],
        start: int,
        goal: int,
    ) -> list[int] | None:
        queue: list[tuple[float, int]] = [(0.0, start)]
        distance = {start: 0.0}
        previous: dict[int, int] = {}

        while queue:
            cost, node = heapq.heappop(queue)
            if node == goal:
                break
            if cost > distance.get(node, math.inf):
                continue

            for nxt, edge_cost in graph[node]:
                new_cost = cost + edge_cost
                if new_cost < distance.get(nxt, math.inf):
                    distance[nxt] = new_cost
                    previous[nxt] = node
                    heapq.heappush(queue, (new_cost, nxt))

        if goal not in distance:
            return None

        path = [goal]
        while path[-1] != start:
            path.append(previous[path[-1]])
        path.reverse()
        return path

    @staticmethod
    def _resample_by_arclength(path: np.ndarray, spacing: float) -> np.ndarray:
        if len(path) < 2:
            return path

        distances = np.linalg.norm(np.diff(path, axis=0), axis=1)
        cumulative = np.concatenate([[0.0], np.cumsum(distances)])
        total = float(cumulative[-1])
        if total <= 1e-12:
            return path[:1]

        n = max(2, int(math.ceil(total / spacing)) + 1)
        targets = np.linspace(0.0, total, n)
        out = np.empty((n, 3), dtype=float)
        for axis in range(3):
            out[:, axis] = np.interp(targets, cumulative, path[:, axis])
        return out


class ResultLogger:
    def __init__(self, result_dir: Path):
        self.result_dir = result_dir
        self.rows: list[dict[str, float]] = []

    def log(
        self,
        step: int,
        t: float,
        actual_pose: list[float],
        target_pos: np.ndarray,
        command_pose: list[float],
        error: np.ndarray,
        velocity_cmd: np.ndarray,
    ) -> None:
        row = {
            "step": int(step),
            "time": float(t),
            "position_error": float(np.linalg.norm(error)),
            "actual_x": float(actual_pose[0]),
            "actual_y": float(actual_pose[1]),
            "actual_z": float(actual_pose[2]),
            "target_x": float(target_pos[0]),
            "target_y": float(target_pos[1]),
            "target_z": float(target_pos[2]),
            "command_x": float(command_pose[0]),
            "command_y": float(command_pose[1]),
            "command_z": float(command_pose[2]),
            "rx": float(command_pose[3]),
            "ry": float(command_pose[4]),
            "rz": float(command_pose[5]),
            "vcmd_x": float(velocity_cmd[0]),
            "vcmd_y": float(velocity_cmd[1]),
            "vcmd_z": float(velocity_cmd[2]),
        }
        self.rows.append(row)

    def save_csv(self) -> Path:
        path = self.result_dir / "real_pid_prm_figure8_log.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0].keys()))
            writer.writeheader()
            writer.writerows(self.rows)
        return path


def cap_norm(vector: np.ndarray, limit: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm > limit and norm > 1e-12:
        return vector * (limit / norm)
    return vector


def check_path_safety(path: np.ndarray, start_pos: np.ndarray, max_radius: float, min_z: float, max_z: float) -> None:
    distances = np.linalg.norm(path - start_pos, axis=1)
    biggest = float(np.max(distances))
    if biggest > max_radius:
        raise RuntimeError(
            f"Planned path is too far from start: {biggest:.4f} m > {max_radius:.4f} m"
        )

    z_min = float(np.min(path[:, 2]))
    z_max = float(np.max(path[:, 2]))
    if z_min < min_z or z_max > max_z:
        raise RuntimeError(
            f"Planned Z range [{z_min:.4f}, {z_max:.4f}] is outside allowed "
            f"[{min_z:.4f}, {max_z:.4f}]"
        )


def check_approach_safety(start_pos: np.ndarray, first_point: np.ndarray, max_approach: float) -> None:
    distance = float(np.linalg.norm(first_point - start_pos))
    if distance > max_approach:
        raise RuntimeError(
            f"Approach from current TCP to figure-eight start is too long: "
            f"{distance:.4f} m > {max_approach:.4f} m. "
            f"Move the robot closer first, or increase --max-approach only after checking safety."
        )


def forward_kinematics_pose(rtde_c, q: list[float]) -> list[float]:
    try:
        pose = rtde_c.getForwardKinematics(q)
    except AttributeError as exc:
        raise RuntimeError(
            "RTDEControlInterface does not provide getForwardKinematics(). "
            "Run without --dry-run to physically move to the joint-offset pose, "
            "or install a newer ur_rtde package."
        ) from exc

    if pose is None or len(pose) != 6:
        raise RuntimeError(f"Unexpected forward-kinematics result: {pose}")

    return list(pose)


def run_test_move(rtde_c, rtde_r, axis_cmd: str, distance: float, speed: float, accel: float) -> None:
    pose0 = rtde_r.getActualTCPPose()
    pose1 = list(pose0)
    axis = axis_cmd[0].lower()
    sign = 1.0 if axis_cmd.endswith("+") else -1.0
    index_by_axis = {"x": 0, "y": 1, "z": 2}

    if axis not in index_by_axis or axis_cmd[-1] not in "+-":
        raise ValueError("--test-move must be one of x+, x-, y+, y-, z+, z-")

    pose1[index_by_axis[axis]] += sign * distance

    print("TEST MOVE ONLY")
    print(f"Before TCP: {[round(v, 5) for v in pose0]}")
    print(f"Command:    {axis_cmd} by {distance:.4f} m")
    print(f"Target TCP: {[round(v, 5) for v in pose1]}")
    success = rtde_c.moveL(pose1, speed, accel)
    if not success:
        raise RuntimeError("test moveL failed")

    time.sleep(0.2)
    pose2 = rtde_r.getActualTCPPose()
    print(f"After TCP:  {[round(v, 5) for v in pose2]}")
    print("Done. No figure-eight was drawn.")


def run_direct_control(
    rtde_c,
    rtde_r,
    path: np.ndarray,
    orientation: list[float],
    cfg: PIDConfig,
    logger: ResultLogger,
) -> None:
    integral = np.zeros(3, dtype=float)
    previous_error = np.zeros(3, dtype=float)
    start_time = time.perf_counter()

    try:
        for step in range(len(path) - 1):
            loop_start = time.perf_counter()
            actual_pose = rtde_r.getActualTCPPose()
            actual_pos = np.array(actual_pose[:3], dtype=float)
            target_pos = path[step]
            next_pos = path[step + 1]

            error = target_pos - actual_pos
            integral = np.clip(
                integral + error * cfg.dt,
                -cfg.integral_limit,
                cfg.integral_limit,
            )
            derivative = (error - previous_error) / cfg.dt
            feedforward = (next_pos - target_pos) / cfg.dt

            correction = cfg.kp * error + cfg.ki * integral + cfg.kd * derivative
            correction = cap_norm(correction, cfg.max_correction_speed)
            velocity_cmd = feedforward + correction
            velocity_cmd = cap_norm(velocity_cmd, cfg.servo_speed)

            command_pos = actual_pos + velocity_cmd * cfg.dt
            command_pose = [
                float(command_pos[0]),
                float(command_pos[1]),
                float(command_pos[2]),
                float(orientation[0]),
                float(orientation[1]),
                float(orientation[2]),
            ]

            rtde_c.servoL(
                command_pose,
                cfg.servo_speed,
                cfg.servo_accel,
                cfg.dt,
                cfg.lookahead_time,
                cfg.gain,
            )

            logger.log(
                step=step,
                t=time.perf_counter() - start_time,
                actual_pose=actual_pose,
                target_pos=target_pos,
                command_pose=command_pose,
                error=error,
                velocity_cmd=velocity_cmd,
            )

            previous_error = error

            if step % 25 == 0:
                print(
                    f"step={step:04d}/{len(path) - 1} | "
                    f"err={np.linalg.norm(error):.4f} m | "
                    f"target={np.round(target_pos, 4)}"
                )

            elapsed = time.perf_counter() - loop_start
            if elapsed < cfg.dt:
                time.sleep(cfg.dt - elapsed)

    finally:
        try:
            rtde_c.servoStop()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", required=True, help="Real UR5e IP address")
    parser.add_argument("--dry-run", action="store_true", help="Plan and print, but do not move")
    parser.add_argument("--test-move", choices=["x+", "x-", "y+", "y-", "z+", "z-"], default=None, help="Only move TCP a short distance to test real frame direction")
    parser.add_argument("--test-distance", type=float, default=0.02, help="Distance for --test-move [m]")
    parser.add_argument("--amp-x", type=float, default=0.08, help="Figure-eight X amplitude [m]")
    parser.add_argument("--amp-y", type=float, default=0.05, help="Figure-eight Y amplitude [m]")
    parser.add_argument("--length", type=float, default=None, help="Full figure-eight length in X [m]")
    parser.add_argument("--width", type=float, default=None, help="Full figure-eight width in Y [m]")
    parser.add_argument("--center-x", type=float, default=None, help="Force figure-eight center X [m]")
    parser.add_argument("--center-y", type=float, default=None, help="Force figure-eight center Y [m]")
    parser.add_argument("--center-z", type=float, default=None, help="Force figure-eight center Z [m]")
    parser.add_argument("--flip-x", action="store_true", help="Mirror the figure-eight in X")
    parser.add_argument("--flip-y", action="store_true", help="Mirror the figure-eight in Y")
    parser.add_argument("--joint1-offset-deg", type=float, default=0.0, help="Move joint 1 by this offset before planning [deg]")
    parser.add_argument("--cycles", type=float, default=1.0)
    parser.add_argument("--z-offset", type=float, default=0.0, help="Draw plane offset from current TCP Z [m]")
    parser.add_argument("--speed", type=float, default=0.035, help="Drawing speed [m/s]")
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--kp", type=float, default=2.5)
    parser.add_argument("--ki", type=float, default=0.0)
    parser.add_argument("--kd", type=float, default=0.03)
    parser.add_argument("--max-correction-speed", type=float, default=0.08)
    parser.add_argument("--servo-speed", type=float, default=0.10)
    parser.add_argument("--servo-accel", type=float, default=0.20)
    parser.add_argument("--start-speed", type=float, default=0.04, help="moveL speed to figure-eight start [m/s]")
    parser.add_argument("--start-accel", type=float, default=0.08, help="moveL accel to figure-eight start [m/s^2]")
    parser.add_argument("--joint-start-speed", type=float, default=0.08, help="moveJ speed for joint initial offset [rad/s]")
    parser.add_argument("--joint-start-accel", type=float, default=0.08, help="moveJ accel for joint initial offset [rad/s^2]")
    parser.add_argument("--skip-move-to-start", action="store_true", help="Do not moveL to the figure-eight start before drawing")
    parser.add_argument("--lookahead-time", type=float, default=0.10)
    parser.add_argument("--gain", type=int, default=300)
    parser.add_argument("--max-radius", type=float, default=0.30)
    parser.add_argument("--max-approach", type=float, default=0.30, help="Maximum allowed moveL distance to the figure-eight start [m]")
    parser.add_argument("--min-z", type=float, default=0.02)
    parser.add_argument("--max-z", type=float, default=1.20)
    parser.add_argument("--prm-samples", type=int, default=180)
    parser.add_argument("--prm-neighbors", type=int, default=12)
    args = parser.parse_args()

    import rtde_control
    import rtde_receive

    amp_x = args.amp_x
    amp_y = args.amp_y
    if args.length is not None:
        amp_x = 0.5 * float(args.length)
    if args.width is not None:
        amp_y = float(args.width)

    fig_cfg = FigureEightConfig(
        amp_x=amp_x,
        amp_y=amp_y,
        cycles=args.cycles,
        z_offset=args.z_offset,
        flip_x=args.flip_x,
        flip_y=args.flip_y,
    )
    pid_cfg = PIDConfig(
        dt=args.dt,
        kp=args.kp,
        ki=args.ki,
        kd=args.kd,
        draw_speed=args.speed,
        max_correction_speed=args.max_correction_speed,
        lookahead_time=args.lookahead_time,
        gain=args.gain,
        servo_speed=args.servo_speed,
        servo_accel=args.servo_accel,
    )
    prm_cfg = PRMConfig(
        samples=args.prm_samples,
        neighbors=args.prm_neighbors,
        resample_spacing=max(0.0005, pid_cfg.draw_speed * pid_cfg.dt),
    )

    print("Connecting to real UR5e...")
    rtde_r = rtde_receive.RTDEReceiveInterface(args.ip)
    rtde_c = rtde_control.RTDEControlInterface(args.ip)

    if args.test_move is not None:
        try:
            run_test_move(
                rtde_c=rtde_c,
                rtde_r=rtde_r,
                axis_cmd=args.test_move,
                distance=args.test_distance,
                speed=args.start_speed,
                accel=args.start_accel,
            )
        finally:
            rtde_c.stopScript()
        return

    original_q = rtde_r.getActualQ()
    original_pose = rtde_r.getActualTCPPose()

    initial_q = list(original_q)
    initial_q[0] += math.radians(args.joint1_offset_deg)

    def build_plan_from_pose(start_pose_for_plan: list[float]):
        start_pos_for_plan = np.array(start_pose_for_plan[:3], dtype=float)
        center_for_plan = start_pos_for_plan.copy()
        if args.center_x is not None:
            center_for_plan[0] = float(args.center_x)
        if args.center_y is not None:
            center_for_plan[1] = float(args.center_y)
        if args.center_z is not None:
            center_for_plan[2] = float(args.center_z)

        anchors_for_plan = figure8_anchors(center_for_plan, fig_cfg)
        path_for_plan = CartesianPRM(prm_cfg).plan(anchors_for_plan)
        check_path_safety(path_for_plan, center_for_plan, args.max_radius, args.min_z, args.max_z)
        check_approach_safety(start_pos_for_plan, path_for_plan[0], args.max_approach)
        return start_pos_for_plan, center_for_plan, path_for_plan

    if abs(args.joint1_offset_deg) > 1e-9:
        print(f"Joint 1 initial offset requested: {args.joint1_offset_deg:.3f} deg")
        print(f"Original q: {[round(v, 5) for v in original_q]}")
        print(f"Offset q:   {[round(v, 5) for v in initial_q]}")
        print("Planning from predicted joint-offset TCP before sending any motion...")
        start_pose = forward_kinematics_pose(rtde_c, initial_q)
        start_q = initial_q
    else:
        start_pose = original_pose
        start_q = original_q

    start_pos, center, path = build_plan_from_pose(start_pose)
    orientation = list(start_pose[3:6])

    result_dir = make_result_dir()
    np.savetxt(result_dir / "planned_path_xyz.csv", path, delimiter=",", header="x,y,z", comments="")
    logger = ResultLogger(result_dir)

    print("=" * 80)
    print("Direct Real UR5e PID + PRM Figure-Eight")
    print("=" * 80)
    print(f"Results folder: {result_dir}")
    print(f"Original joints:      {[round(v, 5) for v in original_q]}")
    print(f"Original TCP:         {[round(v, 5) for v in original_pose]}")
    print(f"Drawing init joints:  {[round(v, 5) for v in start_q]}")
    print(f"Drawing init TCP:     {[round(v, 5) for v in start_pose]}")
    print(f"Figure-eight center:  {[round(v, 5) for v in center]}")
    print(f"Figure-eight start:   {[round(v, 5) for v in path[0]]}")
    print(f"Approach dist:        {float(np.linalg.norm(path[0] - start_pos)):.5f} m to first drawing point")
    print(f"Orientation:    {[round(v, 5) for v in orientation]}")
    print(f"Path points:    {len(path)}")
    print(f"X/Y amp:        {fig_cfg.amp_x:.4f} / {fig_cfg.amp_y:.4f} m")
    print(f"Z range:        {float(np.min(path[:, 2])):.4f} .. {float(np.max(path[:, 2])):.4f} m")
    print(f"Max radius:     {float(np.max(np.linalg.norm(path - center, axis=1))):.4f} m")
    print(f"dt:             {pid_cfg.dt:.4f} s")
    print(f"speed:          {pid_cfg.draw_speed:.4f} m/s")
    print("=" * 80)

    if args.dry_run:
        print("Dry run only. No motion sent to robot.")
        rtde_c.stopScript()
        return

    try:
        if abs(args.joint1_offset_deg) > 1e-9:
            print("Moving to joint-offset initial condition with moveJ...")
            success = rtde_c.moveJ(initial_q, args.joint_start_speed, args.joint_start_accel)
            if not success:
                raise RuntimeError("moveJ for joint 1 initial offset failed.")
            time.sleep(0.2)

            start_pose = rtde_r.getActualTCPPose()
            start_q = rtde_r.getActualQ()
            start_pos, center, path = build_plan_from_pose(start_pose)
            orientation = list(start_pose[3:6])

        if not args.skip_move_to_start:
            first_pose = [
                float(path[0, 0]),
                float(path[0, 1]),
                float(path[0, 2]),
                float(orientation[0]),
                float(orientation[1]),
                float(orientation[2]),
            ]
            print("Moving to figure-eight start point with moveL...")
            print(f"Start pose: {[round(v, 5) for v in first_pose]}")
            success = rtde_c.moveL(first_pose, args.start_speed, args.start_accel)
            if not success:
                raise RuntimeError("moveL to figure-eight start failed.")

        run_direct_control(
            rtde_c=rtde_c,
            rtde_r=rtde_r,
            path=path,
            orientation=orientation,
            cfg=pid_cfg,
            logger=logger,
        )
    except KeyboardInterrupt:
        print("Stopped by user.")
        rtde_c.stopJ(0.5)
    finally:
        csv_path = logger.save_csv() if logger.rows else None
        rtde_c.stopScript()
        print("Finished.")
        if csv_path is not None:
            print(f"Log CSV: {csv_path}")


if __name__ == "__main__":
    main()
