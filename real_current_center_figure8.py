from __future__ import annotations

import argparse
import csv
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_DIR / "real_current_center_figure8_results"


def make_result_dir() -> Path:
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    result_dir = RESULTS_ROOT / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    result_dir.mkdir(parents=True, exist_ok=False)
    return result_dir


def figure8_path(
    center: np.ndarray,
    length: float,
    width: float,
    cycles: float,
    spacing: float,
    z_offset: float,
    flip_x: bool,
    flip_y: bool,
) -> np.ndarray:
    amp_x = 0.5 * length
    amp_y = width
    x_sign = -1.0 if flip_x else 1.0
    y_sign = -1.0 if flip_y else 1.0

    approx_length = max(0.01, 2.6 * (length + width) * cycles)
    count = max(80, int(math.ceil(approx_length / spacing)))
    theta = np.linspace(0.0, 2.0 * math.pi * cycles, count, endpoint=True)

    x = center[0] + x_sign * amp_x * np.sin(theta)
    y = center[1] + y_sign * amp_y * np.sin(theta) * np.cos(theta)
    z = np.full_like(x, center[2] + z_offset)
    return np.column_stack([x, y, z])


def cap_norm(vector: np.ndarray, limit: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm > limit and norm > 1e-12:
        return vector * (limit / norm)
    return vector


class Logger:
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
    ) -> None:
        self.rows.append(
            {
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
            }
        )

    def save(self) -> Path | None:
        if not self.rows:
            return None

        path = self.result_dir / "real_current_center_figure8_log.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0].keys()))
            writer.writeheader()
            writer.writerows(self.rows)
        return path


def send_servo_step(
    rtde_c,
    rtde_r,
    target_pos: np.ndarray,
    next_pos: np.ndarray,
    orientation: list[float],
    args,
    integral: np.ndarray,
    previous_error: np.ndarray,
) -> tuple[list[float], list[float], np.ndarray, np.ndarray, np.ndarray]:
    actual_pose = rtde_r.getActualTCPPose()
    actual_pos = np.array(actual_pose[:3], dtype=float)

    error = target_pos - actual_pos
    integral += error * args.dt
    integral = np.clip(integral, -args.integral_limit, args.integral_limit)
    derivative = (error - previous_error) / args.dt
    feedforward = (next_pos - target_pos) / args.dt

    velocity = (
        feedforward
        + args.kp * error
        + args.ki * integral
        + args.kd * derivative
    )
    velocity = cap_norm(velocity, args.servo_speed)

    command_pos = actual_pos + velocity * args.dt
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
        args.servo_speed,
        args.servo_accel,
        args.dt,
        args.lookahead_time,
        args.gain,
    )

    return actual_pose, command_pose, error, integral, error


def run(rtde_c, rtde_r, path: np.ndarray, orientation: list[float], args, logger: Logger) -> None:
    integral = np.zeros(3, dtype=float)
    previous_error = np.zeros(3, dtype=float)
    start_time = time.perf_counter()
    log_step = 0

    try:
        for step in range(len(path) - 1):
            target_pos = path[step]
            next_pos = path[step + 1]

            for hold in range(args.max_hold_steps):
                loop_start = time.perf_counter()

                actual_pose, command_pose, error, integral, previous_error = send_servo_step(
                    rtde_c=rtde_c,
                    rtde_r=rtde_r,
                    target_pos=target_pos,
                    next_pos=next_pos,
                    orientation=orientation,
                    args=args,
                    integral=integral,
                    previous_error=previous_error,
                )

                logger.log(
                    step=log_step,
                    t=time.perf_counter() - start_time,
                    actual_pose=actual_pose,
                    target_pos=target_pos,
                    command_pose=command_pose,
                    error=error,
                )
                log_step += 1

                err_norm = float(np.linalg.norm(error))
                if step % 25 == 0 and hold == 0:
                    print(
                        f"step={step:04d}/{len(path) - 1} | "
                        f"err={err_norm:.4f} m | "
                        f"target={np.round(target_pos, 4)}"
                    )

                elapsed = time.perf_counter() - loop_start
                if elapsed < args.dt:
                    time.sleep(args.dt - elapsed)

                if err_norm <= args.waypoint_tolerance:
                    break

        final_target = path[-1]
        settle_steps = max(0, int(round(args.settle_time / args.dt)))
        for _ in range(settle_steps):
            loop_start = time.perf_counter()
            actual_pose, command_pose, error, integral, previous_error = send_servo_step(
                rtde_c=rtde_c,
                rtde_r=rtde_r,
                target_pos=final_target,
                next_pos=final_target,
                orientation=orientation,
                args=args,
                integral=integral,
                previous_error=previous_error,
            )
            logger.log(
                step=log_step,
                t=time.perf_counter() - start_time,
                actual_pose=actual_pose,
                target_pos=final_target,
                command_pose=command_pose,
                error=error,
            )
            log_step += 1
            elapsed = time.perf_counter() - loop_start
            if elapsed < args.dt:
                time.sleep(args.dt - elapsed)

    finally:
        try:
            rtde_c.servoStop()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", required=True, help="Real UR5e IP address")
    parser.add_argument("--dry-run", action="store_true", help="Plan and print only")
    parser.add_argument("--length", type=float, default=0.40, help="Full figure-eight length [m]")
    parser.add_argument("--width", type=float, default=0.20, help="Full figure-eight width [m]")
    parser.add_argument("--cycles", type=float, default=1.0)
    parser.add_argument("--z-offset", type=float, default=0.0)
    parser.add_argument("--speed", type=float, default=0.035, help="Drawing speed [m/s]")
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--kp", type=float, default=2.5)
    parser.add_argument("--ki", type=float, default=0.0)
    parser.add_argument("--kd", type=float, default=0.03)
    parser.add_argument("--integral-limit", type=float, default=0.03)
    parser.add_argument("--servo-speed", type=float, default=0.10)
    parser.add_argument("--servo-accel", type=float, default=0.20)
    parser.add_argument("--lookahead-time", type=float, default=0.10)
    parser.add_argument("--gain", type=int, default=300)
    parser.add_argument("--waypoint-tolerance", type=float, default=0.004)
    parser.add_argument("--max-hold-steps", type=int, default=8)
    parser.add_argument("--settle-time", type=float, default=2.0)
    parser.add_argument("--flip-x", action="store_true")
    parser.add_argument("--flip-y", action="store_true")
    parser.add_argument("--min-z", type=float, default=0.02)
    parser.add_argument("--max-z", type=float, default=1.20)
    args = parser.parse_args()

    import rtde_control
    import rtde_receive

    print("Connecting to real UR5e...")
    rtde_r = rtde_receive.RTDEReceiveInterface(args.ip)
    rtde_c = rtde_control.RTDEControlInterface(args.ip)

    start_pose = rtde_r.getActualTCPPose()
    start_q = rtde_r.getActualQ()
    center = np.array(start_pose[:3], dtype=float)
    orientation = list(start_pose[3:6])
    spacing = max(0.0005, args.speed * args.dt)

    path = figure8_path(
        center=center,
        length=args.length,
        width=args.width,
        cycles=args.cycles,
        spacing=spacing,
        z_offset=args.z_offset,
        flip_x=args.flip_x,
        flip_y=args.flip_y,
    )

    z_min = float(np.min(path[:, 2]))
    z_max = float(np.max(path[:, 2]))
    if z_min < args.min_z or z_max > args.max_z:
        raise RuntimeError(
            f"Planned Z range [{z_min:.4f}, {z_max:.4f}] is outside "
            f"[{args.min_z:.4f}, {args.max_z:.4f}]"
        )

    result_dir = make_result_dir()
    np.savetxt(result_dir / "planned_path_xyz.csv", path, delimiter=",", header="x,y,z", comments="")
    logger = Logger(result_dir)

    print("=" * 80)
    print("Real UR5e Current-Center Figure-Eight")
    print("=" * 80)
    print(f"Results folder: {result_dir}")
    print(f"Current joints: {[round(v, 5) for v in start_q]}")
    print(f"Current TCP:    {[round(v, 5) for v in start_pose]}")
    print(f"Center:         {[round(v, 5) for v in center]}")
    print(f"Orientation:    {[round(v, 5) for v in orientation]}")
    print(f"Length/width:   {args.length:.4f} / {args.width:.4f} m")
    print(f"Path points:    {len(path)}")
    print(f"Z range:        {z_min:.4f} .. {z_max:.4f} m")
    print(f"First point:    {[round(v, 5) for v in path[0]]}")
    print("=" * 80)

    if args.dry_run:
        print("Dry run only. No robot motion sent.")
        rtde_c.stopScript()
        return

    try:
        run(rtde_c, rtde_r, path, orientation, args, logger)
    except KeyboardInterrupt:
        print("Stopped by user.")
        rtde_c.stopJ(0.5)
    finally:
        csv_path = logger.save()
        rtde_c.stopScript()
        print("Finished.")
        if csv_path is not None:
            print(f"Log CSV: {csv_path}")


if __name__ == "__main__":
    main()
