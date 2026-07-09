# Real UR5e Figure-Eight Control

This repository contains Python scripts for controlling a real **Universal Robots UR5e** robot using RTDE.  
The project focuses on generating and tracking a Cartesian figure-eight trajectory from the robot's current TCP pose.

## Project Overview

The repository includes two main implementations:

1. **Current-center figure-eight control**
   - Generates a figure-eight trajectory around the current TCP position.
   - Uses PID-style Cartesian correction with RTDE `servoL`.
   - Saves planned trajectory and execution logs.

2. **PID + PRM figure-eight control**
   - Generates figure-eight anchor points.
   - Uses a Cartesian PRM planner to produce a smooth path.
   - Tracks the trajectory using direct PID control with feedforward velocity.
   - Includes safety checks for path radius, Z limits, and approach distance.

## Repository Structure

```text
.
├── real_current_center_figure8.py
├── real_pid_prm_figure8_direct.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Requirements

- Python 3.9+
- NumPy
- ur_rtde
- A real UR5e robot connected through the network
- UR robot with Remote Control enabled
- Correct robot IP address

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Dry run: plan only, no robot motion

Use this first to check the planned trajectory before moving the real robot.

```bash
python real_current_center_figure8.py --ip YOUR_ROBOT_IP --dry-run
```

```bash
python real_pid_prm_figure8_direct.py --ip YOUR_ROBOT_IP --dry-run
```

### 2. Test TCP frame direction

Before drawing the trajectory, test the real TCP direction with a small safe motion:

```bash
python real_pid_prm_figure8_direct.py --ip YOUR_ROBOT_IP --test-move x+ --test-distance 0.02
```

Available test directions:

```text
x+  x-  y+  y-  z+  z-
```

### 3. Run current-center figure-eight trajectory

```bash
python real_current_center_figure8.py --ip YOUR_ROBOT_IP --length 0.40 --width 0.20 --speed 0.035
```

### 4. Run PID + PRM figure-eight trajectory

```bash
python real_pid_prm_figure8_direct.py --ip YOUR_ROBOT_IP --length 0.16 --width 0.05 --speed 0.035
```

## Important Safety Notes

This code sends motion commands to a real robot. Use it only under supervision and with a safe workspace.

Before running on the real robot:

- Start with `--dry-run`.
- Use a very small trajectory first.
- Test TCP direction using `--test-move`.
- Keep emergency stop accessible.
- Keep the speed and acceleration low.
- Make sure the robot workspace is free of obstacles.
- Do not hard-code or publish private robot IP addresses.
- Do not run the scripts without a supervisor if required by the lab rules.

## Output Files

Each run creates a timestamped results folder.

For `real_current_center_figure8.py`:

```text
real_current_center_figure8_results/
└── run_YYYYMMDD_HHMMSS/
    ├── planned_path_xyz.csv
    └── real_current_center_figure8_log.csv
```

For `real_pid_prm_figure8_direct.py`:

```text
real_pid_prm_figure8_results/
└── run_YYYYMMDD_HHMMSS/
    ├── planned_path_xyz.csv
    └── real_pid_prm_figure8_log.csv
```

The logs include:

- actual TCP position
- target position
- commanded position
- position error
- command velocity

## Example Command for Safe First Test

```bash
python real_pid_prm_figure8_direct.py --ip YOUR_ROBOT_IP --dry-run --length 0.10 --width 0.03 --speed 0.02
```

Then, after checking the plan:

```bash
python real_pid_prm_figure8_direct.py --ip YOUR_ROBOT_IP --length 0.10 --width 0.03 --speed 0.02
```

## Author

Ahmad Ahmad  
Master's Student in Robotics / Intelligent Systems  
ITMO University

## Project Links

Add your report, video, and additional materials here:

- Project video: `https://drive.google.com/file/d/1W1Kul-PLjEWA3hUQyYZzvJdDlIDjUlVn/view?usp=drive_link`
- Project report: `https://drive.google.com/file/d/1z4PjwBLW-GOKRAPPdPe-K1knKfsDAU5v/view?usp=drive_link`

