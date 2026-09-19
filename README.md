# DexCoEs Mocap — 6DoF Rigid Body Tracking

Stream and compute relative transforms between rigid bodies using an OptiTrack mocap system and the NatNet protocol.

## Overview

This project connects to an OptiTrack Motive server over the network and streams 6DoF pose data (position + quaternion) for tracked rigid bodies. The primary use case is computing the pose of a **LEAP Hand** with respect to a **RealSense Camera** — both physically marked with mocap markers and defined as rigid bodies in Motive.

```
Physical cameras → Motive (OptiTrack PC) → NatNet stream → your Python script
```

The relative transform is computed as:

```
T_hand_in_camera = T_camera_in_world⁻¹ · T_hand_in_world
```

---

## Prerequisites

- OptiTrack Motive running and streaming on a networked PC
- Rigid bodies defined in Motive for each tracked object
- Your machine and the Motive PC on the same network (same subnet, e.g. `192.168.0.x`)
- Conda installed on your machine

---

## Setup

### 1. Create and activate the conda environment

```bash
conda create -n mocap python=3.10
conda activate mocap
```

### 2. Install dependencies

```bash
# NatNet Python client (supports separate server/local IPs)
pip install git+https://github.com/TimSchneider42/python-natnet-client

# Math and transform libraries
pip install numpy scipy pyquaternion
```

### 3. Verify the installation

```bash
python -c "import natnet; print('natnet OK')"
python -c "import numpy, scipy, pyquaternion; print('all good')"
```

---

## Network Configuration

| Parameter | Description | Example |
|-----------|-------------|---------|
| `server_ip` | IP of the PC running Motive | `192.168.0.172` |
| `local_ip` | IP of your machine on the same network | `192.168.0.4` |
| `data_port` | NatNet data socket port (default) | `1511` |
| `comm_port` | NatNet command socket port (default) | `1510` |

To find your local IP:
```bash
ip addr show | grep "inet " | grep -v 127.0.0.1
```
Use the address that shares the same subnet as the Motive PC (e.g. `192.168.0.x`).

---

## Scripts

### `rigid_body_stream.py` — Live pose monitor

Streams and prints pose data for all rigid bodies Motive is currently tracking.

```bash
python rigid_body_stream.py
```

**Example output:**
```
==================================================
Frame 18
==================================================
  [RigidBody 003] (OK)
    Position : x=+0.9185  y=-1.1185  z=+0.6356  (meters)
    Rotation : qx=-0.0114  qy=-0.0022  qz=-0.0245  qw=-0.9996
    Error    : 0.001313
  [RigidBody] (OK)
    Position : x=-0.0375  y=+0.0682  z=+0.3538  (meters)
    Rotation : qx=+0.0037  qy=-0.0104  qz=+0.0305  qw=-0.9995
    Error    : 0.000474
```

- **Position** is in meters, expressed in the mocap world frame
- **Rotation** is a unit quaternion `(qx, qy, qz, qw)`
- **Error** is the mean marker residual in meters — lower is better; values below `0.002` are healthy
- Updates at 10 Hz (configurable via `time.sleep`)

---

### `relative_transform.py` — Relative 6DoF transform

Computes the pose of one rigid body expressed in the frame of another, printed as translation + Euler angles + a full 4×4 homogeneous matrix.

```bash
python relative_transform.py --body_a "<name>" --body_b "<name>"
```

| Argument | Description | Default |
|----------|-------------|---------|
| `--body_a` | Body whose pose is being expressed | required |
| `--body_b` | Reference frame body | required |
| `--server` | Motive PC IP | `192.168.0.172` |
| `--local` | Your machine IP | `192.168.0.4` |

**Example — LEAP Hand w.r.t. Camera:**
```bash
python relative_transform.py --body_a "RigidBody 003" --body_b "RigidBody"
```

**Example — Camera w.r.t. LEAP Hand:**
```bash
python relative_transform.py --body_a "RigidBody" --body_b "RigidBody 003"
```

**Example output:**
```
=======================================================
  'RigidBody 003' in frame of 'RigidBody'
=======================================================
  Translation (meters)
    x=+0.9561  y=-1.1867  z=+0.2817
  Rotation (Euler XYZ, degrees)
    rx=-0.8542  ry=-1.3201  rz=-3.2015
  Full 4x4 matrix
    [+0.9983  -0.0559  +0.0231  +0.9561]
    [+0.0557  +0.9984  +0.0113  -1.1867]
    [-0.0237  -0.0100  +0.9997  +0.2817]
    [+0.0000  +0.0000  +0.0000  +1.0000]
```

---

## Transform Math

Each rigid body's pose in the world frame is a 4×4 homogeneous matrix built from its position and quaternion:

```
T = | R  t |
    | 0  1 |
```

where `R` is the 3×3 rotation matrix and `t` is the 3×1 translation vector.

The pose of body A in body B's frame is:

```
T_A_in_B = T_B_world⁻¹ · T_A_world
```

---

## Motive Setup Checklist

Before running either script, confirm the following in Motive:

- [ ] **Data Streaming enabled** — `View → Data Streaming → Broadcast Frame Data: ON`
- [ ] **Rigid bodies defined** — at least 3 non-collinear markers per body, attached to a rigid (non-articulated) part
- [ ] **Streaming protocol** — set to NatNet, multicast mode
- [ ] **Ports match** — command `1510`, data `1511` (or update the defaults in the scripts)
- [ ] **Body names noted** — the names shown in Motive are what you pass to `--body_a` / `--body_b`

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `OSError: Cannot assign requested address` | `client_ip` set to wrong machine's IP | Use your local machine's IP, not Motive's |
| `Waiting for both rigid bodies...` | Body name mismatch | Run `rigid_body_stream.py` first to see exact names Motive sends |
| `WARNING: one or both bodies lost tracking` | Markers occluded | Check camera coverage in Motive |
| Script hangs on connect | Motive not streaming, or wrong IP/port | Verify ping, check Motive streaming panel |
| Large marker error (> 0.003) | Marker placement or calibration issue | Recalibrate in Motive, check marker rigidity |