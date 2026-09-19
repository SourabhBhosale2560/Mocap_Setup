# relative_transform.py
import time
import argparse
import numpy as np
from scipy.spatial.transform import Rotation
from natnet import DataDescriptions, DataFrame, NatNetClient

# ── CLI args ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="Compute transform of BODY_A with respect to BODY_B using mocap data."
)
parser.add_argument("--body_a", required=True,  help="Name of body A (the one being expressed)")
parser.add_argument("--body_b", required=True,  help="Name of body B (the reference frame)")
parser.add_argument("--server", default="192.168.0.172", help="Motive PC IP")
parser.add_argument("--local",  default="192.168.0.4",   help="Your machine IP")
args = parser.parse_args()

# ── Shared state ─────────────────────────────────────────────────────────────
latest_frame = {}
body_names   = {}  # id -> name
name_to_id   = {}  # name -> id

def receive_new_frame(data_frame: DataFrame):
    for rb in data_frame.rigid_bodies:
        latest_frame[rb.id_num] = rb

def receive_new_desc(desc: DataDescriptions):
    for rb in desc.rigid_bodies:
        body_names[rb.id_num] = rb.name
        name_to_id[rb.name]   = rb.id_num
    print(f"Tracking: {list(name_to_id.keys())}")

# ── Transform math ────────────────────────────────────────────────────────────
def get_transform(rb):
    """Build 4x4 homogeneous transform (body in world frame) from a RigidBody."""
    x, y, z       = rb.pos
    qx, qy, qz, qw = rb.rot
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    T[:3,  3] = [x, y, z]
    return T

def relative_transform(T_a_world, T_b_world):
    """
    Transform of A expressed in B's frame.
    T_a_in_b = T_b_world_inv * T_a_world
    """
    T_b_inv = np.linalg.inv(T_b_world)
    return T_b_inv @ T_a_world

def print_transform(T, label):
    R = T[:3, :3]
    t = T[:3,  3]
    euler = Rotation.from_matrix(R).as_euler('xyz', degrees=True)
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")
    print(f"  Translation (meters)")
    print(f"    x={t[0]:+.4f}  y={t[1]:+.4f}  z={t[2]:+.4f}")
    print(f"  Rotation (Euler XYZ, degrees)")
    print(f"    rx={euler[0]:+.4f}  ry={euler[1]:+.4f}  rz={euler[2]:+.4f}")
    print(f"  Full 4x4 matrix")
    for row in T:
        print(f"    [{row[0]:+.4f}  {row[1]:+.4f}  {row[2]:+.4f}  {row[3]:+.4f}]")

# ── Main loop ─────────────────────────────────────────────────────────────────
streaming_client = NatNetClient(
    server_ip_address=args.server,
    local_ip_address=args.local,
    use_multicast=True
)

streaming_client.on_data_description_received_event.handlers.append(receive_new_desc)
streaming_client.on_data_frame_received_event.handlers.append(receive_new_frame)

with streaming_client:
    streaming_client.request_modeldef()
    print(f"\nComputing transform of '{args.body_a}' w.r.t. '{args.body_b}'")
    print("Press Ctrl+C to stop.\n")

    while True:
        time.sleep(0.1)
        streaming_client.update_sync()

        # Wait until both bodies are known and tracked
        if args.body_a not in name_to_id or args.body_b not in name_to_id:
            print("Waiting for both rigid bodies...")
            continue

        id_a = name_to_id[args.body_a]
        id_b = name_to_id[args.body_b]

        if id_a not in latest_frame or id_b not in latest_frame:
            print("Waiting for frame data...")
            continue

        rb_a = latest_frame[id_a]
        rb_b = latest_frame[id_b]

        if not rb_a.tracking_valid or not rb_b.tracking_valid:
            print("WARNING: one or both bodies lost tracking")
            continue

        T_a = get_transform(rb_a)
        T_b = get_transform(rb_b)
        T_a_in_b = relative_transform(T_a, T_b)

        print_transform(T_a_in_b, f"'{args.body_a}' in frame of '{args.body_b}'")