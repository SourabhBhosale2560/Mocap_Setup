import time
from natnet import DataDescriptions, DataFrame, NatNetClient

latest_frame = {}
body_names = {}

def receive_new_frame(data_frame: DataFrame):
    for rb in data_frame.rigid_bodies:
        latest_frame[rb.id_num] = rb

def receive_new_desc(desc: DataDescriptions):
    for rb in desc.rigid_bodies:
        body_names[rb.id_num] = rb.name
        print(f"Tracking rigid body: id={rb.id_num}, name='{rb.name}'")

def print_frame(frame_num):
    print(f"\n{'='*50}")
    print(f"Frame {frame_num}")
    print(f"{'='*50}")
    for rb_id, rb in latest_frame.items():
        name = body_names.get(rb_id, f"id={rb_id}")
        x, y, z = rb.pos
        qx, qy, qz, qw = rb.rot
        valid = "OK" if rb.tracking_valid else "LOST"
        print(f"  [{name}] ({valid})")
        print(f"    Position : x={x:+.4f}  y={y:+.4f}  z={z:+.4f}  (meters)")
        print(f"    Rotation : qx={qx:+.4f}  qy={qy:+.4f}  qz={qz:+.4f}  qw={qw:+.4f}")
        print(f"    Error    : {rb.marker_error:.6f}")

streaming_client = NatNetClient(
    server_ip_address="192.168.0.172",
    local_ip_address="192.168.0.4",
    use_multicast=True
)

streaming_client.on_data_description_received_event.handlers.append(receive_new_desc)
streaming_client.on_data_frame_received_event.handlers.append(receive_new_frame)

with streaming_client:
    streaming_client.request_modeldef()
    i = 0
    while True:
        time.sleep(0.1)   # 10Hz print rate
        streaming_client.update_sync()
        if latest_frame:
            print_frame(i)
        i += 1