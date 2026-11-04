#!/usr/bin/env python3
"""
camera_marker_calib.py - camera optical frame <-> OptiTrack rigid-body offset (T_M_C).

Frames: W Motive world, M camera rigid body, C camera optical frame (OpenCV), B ChArUco board.
Per static sample i:  T_W_M_i * X = Z * inv(T_C_B_i),  X = T_M_C (wanted), Z = T_W_B (solved jointly).

  capture : SPACE = static sample (mocap averaged over --hold s) -> sample_XXX.npz + png
  solve   : closed-form init -> reprojection refinement -> outlier pass -> calib_result.json
  live    : board corners predicted from mocap + calib (green) vs detected (red)

Use:  T_M_C, _, K, D = load_calib("calib_final15/calib_result.json");  T_W_C = T_W_M @ T_M_C
"""
import argparse
import glob
import json
import os
import time
from collections import deque

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R


# --------------------------------------------------------------------------- SE(3) utils
def T_from_Rt(Rm, t):
    T = np.eye(4)
    T[:3, :3] = Rm
    T[:3, 3] = np.asarray(t).ravel()
    return T


def T_inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def T_to_vec(T):
    return np.r_[R.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def vec_to_T(v):
    return T_from_Rt(R.from_rotvec(v[:3]).as_matrix(), v[3:6])


def T_delta(A, B):
    """(translation mm, rotation deg) between two poses."""
    D = T_inv(A) @ B
    return np.linalg.norm(D[:3, 3]) * 1e3, np.degrees(R.from_matrix(D[:3, :3]).magnitude())


# --------------------------------------------------------------------------- ChArUco
def make_board(a):
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a.dict))
    board = cv2.aruco.CharucoBoard((a.squares_x, a.squares_y), a.square_len, a.marker_len, dic)
    board.setLegacyPattern(a.legacy)  # True for boards generated with OpenCV < 4.6 (even rows)
    params = cv2.aruco.CharucoParameters()
    det_params = cv2.aruco.DetectorParameters()
    det_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return board, cv2.aruco.CharucoDetector(board, params, det_params)


def detect(detector, board, gray, K, D, min_corners, min_ippe_ratio=3.0):
    ch_c, ch_ids, m_c, m_ids = detector.detectBoard(gray)
    if ch_ids is None or len(ch_ids) < min_corners:
        return None
    obj = board.getChessboardCorners()[ch_ids.ravel()].astype(np.float64)
    img = ch_c.reshape(-1, 2).astype(np.float64)
    # reject near-collinear detections (single row/column) - PnP is ill-posed
    if np.linalg.svd(obj[:, :2] - obj[:, :2].mean(0), compute_uv=False)[1] < 1e-3:
        return None
    # planar target: reject views where the flipped (IPPE) pose fits almost as well
    n, rvs, tvs, errs = cv2.solvePnPGeneric(obj, img, K, D, flags=cv2.SOLVEPNP_IPPE)
    if n == 0:
        return None
    errs = np.asarray(errs).ravel()
    if n > 1 and errs[1] < min_ippe_ratio * max(errs[0], 1e-9):
        return None
    rvec, tvec = rvs[0], tvs[0]
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, D, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, 1))))
    T_C_B = T_from_Rt(cv2.Rodrigues(rvec)[0], tvec)
    return dict(obj=obj, img=img, ids=ch_ids.ravel(), T_C_B=T_C_B, rms=rms,
                rvec=rvec, tvec=tvec, ch_c=ch_c, ch_ids=ch_ids, m_c=m_c, m_ids=m_ids)


# --------------------------------------------------------------------------- NatNet
def local_ip_towards(server_ip):
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((server_ip, 1510))
        return s.getsockname()[0]
    finally:
        s.close()


class Mocap:
    def __init__(self, server, local, body, multicast=True):
        from natnet import NatNetClient
        local = local or local_ip_towards(server)
        print(f"[mocap] server={server} local={local} {'multicast' if multicast else 'unicast'}")
        self.client = NatNetClient(server_ip_address=server, local_ip_address=local,
                                   use_multicast=multicast)
        self.body, self.id, self.names = body, None, {}
        self.n_def, self.n_vis = None, None  # markers defined in Motive / visible this frame
        self.buf = deque(maxlen=5000)
        self.all = {}  # id -> latest sample, every rigid body
        self._dup_warned = False
        self.client.on_data_description_received_event.handlers.append(self._desc)
        self.client.on_data_frame_received_event.handlers.append(self._frame)

    def _desc(self, desc):
        same = [rb.id_num for rb in desc.rigid_bodies if rb.name == self.body]
        for rb in desc.rigid_bodies:
            self.names[rb.id_num] = rb.name
            if rb.name == self.body:
                self.id = rb.id_num
                self.n_def = len(getattr(rb, "markers", ()) or ()) or None
        if len(same) > 1:
            print(f"[mocap] WARNING: {len(same)} rigid bodies named '{self.body}' (ids {same}) -> rename/delete "
                  f"the extra one in Motive")

    def _frame(self, f):
        now = time.monotonic()
        mine = []
        lms = getattr(f, "labeled_markers", None)
        if lms is not None and self.id is not None:  # model id = high 16 bits; param bit0 = occluded
            self.n_vis = sum(1 for m in lms if (int(m.id_num) >> 16) == self.id and not (int(getattr(m, "param", 0)) & 1))
        for rb in f.rigid_bodies:
            s = (now, bool(rb.tracking_valid), np.asarray(rb.pos, float),
                 np.asarray(rb.rot, float), float(rb.marker_error), self.n_vis)
            if rb.id_num not in self.all or s[1]:
                self.all[rb.id_num] = s
            if rb.id_num == self.id:
                mine.append(s)
        if mine:
            # assets sharing a Streaming ID: keep one entry per frame, prefer the tracked one
            if len(mine) > 1 and not self._dup_warned:
                print(f"[mocap] WARNING: {len(mine)} rigid bodies stream with id {self.id} -> two assets share "
                      f"a Streaming ID in Motive; using the tracked one. Fix: give each a unique Streaming ID.")
                self._dup_warned = True
            ok = [m for m in mine if m[1]]
            self.buf.append(min(ok, key=lambda m: m[4]) if ok else mine[0])

    def latest_by_name(self, name):
        i = next((k for k, n in self.names.items() if n == name), None)
        return self.all.get(i)

    def __enter__(self):
        self.client.__enter__()
        self.client.request_modeldef()
        return self

    def __exit__(self, *e):
        return self.client.__exit__(*e)

    def pump(self):
        self.client.update_sync()

    def latest(self):
        return self.buf[-1] if self.buf else None

    def window(self, t0, t1):
        return [s for s in self.buf if t0 <= s[0] <= t1]


def average_pose(samples):
    pos = np.stack([s[2] for s in samples])
    rots = R.from_quat(np.stack([s[3] for s in samples]))  # NatNet: (qx, qy, qz, qw)
    r_mean = rots.mean()
    pos_std = float(np.linalg.norm(pos.std(0)) * 1e3)  # mm
    rot_std = float(np.degrees(np.sqrt(np.mean((r_mean.inv() * rots).magnitude() ** 2))))
    return T_from_Rt(r_mean.as_matrix(), pos.mean(0)), pos_std, rot_std


# --------------------------------------------------------------------------- camera
def load_intrinsics_npz(path, width, height):
    z = np.load(path)
    if "image_size" in z and tuple(int(v) for v in z["image_size"]) != (width, height):
        raise SystemExit(f"{path} is for {tuple(int(v) for v in z['image_size'])}, stream is {(width, height)}")
    return z["camera_matrix"].astype(float), z["dist_coeffs"].astype(float).ravel()


def open_camera(a):
    """-> (grab() -> BGR image, K, D, close()). --camera webcam | realsense."""
    if a.camera == "webcam":
        if not a.intrinsics:
            raise SystemExit("webcam needs --intrinsics camera_intrinsics.npz (from camera_calibration.py)")
        K, D = load_intrinsics_npz(a.intrinsics, a.width, a.height)
        dev = f"/dev/video{a.device}"
        cap = None
        for src, api in [(dev, cv2.CAP_V4L2), (a.device, cv2.CAP_V4L2), (dev, cv2.CAP_ANY), (a.device, cv2.CAP_ANY)]:
            cap = cv2.VideoCapture(src, api)
            if cap.isOpened():
                print(f"[webcam] opened {src!r} via {cap.getBackendName()}")
                break
        if cap is None or not cap.isOpened():
            if not os.path.exists(dev):
                vids = sorted(glob.glob("/dev/video*"))
                raise SystemExit(f"{dev} does not exist (webcam unplugged/replugged -> new number?).\n"
                                 f"  present: {' '.join(vids) or 'none'}\n"
                                 f"  run: v4l2-ctl --list-devices   and use the FIRST /dev/videoN under the webcam's name")
            busy = os.popen(f"fuser {dev} 2>/dev/null").read().strip()
            raise SystemExit(
                f"cannot open {dev}.\n"
                f"  busy?        {('YES, PIDs: ' + busy + '  -> close that app (cheese/guvcview/other script)') if busy else 'no process holds it'}\n"
                f"  permission?  {'OK' if os.access(dev, os.R_OK | os.W_OK) else 'NO -> sudo usermod -aG video $USER, then log out/in'}\n"
                f"  opencv: {cv2.__version__}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # 720p@30 usually needs MJPG
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        cap.set(cv2.CAP_PROP_FPS, a.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                            # avoid stale buffered frames
        # autofocus would change the focal length -> intrinsics invalid
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        if a.focus >= 0:
            cap.set(cv2.CAP_PROP_FOCUS, a.focus)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (w, h) != (a.width, a.height):
            raise SystemExit(f"webcam gives {w}x{h}, intrinsics are for {a.width}x{a.height}")
        af = cap.get(cv2.CAP_PROP_AUTOFOCUS)
        print(f"[webcam] /dev/video{a.device} {w}x{h}  autofocus={af:.0f}  fx={K[0,0]:.1f} fy={K[1,1]:.1f}")
        if af not in (0, -1):
            print("[webcam] WARNING: autofocus still on. Fix: v4l2-ctl -d /dev/video%d -c focus_automatic_continuous=0"
                  % a.device)
        for _ in range(30):
            cap.read()  # exposure settle

        def grab():
            cap.grab()  # drop one possibly-stale buffered frame
            ok, img = cap.read()
            if not ok:
                raise SystemExit("webcam read failed")
            return img
        return grab, K, D, cap.release

    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, a.width, a.height, rs.format.bgr8, a.fps)
    if a.serial:
        cfg.enable_device(a.serial)
    prof = pipe.start(cfg)  # colour only -> D4xx IR projector stays off, no ghost markers in Motive
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], float)
    D = np.asarray(intr.coeffs, float)
    if a.intrinsics:  # own Zhang calibration instead of factory
        K, D = load_intrinsics_npz(a.intrinsics, a.width, a.height)
        print(f"[intrinsics] using {a.intrinsics}: fx={K[0,0]:.1f} (factory {intr.fx:.1f})")
    elif str(intr.model).endswith("inverse_brown_conrady") and np.abs(D).max() > 1e-6:
        print("[rs] WARNING: inverse Brown-Conrady != OpenCV model; use --intrinsics or --recalib_intrinsics.")
    for _ in range(30):
        pipe.wait_for_frames()  # AE settle

    def grab():
        return np.asanyarray(pipe.wait_for_frames().get_color_frame().get_data()).copy()
    return grab, K, D, pipe.stop


# --------------------------------------------------------------------------- capture
def capture(a):
    os.makedirs(a.out, exist_ok=True)
    board, detector = make_board(a)
    k = len(glob.glob(os.path.join(a.out, "sample_*.npz")))
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except AttributeError:
        pass
    # poses already captured (also from earlier runs) -> refuse near-duplicates
    prev = [np.load(f)["T_W_M"] for f in sorted(glob.glob(os.path.join(a.out, "sample_*.npz")))]
    grab, K, D, close = open_camera(a)

    with Mocap(a.server, a.local, a.body, multicast=not a.unicast) as mc:
        print(f"[mocap] waiting for rigid body '{a.body}' ... SPACE=capture  q=quit"
              + (f"  (auto every {a.auto:.1f}s at a new, still pose with >= {a.min_markers} markers)" if a.auto > 0 else ""))
        t_last, last_n = 0.0, -1
        while True:
            img = grab()
            mc.pump()
            det = detect(detector, board, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), K, D, a.min_corners, a.min_ippe_ratio)
            vis = img.copy()
            if det is not None:
                for (u, v), cid in zip(det["img"], det["ids"]):  # own drawing: OpenCV 5 shape assert
                    cv2.circle(vis, (int(u), int(v)), 6, (0, 0, 255), 2)
                    cv2.putText(vis, str(int(cid)), (int(u) + 6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                cv2.drawFrameAxes(vis, K, D, det["rvec"], det["tvec"], 2 * a.square_len)
            s = mc.latest()
            if mc.id is None:
                mtxt = f"mocap: no body '{a.body}' (have: {', '.join(sorted(mc.names.values())) or '-'})"
            else:
                mtxt = "mocap: --" if s is None else \
                    f"mocap: {'OK' if s[1] else 'LOST'}  err={s[4]*1e3:.2f}mm"
            ctxt = "board: --" if det is None else \
                f"board: {len(det['ids'])} pts  rms={det['rms']:.2f}px  z={det['T_C_B'][2,3]:.2f}m"
            mk_ok = mc.n_vis is None or mc.n_vis >= a.min_markers
            ktxt = f"markers: {'?' if mc.n_vis is None else mc.n_vis}/{mc.n_def or '?'} (need {a.min_markers})"
            if mc.n_vis != last_n:
                print(f"  [mocap] {ktxt}{'' if mk_ok else '  -> capture blocked'}")
                last_n = mc.n_vis
            for j, t in enumerate([f"samples: {k}", mtxt, ctxt, ktxt]):
                cv2.putText(vis, t, (10, 30 + 28 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 0) if j < 3 or mk_ok else (0, 0, 255), 2)
            cv2.imshow("calib", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            ready = det is not None and s is not None and s[1] and mk_ok
            new_pose = ready and all(not (T_delta(P, rb_to_T(s))[1] < a.min_view_deg and T_delta(P, rb_to_T(s))[0] < a.min_view_mm)
                                     for P in prev)
            rec = mc.window(time.monotonic() - 0.5, time.monotonic())
            st = average_pose(rec) if len(rec) >= 10 and all(w[1] for w in rec) else None
            still = st is not None and st[1] < a.max_pos_std and st[2] < a.max_rot_std
            auto_go = a.auto > 0 and new_pose and still and time.monotonic() - t_last >= a.auto
            if key != ord(" ") and not auto_go:
                continue
            if not mk_ok:
                print(f"  REJECT: only {mc.n_vis} markers of '{a.body}' visible (need {a.min_markers})");  continue
            t_last = time.monotonic()

            # static sample
            t0, dets, last = time.monotonic(), [], None
            while time.monotonic() - t0 < a.hold:
                last = grab()
                mc.pump()
                d = detect(detector, board, cv2.cvtColor(last, cv2.COLOR_BGR2GRAY), K, D, a.min_corners, a.min_ippe_ratio)
                if d is not None:
                    dets.append(d)
            win = mc.window(t0, time.monotonic())
            if mc.id is None:
                print(f"  REJECT: no rigid body named '{a.body}' in Motive. Streamed bodies: "
                      f"{sorted(mc.names.values()) or 'none yet (is Motive streaming rigid bodies?)'}")
                continue
            n_ok = sum(w[1] for w in win)
            if len(win) < 10 or n_ok < len(win):
                print(f"  REJECT: mocap frames in hold window: {len(win)}, tracked: {n_ok} "
                      f"-> {'markers occluded / body not tracked in Motive' if n_ok < len(win) else 'stream too slow'}")
                continue
            if len(dets) < 3:
                print("  REJECT: board not detected stably");  continue
            n_min = min((w[5] for w in win if w[5] is not None), default=None)
            if n_min is not None and n_min < a.min_markers:
                print(f"  REJECT: only {n_min} markers visible during hold (need {a.min_markers})");  continue
            T_W_M, pstd, rstd = average_pose(win)
            if prev:
                dd = [T_delta(P, T_W_M) for P in prev]
                j = int(np.argmin([r for _, r in dd]))
                if dd[j][1] < a.min_view_deg and dd[j][0] < a.min_view_mm:
                    print(f"  REJECT: same view as sample {j:03d} (only {dd[j][1]:.1f} deg / {dd[j][0]:.0f} mm apart)"
                          f" -> tilt/roll/move to a NEW pose")
                    continue
            # motion test = mocap stillness; PnP spread is mostly detection noise -> loose limit
            cam_jit = max(T_delta(dets[0]["T_C_B"], d["T_C_B"])[0] for d in dets)
            if pstd > a.max_pos_std or rstd > a.max_rot_std or cam_jit > a.max_cam_jitter:
                print(f"  REJECT: motion (mocap {pstd:.2f}mm/{rstd:.3f}deg, cam {cam_jit:.2f}mm)")
                continue
            # average corners over frames with the same id set, then one PnP
            key = max({tuple(x["ids"]) for x in dets}, key=lambda k: sum(tuple(x["ids"]) == k for x in dets))
            same = [x for x in dets if tuple(x["ids"]) == key]
            d = dict(same[-1])
            d["img"] = np.mean([x["img"] for x in same], axis=0)
            ok, rv, tv = cv2.solvePnP(d["obj"], d["img"], K, D, rvec=same[-1]["rvec"].copy(),
                                      tvec=same[-1]["tvec"].copy(), useExtrinsicGuess=True,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
            pr, _ = cv2.projectPoints(d["obj"], rv, tv, K, D)
            d["T_C_B"] = T_from_Rt(cv2.Rodrigues(rv)[0], tv)
            d["rms"] = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - d["img"]) ** 2, 1))))
            path = os.path.join(a.out, f"sample_{k:03d}")
            np.savez(path + ".npz", T_W_M=T_W_M, T_C_B=d["T_C_B"], obj=d["obj"], img=d["img"],
                     ids=d["ids"], K=K, D=D, size=np.array([a.width, a.height]),
                     mocap_pos_std_mm=pstd, mocap_rot_std_deg=rstd,
                     marker_err=np.mean([w[4] for w in win]), pnp_rms=d["rms"])
            cv2.imwrite(path + ".png", last)
            prev.append(T_W_M)
            k += 1
            print(f"  sample {k:3d}: {len(d['ids'])} pts x {len(same)} frames, pnp {d['rms']:.2f}px, "
                  f"z={d['T_C_B'][2,3]:.2f}m, mocap std {pstd:.2f}mm/{rstd:.3f}deg, "
                  f"markers {'?' if n_min is None else n_min}/{mc.n_def or '?'}")
    close()
    cv2.destroyAllWindows()


# --------------------------------------------------------------------------- solve
def rotation_diversity(T_W_M):
    rv = []
    for i in range(len(T_W_M)):
        for j in range(i + 1, len(T_W_M)):
            rv.append(R.from_matrix((T_inv(T_W_M[i]) @ T_W_M[j])[:3, :3]).as_rotvec())
    rv = np.array(rv)
    ang = np.degrees(np.linalg.norm(rv, axis=1))
    sv = np.linalg.svd(rv, compute_uv=False)
    return ang.max(), sv / sv[0]


def _project_SO3(M):
    U, _, Vt = np.linalg.svd(M)
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def axzb_linear(A, B):
    """Closed-form A_i X = Z B_i (Shah-style Kronecker). A_i = T_W_M_i, B_i = T_B_C_i.
    Returns X = T_M_C, Z = T_W_B. OpenCV-version independent (no calibrateRobotWorldHandEye)."""
    I3 = np.eye(3)
    # rotation: (I (x) R_A) vec(R_X) - (R_B^T (x) I) vec(R_Z) = 0   (column-major vec)
    M = np.vstack([np.hstack([np.kron(I3, a[:3, :3]), -np.kron(b[:3, :3].T, I3)]) for a, b in zip(A, B)])
    v = np.linalg.svd(M)[2][-1]
    Rx, Rz = v[:9].reshape(3, 3, order="F"), v[9:].reshape(3, 3, order="F")
    s = np.sign(np.linalg.det(Rx)) * abs(np.linalg.det(Rx)) ** (-1 / 3)
    Rx, Rz = _project_SO3(s * Rx), _project_SO3(s * Rz)
    # translation: R_A t_X - t_Z = R_Z t_B - t_A
    Mt = np.vstack([np.hstack([a[:3, :3], -I3]) for a in A])
    bt = np.concatenate([Rz @ b[:3, 3] - a[:3, 3] for a, b in zip(A, B)])
    t = np.linalg.lstsq(Mt, bt, rcond=None)[0]
    return T_from_Rt(Rx, t[:3]), T_from_Rt(Rz, t[3:])


def reproj_residuals(p, S, K, D):
    Xinv, Z = T_inv(vec_to_T(p[:6])), vec_to_T(p[6:])
    out = []
    for s in S:
        T_C_B = Xinv @ T_inv(s["T_W_M"]) @ Z
        proj, _ = cv2.projectPoints(s["obj"], cv2.Rodrigues(T_C_B[:3, :3])[0], T_C_B[:3, 3], K, D)
        out.append((proj.reshape(-1, 2) - s["img"]).ravel())
    return np.concatenate(out)


def per_sample_rms(p, S, K, D):
    r = reproj_residuals(p, S, K, D)
    out, o = [], 0
    for s in S:
        n = 2 * len(s["obj"])
        out.append(np.sqrt(np.mean(r[o:o + n].reshape(-1, 2) ** 2) * 2))
        o += n
    return np.array(out)


def solve(a):
    files = sorted(glob.glob(os.path.join(a.out, "sample_*.npz")))
    S = [dict(np.load(f)) for f in files]
    for s, f in zip(S, files):
        s["name"] = os.path.basename(f)
    assert len(S) >= 6, f"need >= 6 samples, have {len(S)}"
    K, D = S[0]["K"], S[0]["D"]

    if a.recalib_intrinsics:
        rms, K, D, rv, tv = cv2.calibrateCamera(
            [s["obj"].astype(np.float32) for s in S], [s["img"].astype(np.float32) for s in S],
            tuple(int(x) for x in S[0]["size"]), K.copy(), np.zeros(5),
            flags=cv2.CALIB_USE_INTRINSIC_GUESS)
        print(f"[intrinsics] re-estimated, rms={rms:.3f}px\nK=\n{K}\nD={D.ravel()}")
        for s, r_, t_ in zip(S, rv, tv):
            s["T_C_B"] = T_from_Rt(cv2.Rodrigues(r_)[0], t_)
        print("  (low sample count -> intrinsics may be worse than factory; compare final rms)")

    max_ang, sv = rotation_diversity([s["T_W_M"] for s in S])
    print(f"[diversity] max relative rotation {max_ang:.1f} deg, axis spread sv={np.round(sv, 3)}")
    if max_ang < 30 or sv[-1] < 0.15:
        print("  WARNING: weak rotation excitation -> X poorly constrained. Add tilted / rolled views.")

    def run(S):
        X0, Z0 = axzb_linear([s["T_W_M"] for s in S], [T_inv(s["T_C_B"]) for s in S])
        p0 = np.r_[T_to_vec(X0), T_to_vec(Z0)]
        if a.board_z is not None:
            # known board height removes the offset component along a shared rotation axis
            p0[11] = a.board_z
            fixed = a.board_z

            def resid_fixed(q, S, K, D):
                return reproj_residuals(np.r_[q, fixed], S, K, D)
            r2 = least_squares(resid_fixed, p0[:11], args=(S, K, D), loss="huber", f_scale=1.0,
                               x_scale="jac", method="trf")
            res = r2
            res.x = np.r_[r2.x, fixed]
            res.jac = np.c_[r2.jac, np.zeros(len(r2.fun))]
            return X0, Z0, res
        res = least_squares(reproj_residuals, p0, args=(S, K, D), loss="huber", f_scale=1.0,
                            x_scale="jac", method="trf")
        return X0, Z0, res

    X0, Z0, res = run(S)
    rms_i = per_sample_rms(res.x, S, K, D)
    thr = max(a.outlier_px, 3.0 * np.median(rms_i))
    keep = rms_i < thr
    if (~keep).any():
        print(f"[outliers] dropping {[s['name'] for s, k in zip(S, keep) if not k]} (> {thr:.2f}px)")
        S = [s for s, k in zip(S, keep) if k]
        X0, Z0, res = run(S)
        rms_i = per_sample_rms(res.x, S, K, D)

    X, Z = vec_to_T(res.x[:6]), vec_to_T(res.x[6:])
    r = res.fun.reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum(r ** 2, 1))))

    # 1-sigma from Gauss-Newton covariance (pixel noise from residuals)
    J = res.jac
    dof = max(1, len(res.fun) - len(res.x))
    sigma2 = float(res.fun @ res.fun) / dof
    if a.board_z is not None:
        J = J[:, :11]
    try:
        cov = np.linalg.inv(J.T @ J) * sigma2
        sd = np.sqrt(np.diag(cov))
        sd_rot_deg, sd_t_mm = np.degrees(np.linalg.norm(sd[:3])), np.linalg.norm(sd[3:6]) * 1e3
    except np.linalg.LinAlgError:
        sd_rot_deg = sd_t_mm = float("nan")

    # per-sample closed-form X_i spread (consistency check, independent of pixels)
    Xi = [T_inv(s["T_W_M"]) @ Z @ T_inv(s["T_C_B"]) for s in S]
    dX = np.array([T_delta(X, x) for x in Xi])

    print("\n================ RESULT ================")
    print(f"samples used        : {len(S)}")
    print(f"reproj RMS (chain)  : {rms:.3f} px   (per-sample median {np.median(rms_i):.3f}, "
          f"max {rms_i.max():.3f})")
    print(f"PnP-only RMS median : {np.median([s['pnp_rms'] for s in S]):.3f} px  (lower bound)")
    print(f"init->refined shift : X {T_delta(X0, X)[0]:.2f}mm/{T_delta(X0, X)[1]:.3f}deg")
    print(f"X_i spread          : {np.median(dX[:,0]):.2f}mm / {np.median(dX[:,1]):.3f}deg median, "
          f"{dX[:,0].max():.2f}mm / {dX[:,1].max():.3f}deg max")
    print(f"1-sigma on T_M_C    : {sd_t_mm:.2f} mm, {sd_rot_deg:.3f} deg  "
          f"(pixel-noise only -> optimistic; true error ~ X_i spread / sqrt(N) x 2-4)")
    q = R.from_matrix(X[:3, :3]).as_quat()
    print(f"\nT_M_C  ({a.body} -> colour optical)\n{np.array2string(X, precision=6, suppress_small=True)}")
    print(f"  t = {X[:3,3]}  q(xyzw) = {q}")
    print(f"\nT_W_B  (board in mocap world)\n{np.array2string(Z, precision=6, suppress_small=True)}")

    if a.assumed_board:
        Zg = np.loadtxt(a.assumed_board).reshape(4, 4)
        dt, dr = T_delta(Zg, Z)
        print(f"\n[assumed board] |assumed - solved| = {dt:.2f} mm, {dr:.3f} deg")
        Xg = [T_inv(s["T_W_M"]) @ Zg @ T_inv(s["T_C_B"]) for s in S]
        Xg_mean = T_from_Rt(R.from_matrix([x[:3, :3] for x in Xg]).mean().as_matrix(),
                            np.mean([x[:3, 3] for x in Xg], 0))
        dt, dr = T_delta(Xg_mean, X)
        print(f"  single-shot X using assumed board differs from joint X by {dt:.2f} mm, {dr:.3f} deg")

    out = dict(body=a.body, child_frame="camera_color_optical_frame",
               T_marker_cam=X.tolist(), translation_m=X[:3, 3].tolist(), quat_xyzw=q.tolist(),
               T_world_board=Z.tolist(), reproj_rms_px=rms, sigma_t_mm=sd_t_mm,
               sigma_rot_deg=sd_rot_deg, n_samples=len(S), K=np.asarray(K).tolist(),
               D=np.asarray(D).ravel().tolist(), samples=[s["name"] for s in S],
               date=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(a.out, "calib_result.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved {os.path.join(a.out, 'calib_result.json')}")
    print("verify with:  python camera_marker_calib.py live --body ... (green = mocap-predicted corners)")


# --------------------------------------------------------------------------- runtime helpers
def load_calib(path):
    """-> (T_M_C, T_W_B, K, D). Use: T_W_C = T_W_M @ T_M_C ; T_C_X = inv(T_W_C) @ T_W_X."""
    c = json.load(open(path))
    return (np.array(c["T_marker_cam"]), np.array(c["T_world_board"]),
            np.array(c["K"]), np.array(c["D"]))


def rb_to_T(sample):
    return T_from_Rt(R.from_quat(sample[3]).as_matrix(), sample[2])


# --------------------------------------------------------------------------- live check
def live(a):
    """Overlay board corners predicted purely from mocap + calib on the live image.
    Green (mocap chain) should sit on red (detected). Optionally print --target body in camera frame."""
    X, Z, K, D = load_calib(os.path.join(a.out, "calib_result.json"))
    Xinv = T_inv(X)
    board, detector = make_board(a)
    obj_all = board.getChessboardCorners().astype(np.float64)

    grab, _, _, close = open_camera(a)  # K, D come from the calibration file

    cam = Mocap(a.server, a.local, a.body, multicast=not a.unicast)
    with cam:
        while True:
            img = grab()
            cam.pump()
            s = cam.latest()
            if s is None or not s[1]:
                cv2.imshow("live", img)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
                continue
            T_W_C = rb_to_T(s) @ X
            T_C_B = Xinv @ T_inv(rb_to_T(s)) @ Z
            proj, _ = cv2.projectPoints(obj_all, cv2.Rodrigues(T_C_B[:3, :3])[0], T_C_B[:3, 3], K, D)
            proj = proj.reshape(-1, 2)
            det = detect(detector, board, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), K, D, a.min_corners, a.min_ippe_ratio)
            txt = []
            if det is not None:
                for p in det["img"]:
                    cv2.circle(img, tuple(int(v) for v in p), 6, (0, 0, 255), 2)
                err = np.linalg.norm(proj[det["ids"]] - det["img"], axis=1)
                txt.append(f"mocap-chain err: mean {err.mean():.2f}px  max {err.max():.2f}px")
            for p in proj:
                if 0 <= p[0] < a.width and 0 <= p[1] < a.height:
                    cv2.circle(img, tuple(int(v) for v in p), 3, (0, 255, 0), -1)
            if a.target:
                tb = cam.latest_by_name(a.target)
                if tb is not None and tb[1]:
                    T_C_T = T_inv(T_W_C) @ rb_to_T(tb)
                    t = T_C_T[:3, 3]
                    txt.append(f"{a.target} in cam:x={t[0]:+.3f} y={t[1]:+.3f} z={t[2]:+.3f} m")
            for j, t in enumerate(txt):
                cv2.putText(img, t, (10, 30 + 28 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("live", img)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    close()
    cv2.destroyAllWindows()


# --------------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["capture", "solve", "live"])
    p.add_argument("--target", default="", help="live: rigid body to express in camera frame (e.g. LEAP hand)")
    p.add_argument("--out", default="calib_data")
    p.add_argument("--body", required=True, help="Motive rigid-body name of the camera")
    p.add_argument("--camera", choices=["webcam", "realsense"], default="webcam")
    p.add_argument("--device", type=int, default=0, help="webcam index (/dev/videoN)")
    p.add_argument("--focus", type=int, default=-1, help="webcam fixed focus value (-1: leave as is)")
    # board (defaults = lab 3x3 board; measure with calipers)
    p.add_argument("--squares_x", type=int, default=3)
    p.add_argument("--squares_y", type=int, default=3)
    p.add_argument("--square_len", type=float, default=0.06, help="m")
    p.add_argument("--marker_len", type=float, default=0.05, help="m")
    p.add_argument("--dict", default="DICT_6X6_250")
    p.add_argument("--legacy", action="store_true", help="board made with OpenCV < 4.6 generator")
    p.add_argument("--min_corners", type=int, default=4)
    p.add_argument("--min_ippe_ratio", type=float, default=3.0, help="reject views whose flipped pose fits almost as well")
    # capture
    p.add_argument("--server", default="192.168.0.172")
    p.add_argument("--local", default=None, help="auto-detected if omitted")
    p.add_argument("--unicast", action="store_true")
    p.add_argument("--serial", default="")
    p.add_argument("--intrinsics", default="", help="npz from camera_calibration.py (required for webcam; realsense default: factory)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--hold", type=float, default=0.6, help="s of static averaging per sample")
    p.add_argument("--auto", type=float, default=2.0, help="capture: auto-capture interval s at a new still pose (0 = SPACE only)")
    p.add_argument("--min_markers", type=int, default=4, help="capture: min visible markers of the camera body")
    p.add_argument("--max_pos_std", type=float, default=0.3, help="mm")
    p.add_argument("--max_rot_std", type=float, default=0.05, help="deg")
    p.add_argument("--min_view_deg", type=float, default=10.0, help="reject a sample closer than this in rotation ...")
    p.add_argument("--min_view_mm", type=float, default=50.0, help="... AND closer than this in position to an earlier one")
    p.add_argument("--max_cam_jitter", type=float, default=6.0, help="mm, PnP spread in hold window (detection noise, not motion)")
    # solve
    p.add_argument("--recalib_intrinsics", action="store_true")
    p.add_argument("--board_z", type=float, default=None,
                   help="solve: fix board-origin height in mocap world (m), e.g. 0.0 when the board lies on the floor")
    p.add_argument("--outlier_px", type=float, default=2.0)
    p.add_argument("--assumed_board", default="", help="txt with 4x4 T_W_B you intended (e.g. origin placement)")
    a = p.parse_args()
    {"capture": capture, "solve": solve, "live": live}[a.mode](a)


if __name__ == "__main__":
    main()
