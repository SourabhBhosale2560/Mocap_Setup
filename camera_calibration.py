#!/usr/bin/env python3
import cv2
import numpy as np
import glob
import os
import argparse


def draw_debug_info(img, pattern_size, corners, refined_corners, success):
    debug_img = img.copy()

    if success:
        # Draw initial detected corners (blue)
        for i, pt in enumerate(corners):
            x, y = pt.ravel()
            cv2.circle(debug_img, (int(x), int(y)), 4, (255, 0, 0), -1)

        # Draw refined corners (green)
        for i, pt in enumerate(refined_corners):
            x, y = pt.ravel()
            cv2.circle(debug_img, (int(x), int(y)), 3, (0, 255, 0), -1)

            # Draw index number
            cv2.putText(debug_img, str(i),
                        (int(x) + 5, int(y) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 0, 255), 1)

        cv2.putText(debug_img, "DETECTED",
                    (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)
    else:
        cv2.putText(debug_img, "NOT DETECTED",
                    (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 2)

    return debug_img


def calibrate_camera(image_dir, pattern_size, square_size, visualize=False, ext="jpg"):

    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0],
                           0:pattern_size[1]].T.reshape(-1, 2)
    objp *= square_size

    objpoints = []
    imgpoints = []

    images = sorted(f for e in ext.split(",") for f in glob.glob(os.path.join(image_dir, f"*.{e}")))

    if len(images) == 0:
        raise RuntimeError("No images found!")

    print(f"Found {len(images)} images\n")

    for fname in images:
        print(f"Processing {fname}")

        img = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        ret, corners = cv2.findChessboardCorners(
            gray,
            pattern_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH +
            cv2.CALIB_CB_NORMALIZE_IMAGE +
            cv2.CALIB_CB_FAST_CHECK
        )

        if ret:
            print("  ✔ Chessboard detected")

            criteria = (cv2.TERM_CRITERIA_EPS +
                        cv2.TERM_CRITERIA_MAX_ITER,
                        30, 0.001)

            refined_corners = cv2.cornerSubPix(
                gray, corners,
                (11, 11), (-1, -1), criteria
            )

            objpoints.append(objp)
            imgpoints.append(refined_corners)

        else:
            print("  ✘ Chessboard NOT detected")
            refined_corners = None

        if visualize:
            debug_img = draw_debug_info(
                img, pattern_size,
                corners if ret else [],
                refined_corners if ret else [],
                ret
            )

            cv2.imshow("Debug View", debug_img)

            key = cv2.waitKey(0)

            # Press 'q' to quit early
            if key == ord('q'):
                break

    cv2.destroyAllWindows()

    print("\nRunning calibration...\n")

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, gray.shape[::-1], None, None
    )

    # Compute reprojection error
    mean_error = 0
    for i in range(len(objpoints)):
        imgpoints2, _ = cv2.projectPoints(
            objpoints[i], rvecs[i], tvecs[i], mtx, dist
        )
        error = cv2.norm(imgpoints[i].reshape(-1, 2),
                         imgpoints2.reshape(-1, 2),
                         cv2.NORM_L2) / len(imgpoints2)
        mean_error += error

    print("Calibration Done")
    print("\nCamera Matrix:\n", mtx)
    print("\nDistortion Coefficients:\n", dist)
    print("\nMean Reprojection Error:",
          mean_error / len(objpoints))
    print("RMS Reprojection Error (px):", ret, " (good: < 0.5)")
    print("Images used:", len(objpoints))

    return mtx, dist, gray.shape[::-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", default="captured_images")
    parser.add_argument("--cols", type=int, default=8, help="inner corners along width (lab board: 9 squares -> 8)")
    parser.add_argument("--rows", type=int, default=5, help="inner corners along height (lab board: 6 squares -> 5)")
    parser.add_argument("--square_size", type=float, required=True)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--ext", default="jpg,png", help="comma-separated extensions")
    parser.add_argument("--out", default="camera_intrinsics.npz")

    args = parser.parse_args()

    camera_matrix, dist_coeffs, image_size = calibrate_camera(
        args.image_dir,
        (args.cols, args.rows),
        args.square_size,
        args.visualize,
        args.ext
    )

    # image_size lets camera_marker_calib.py reject a resolution mismatch
    np.savez(args.out,
             camera_matrix=camera_matrix,
             dist_coeffs=dist_coeffs,
             image_size=np.array(image_size))

    print(f"\nSaved intrinsics to {args.out}")

