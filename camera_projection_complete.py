#!/usr/bin/env python3
"""
================================================================================
COMPLETE CAMERA PROJECTION PIPELINE
================================================================================
From Physical Lens Specifications → Pixel Focal Length → Intrinsic Matrix → 2D Image

This script demonstrates the full mathematical pipeline of pinhole camera
projection, combining physical optics with linear algebra.

Key Concepts Covered:
  1. Pixel pitch: bridging millimeters (physical) and pixels (digital)
  2. Focal length in pixels: the crucial value for the intrinsic matrix
  3. Camera Intrinsic Matrix K: the linear mapping from 3D to homogeneous 2D
  4. Perspective divide (/Z): the non-linear step that creates realistic depth
  5. Three equivalent projection methods (raw formula, matrix, vectorized)
  6. Edge cases: non-square pixels, skew, principal point offset, Z ≤ 0, distortion

Run this script directly:  python camera_projection_complete.py
================================================================================
"""

import numpy as np

# =============================================================================
# PART 1: PHYSICAL CAMERA SPECIFICATIONS → PIXEL FOCAL LENGTH
# =============================================================================

print("=" * 70)
print("PART 1: PHYSICAL CAMERA SPECIFICATIONS → PIXEL FOCAL LENGTH")
print("=" * 70)

# --- Physical Camera Parameters ---
f_mm = 50.0               # Lens focal length in millimeters (e.g., 50mm prime lens)
sensor_width_mm = 36.0    # Physical sensor width (Full-frame = 36mm)
sensor_height_mm = 24.0   # Physical sensor height (Full-frame = 24mm)
image_width_px = 6000     # Image resolution width in pixels
image_height_px = 4000    # Image resolution height in pixels

# --- Pixel Pitch: Physical size of one pixel ---
# This is crucial: it bridges the physical world (mm) with the digital world (pixels)
pixel_pitch_x = sensor_width_mm / image_width_px   # mm per pixel (horizontal)
pixel_pitch_y = sensor_height_mm / image_height_px # mm per pixel (vertical)

print(f"\n[Sensor Specs]")
print(f"  Sensor size: {sensor_width_mm}mm × {sensor_height_mm}mm")
print(f"  Resolution:  {image_width_px} × {image_height_px} pixels")
print(f"\n[Pixel Pitch]")
print(f"  px = {pixel_pitch_x:.6f} mm/pixel (horizontal)")
print(f"  py = {pixel_pitch_y:.6f} mm/pixel (vertical)")

# --- Focal Length in Pixels ---
# f_pixel = f_mm / pixel_pitch
# This is the KEY value that appears in the intrinsic matrix.
# It tells us: "How many pixels on the sensor does the light converge across?"
f_x = f_mm / pixel_pitch_x
f_y = f_mm / pixel_pitch_y

print(f"\n[Focal Length in Pixels]")
print(f"  fx = f_mm / px = {f_mm} / {pixel_pitch_x:.6f} = {f_x:.2f} pixels")
print(f"  fy = f_mm / py = {f_mm} / {pixel_pitch_y:.6f} = {f_y:.2f} pixels")
print(f"  (fx ≈ fy because pixels are square in this example)")

# --- Principal Point ---
# The principal point (cx, cy) is where the optical axis intersects the image plane.
# In theory, it's the exact center of the sensor. In practice, manufacturing 
# imperfections may shift it slightly, but we assume perfect center here.
cx = image_width_px / 2.0
cy = image_height_px / 2.0

print(f"\n[Principal Point]")
print(f"  cx = {cx:.1f} px (half of image width)")
print(f"  cy = {cy:.1f} px (half of image height)")
print(f"  This is the optical center — the point where the lens axis hits the sensor.")


# =============================================================================
# PART 2: CAMERA INTRINSIC MATRIX (K)
# =============================================================================

print("\n" + "=" * 70)
print("PART 2: CAMERA INTRINSIC MATRIX (K)")
print("=" * 70)

# The intrinsic matrix K maps 3D camera coordinates [X, Y, Z] to 2D pixel coords [u, v]
# 
#     | fx   0   cx |
# K = | 0   fy   cy |
#     | 0    0    1 |
#
# The '0' in the top-middle and middle-left means no skew (modern sensors are rectangular).
# The '1' in the bottom-right is for homogeneous coordinates.

K = np.array([
    [f_x,  0.0,  cx],
    [0.0,  f_y,  cy],
    [0.0,  0.0, 1.0]
])

print("\nK =")
print(K)
print(f"\nShape: {K.shape}  (3×3 matrix)")


# =============================================================================
# PART 3: 3D POINTS IN CAMERA COORDINATES
# =============================================================================

print("\n" + "=" * 70)
print("PART 3: 3D POINTS IN CAMERA COORDINATES")
print("=" * 70)

# These are points in the CAMERA's 3D coordinate system:
#   X → right, Y → down, Z → forward (into the scene, away from camera)
# All points here share X=1, Y=1 but vary in Z to demonstrate perspective scaling.

points_3d = np.array([
    [1, 1, 2],
    [1, 1, 4],
    [1, 1, 8],
    [1, 1, 16]
], dtype=float)

print("\n3D Points (Camera Coordinates):")
print("  Format: [X, Y, Z]  where Z is depth from camera")
for i, (X, Y, Z) in enumerate(points_3d, 1):
    print(f"  Point {i}: ({X}, {Y}, {Z})")


# =============================================================================
# PART 4: PERSPECTIVE PROJECTION — THREE METHODS COMPARED
# =============================================================================

print("\n" + "=" * 70)
print("PART 4: PERSPECTIVE PROJECTION — THREE METHODS COMPARED")
print("=" * 70)

# ---------------------------------------------------------------------------
# METHOD A: Raw Formula (the intuitive "similar triangles" approach)
# ---------------------------------------------------------------------------
# From basic optics: a 3D point (X, Y, Z) projects to:
#   x = fx * X / Z + cx
#   y = fy * Y / Z + cy
# 
# The division by Z is the "perspective divide." It makes distant objects 
# appear smaller — this is the fundamental reason 3D looks right on a 2D image.
# Without /Z, you'd get an orthographic (parallel) projection, like a blueprint.

print("\n--- Method A: Raw Formula (Similar Triangles) ---")
print(f"{'Point':>8} | {'X':>6} {'Y':>6} {'Z':>6} | {'u_raw':>10} {'v_raw':>10}")
print("-" * 55)

projected_raw = []
for i, (X, Y, Z) in enumerate(points_3d, 1):
    u = f_x * X / Z + cx
    v = f_y * Y / Z + cy
    projected_raw.append([u, v])
    print(f"  {i:>4}   | {X:>6.0f} {Y:>6.0f} {Z:>6.0f} | {u:>10.2f} {v:>10.2f}")

projected_raw = np.array(projected_raw)

# ---------------------------------------------------------------------------
# METHOD B: Matrix Multiplication with Explicit Perspective Divide
# ---------------------------------------------------------------------------
# In homogeneous coordinates, we multiply K · [X, Y, Z] to get [u·Z, v·Z, Z].
# Then we divide by the third component (Z) to get back to pixel coordinates.
#
#   [u·Z]   |fx  0  cx|   |X|
#   [v·Z] = |0  fy  cy| · |Y|
#   [ Z ]   |0   0   1|   |Z|
#
#   u = (u·Z) / Z,   v = (v·Z) / Z

print("\n--- Method B: Matrix K × [X,Y,Z] with Perspective Divide ---")
print(f"{'Point':>8} | {'u_hom':>10} {'v_hom':>10} {'w':>10} | {'u':>10} {'v':>10}")
print("-" * 65)

projected_matrix = []
for i, p in enumerate(points_3d, 1):
    p_hom = K @ p                    # Matrix multiply: gives [u*Z, v*Z, Z]
    u, v, w = p_hom
    u_proj = u / w                   # Perspective divide
    v_proj = v / w
    projected_matrix.append([u_proj, v_proj])
    print(f"  {i:>4}   | {u:>10.2f} {v:>10.2f} {w:>10.2f} | {u_proj:>10.2f} {v_proj:>10.2f}")

projected_matrix = np.array(projected_matrix)

# ---------------------------------------------------------------------------
# METHOD C: Fully Vectorized NumPy (the production way)
# ---------------------------------------------------------------------------
# For N points, we can do this in one shot without Python loops.
# Shape of points_3d: (N, 3). We transpose to (3, N), multiply K (3×3) · (3×N) → (3, N).

print("\n--- Method C: Fully Vectorized (NumPy, no loops) ---")

# K @ points_3d.T  → shape (3, N)
# Each column is [u*Z, v*Z, Z] for one point
homogeneous = K @ points_3d.T        # (3, N)

# Divide first two rows by the third row (broadcasting)
# The third row IS the Z depth of each point
projected_vec = homogeneous[:2, :] / homogeneous[2, :]
projected_vec = projected_vec.T      # Back to (N, 2)

print(f"{'Point':>8} | {'u_vec':>10} {'v_vec':>10}")
print("-" * 35)
for i, (u, v) in enumerate(projected_vec, 1):
    print(f"  {i:>4}   | {u:>10.2f} {v:>10.2f}")


# =============================================================================
# PART 5: VERIFICATION — ALL THREE METHODS MATCH?
# =============================================================================

print("\n" + "=" * 70)
print("PART 5: VERIFICATION — ALL THREE METHODS MATCH?")
print("=" * 70)

match_AB = np.allclose(projected_raw, projected_matrix)
match_BC = np.allclose(projected_matrix, projected_vec)
print(f"\nMethod A == Method B: {match_AB}")
print(f"Method B == Method C: {match_BC}")
print(f"All match: {match_AB and match_BC}")


# =============================================================================
# PART 6: THE DEEPER INTUITION — WHY DIVISION BY Z MATTERS
# =============================================================================

print("\n" + "=" * 70)
print("PART 6: THE DEEPER INTUITION — WHY DIVISION BY Z MATTERS")
print("=" * 70)

print("""
The projection formula is:        u = fx · X/Z + cx
                                  v = fy · Y/Z + cy

Notice that X and Y are divided by Z. This means:
  • If Z doubles (point moves twice as far away), 
    its image coordinates halve (it looks half as big).
  • This is exactly how your eye works: distant objects appear smaller.
  • In linear algebra terms, this is a NON-LINEAR operation (division by Z).
    That's why we can't write pure perspective projection as a single 3×3 
    matrix multiply without the extra division step.

The intrinsic matrix K is linear. The perspective divide (/Z) is what breaks 
linearity and creates the realistic 3D-to-2D effect.
""")

# Demonstrate the perspective scaling numerically
print("Numerical demonstration (same X,Y, varying Z):")
print(f"{'Z':>6} | {'u - cx':>10} (offset from center)")
print("-" * 32)
for X, Y, Z in points_3d:
    offset = f_x * X / Z
    print(f"{Z:>6.0f} | {offset:>10.2f} px")
print("\n→ As Z increases, the pixel offset shrinks. This is perspective.")


# =============================================================================
# PART 7: EDGE CASES & NUANCED DETAILS
# =============================================================================

print("\n" + "=" * 70)
print("PART 7: EDGE CASES & NUANCED DETAILS")
print("=" * 70)

print("""
1. NON-SQUARE PIXELS:
   If pixel_pitch_x ≠ pixel_pitch_y, then fx ≠ fy.
   This happens in some anamorphic or non-standard sensors.
   In our code: fx = 8333.33, fy = 8333.33 (square pixels).

2. SKEW (s parameter):
   Modern digital sensors have pixels arranged in a perfect grid, so skew = 0.
   The full intrinsic matrix with skew is:
       | fx  s  cx |
   K = | 0  fy  cy |
       | 0   0   1 |
   s is non-zero only for sensors where pixel rows aren't perpendicular 
   to columns (rare today, common in scanned film).

3. PRINCIPAL POINT OFFSET:
   cx, cy are ideally at the image center, but manufacturing tolerances 
   can shift them slightly. In camera calibration (e.g., OpenCV's 
   calibrateCamera), cx and cy are estimated from images, not assumed.

4. POINTS BEHIND THE CAMERA (Z ≤ 0):
   If Z = 0, division by zero occurs — the point is in the camera plane.
   If Z < 0, the point is behind the camera and would project to the 
   wrong side of the image. Real pipelines must clip Z > ε (small positive).

5. RADIAL DISTORTION:
   Real lenses bend light at the edges (barrel or pincushion distortion).
   The simple pinhole model (K matrix) ignores this. OpenCV models 
   distortion with extra coefficients (k1, k2, p1, p2, k3).

6. EXTRINSIC MATRIX [R|t]:
   Our points were already in camera coordinates. In reality, 3D points 
   are in world coordinates. You first transform them:
       P_camera = R · P_world + t
   Then apply K to project. The full pipeline is:
       [u]     1
       [v]  =  — · K · [R | t] · [X_world, Y_world, Z_world, 1]^T
       [1]     Z
""")

# Quick demo of Z <= 0 issue
print("\n--- Z ≤ 0 Warning Demo ---")
bad_points = np.array([[1, 1, 0.001], [1, 1, -2]])  # near zero and negative Z
for p in bad_points:
    Z = p[2]
    try:
        proj = K @ p
        u, v, w = proj
        if abs(w) < 1e-6:
            print(f"Z={Z}: Division by near-zero! w={w}")
        elif w < 0:
            print(f"Z={Z}: Behind camera! Raw proj=({u/w:.1f}, {v/w:.1f}) — meaningless")
        else:
            print(f"Z={Z}: OK → ({u/w:.1f}, {v/w:.1f})")
    except Exception as e:
        print(f"Z={Z}: Error — {e}")


print("\n" + "=" * 70)
print("COMPLETE SCRIPT FINISHED")
print("=" * 70)
