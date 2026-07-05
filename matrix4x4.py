
"""
Spatial AI Curriculum - Stage 1: Mathematical Foundations
Module 1.2: Matrix4x4 Implementation (from scratch, no NumPy)

This is the transformation engine. Every pixel you see in a game, AR app, or robot camera
passes through a 4x4 matrix pipeline.

Pipeline: Object Space -> World Space -> Camera Space -> Clip Space -> Screen Space
"""

import math
from typing import List, Tuple, Union, Optional
from vector3 import Vector3  # Import your Vector3 from Module 1.1

Number = Union[int, float]


class Matrix4x4:
    """
    4x4 Matrix for 3D transformations using homogeneous coordinates.

    Why 4x4? Because 3x3 can rotate and scale, but CANNOT translate.
    Homogeneous coordinates [x, y, z, 1] let us do translation as matrix multiplication.

    Layout (column-major conceptual, row-major storage):
    [ m00 m01 m02 m03 ]   [ R  T ]
    [ m10 m11 m12 m13 ] = [ 0  1 ]
    [ m20 m21 m22 m23 ]
    [ m30 m31 m32 m33 ]

    Where R = 3x3 rotation/scale, T = 3x1 translation
    """

    def __init__(self, data: Optional[List[List[Number]]] = None):
        """
        Initialize matrix. Default is identity matrix.

        Args:
            data: 4x4 nested list, or None for identity
        """
        if data is None:
            # Identity matrix
            self.m = [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]
            ]
        else:
            if len(data) != 4 or any(len(row) != 4 for row in data):
                raise ValueError("Matrix must be 4x4")
            self.m = [[float(val) for val in row] for row in data]

    # ==================== ACCESS ====================

    def __getitem__(self, indices: Tuple[int, int]) -> float:
        """matrix[row, col]"""
        row, col = indices
        return self.m[row][col]

    def __setitem__(self, indices: Tuple[int, int], value: Number):
        """matrix[row, col] = value"""
        row, col = indices
        self.m[row][col] = float(value)

    def __repr__(self) -> str:
        lines = []
        for row in self.m:
            lines.append("[" + "  ".join(f"{val:10.4f}" for val in row) + "]")
        return "\n".join(lines)

    def __eq__(self, other: 'Matrix4x4') -> bool:
        """Check equality with tolerance."""
        eps = 1e-5
        for i in range(4):
            for j in range(4):
                if abs(self.m[i][j] - other.m[i][j]) > eps:
                    return False
        return True

    # ==================== BASIC OPERATIONS ====================

    def __add__(self, other: 'Matrix4x4') -> 'Matrix4x4':
        """Matrix addition: element-wise."""
        result = Matrix4x4()
        for i in range(4):
            for j in range(4):
                result.m[i][j] = self.m[i][j] + other.m[i][j]
        return result

    def __sub__(self, other: 'Matrix4x4') -> 'Matrix4x4':
        """Matrix subtraction: element-wise."""
        result = Matrix4x4()
        for i in range(4):
            for j in range(4):
                result.m[i][j] = self.m[i][j] - other.m[i][j]
        return result

    def __mul__(self, other: Union['Matrix4x4', Number, Vector3]):
        """
        Matrix multiplication or scalar multiplication.

        Matrix * Matrix: compose transformations
        Matrix * Vector3: transform a point/direction
        Matrix * scalar: scale all elements
        """
        if isinstance(other, Matrix4x4):
            # Matrix multiplication: (A * B)[i,j] = sum_k A[i,k] * B[k,j]
            result = Matrix4x4()
            for i in range(4):
                for j in range(4):
                    total = 0.0
                    for k in range(4):
                        total += self.m[i][k] * other.m[k][j]
                    result.m[i][j] = total
            return result

        elif isinstance(other, (int, float)):
            result = Matrix4x4()
            for i in range(4):
                for j in range(4):
                    result.m[i][j] = self.m[i][j] * other
            return result

        elif isinstance(other, Vector3):
            # Transform a Vector3 (treat as point with w=1)
            x = other.x
            y = other.y
            z = other.z
            w = 1.0

            tx = self.m[0][0]*x + self.m[0][1]*y + self.m[0][2]*z + self.m[0][3]*w
            ty = self.m[1][0]*x + self.m[1][1]*y + self.m[1][2]*z + self.m[1][3]*w
            tz = self.m[2][0]*x + self.m[2][1]*y + self.m[2][2]*z + self.m[2][3]*w
            tw = self.m[3][0]*x + self.m[3][1]*y + self.m[3][2]*z + self.m[3][3]*w

            # Perspective divide (for projection matrices)
            if abs(tw) > 1e-10:
                return Vector3(tx/tw, ty/tw, tz/tw)
            return Vector3(tx, ty, tz)

        else:
            raise TypeError(f"Cannot multiply Matrix4x4 with {type(other)}")

    def __rmul__(self, scalar: Number) -> 'Matrix4x4':
        return self.__mul__(scalar)

    # ==================== TRANSPOSE ====================

    def transpose(self) -> 'Matrix4x4':
        """
        Transpose: swap rows and columns.

        For rotation matrices: transpose == inverse (because R^T * R = I)
        This is a key optimization in graphics.
        """
        result = Matrix4x4()
        for i in range(4):
            for j in range(4):
                result.m[i][j] = self.m[j][i]
        return result

    # ==================== DETERMINANT (3x3 helper) ====================

    @staticmethod
    def _det3(a, b, c, d, e, f, g, h, i) -> float:
        """Determinant of 3x3 matrix."""
        return a*(e*i - f*h) - b*(d*i - f*g) + c*(d*h - e*g)

    def determinant(self) -> float:
        """
        Determinant of 4x4 matrix.

        Applications:
        - Check if matrix is invertible (det != 0)
        - Volume scaling factor
        - Orientation preservation (det > 0 = preserves handedness)
        """
        m = self.m
        # Expand along first row
        det = (m[0][0] * Matrix4x4._det3(m[1][1], m[1][2], m[1][3],
                                         m[2][1], m[2][2], m[2][3],
                                         m[3][1], m[3][2], m[3][3])
             - m[0][1] * Matrix4x4._det3(m[1][0], m[1][2], m[1][3],
                                         m[2][0], m[2][2], m[2][3],
                                         m[3][0], m[3][2], m[3][3])
             + m[0][2] * Matrix4x4._det3(m[1][0], m[1][1], m[1][3],
                                         m[2][0], m[2][1], m[2][3],
                                         m[3][0], m[3][1], m[3][3])
             - m[0][3] * Matrix4x4._det3(m[1][0], m[1][1], m[1][2],
                                         m[2][0], m[2][1], m[2][2],
                                         m[3][0], m[3][1], m[3][2]))
        return det

    # ==================== INVERSE ====================

    def inverse(self) -> 'Matrix4x4':
        """
        Matrix inverse using Gaussian elimination.

        For transformation matrices, inverse "undoes" the transformation:
        - If M moves an object, M^-1 moves it back
        - If M is a camera matrix, M^-1 is the world-to-camera transform
        """
        # Augmented matrix [A | I]
        aug = [row[:] + [1.0 if i == j else 0.0 for j in range(4)] 
               for i, row in enumerate(self.m)]

        # Gaussian elimination with partial pivoting
        n = 4
        for col in range(n):
            # Find pivot
            max_row = col
            max_val = abs(aug[col][col])
            for row in range(col + 1, n):
                if abs(aug[row][col]) > max_val:
                    max_val = abs(aug[row][col])
                    max_row = row

            if max_val < 1e-10:
                raise ValueError("Matrix is singular (not invertible)")

            # Swap rows
            aug[col], aug[max_row] = aug[max_row], aug[col]

            # Scale pivot row
            pivot = aug[col][col]
            for j in range(2 * n):
                aug[col][j] /= pivot

            # Eliminate column
            for row in range(n):
                if row != col:
                    factor = aug[row][col]
                    for j in range(2 * n):
                        aug[row][j] -= factor * aug[col][j]

        # Extract inverse from augmented matrix
        inv_data = [[aug[i][j] for j in range(4, 8)] for i in range(4)]
        return Matrix4x4(inv_data)

    # ==================== STATIC FACTORY METHODS ====================
    # These are your bread and butter for building transformations

    @staticmethod
    def identity() -> 'Matrix4x4':
        return Matrix4x4()

    @staticmethod
    def translation(x: Number, y: Number, z: Number) -> 'Matrix4x4':
        """
        Translation matrix: moves points by (x, y, z).

        [ 1  0  0  x ]
        [ 0  1  0  y ]
        [ 0  0  1  z ]
        [ 0  0  0  1 ]
        """
        m = Matrix4x4()
        m.m[0][3] = float(x)
        m.m[1][3] = float(y)
        m.m[2][3] = float(z)
        return m

    @staticmethod
    def scale(sx: Number, sy: Number, sz: Number) -> 'Matrix4x4':
        """
        Scale matrix: stretches/shrinks along each axis.

        [ sx  0   0   0 ]
        [ 0   sy  0   0 ]
        [ 0   0   sz  0 ]
        [ 0   0   0   1 ]
        """
        m = Matrix4x4()
        m.m[0][0] = float(sx)
        m.m[1][1] = float(sy)
        m.m[2][2] = float(sz)
        return m

    @staticmethod
    def uniform_scale(s: Number) -> 'Matrix4x4':
        """Uniform scale (same in all directions)."""
        return Matrix4x4.scale(s, s, s)

    @staticmethod
    def rotation_x(angle_rad: Number) -> 'Matrix4x4':
        """
        Rotation around X-axis (pitch).

        [ 1   0        0       0 ]
        [ 0   cos(θ)  -sin(θ)  0 ]
        [ 0   sin(θ)   cos(θ)  0 ]
        [ 0   0        0       1 ]

        Right-hand rule: thumb points along +X, fingers curl +Y -> +Z
        """
        c = math.cos(angle_rad)
        s = math.sin(angle_rad)
        return Matrix4x4([
            [1,  0, 0, 0],
            [0,  c, -s, 0],
            [0,  s,  c, 0],
            [0,  0, 0, 1]
        ])

    @staticmethod
    def rotation_y(angle_rad: Number) -> 'Matrix4x4':
        """
        Rotation around Y-axis (yaw).

        [  cos(θ)  0   sin(θ)  0 ]
        [  0       1   0       0 ]
        [ -sin(θ)  0   cos(θ)  0 ]
        [  0       0   0       1 ]
        """
        c = math.cos(angle_rad)
        s = math.sin(angle_rad)
        return Matrix4x4([
            [c,  0, s, 0],
            [0,  1, 0, 0],
            [-s, 0, c, 0],
            [0,  0, 0, 1]
        ])

    @staticmethod
    def rotation_z(angle_rad: Number) -> 'Matrix4x4':
        """
        Rotation around Z-axis (roll).

        [ cos(θ)  -sin(θ)  0  0 ]
        [ sin(θ)   cos(θ)  0  0 ]
        [ 0        0       1  0 ]
        [ 0        0       0  1 ]
        """
        c = math.cos(angle_rad)
        s = math.sin(angle_rad)
        return Matrix4x4([
            [c, -s, 0, 0],
            [s,  c, 0, 0],
            [0,  0, 1, 0],
            [0,  0, 0, 1]
        ])

    @staticmethod
    def rotation_axis(axis: Vector3, angle_rad: Number) -> 'Matrix4x4':
        """
        Rotation around arbitrary axis (Rodrigues' rotation formula).

        This is how you rotate a camera, robot arm, or spaceship.
        """
        a = axis.normalize()
        c = math.cos(angle_rad)
        s = math.sin(angle_rad)
        t = 1 - c

        x, y, z = a.x, a.y, a.z

        return Matrix4x4([
            [t*x*x + c,    t*x*y - s*z,  t*x*z + s*y,  0],
            [t*x*y + s*z,  t*y*y + c,    t*y*z - s*x,  0],
            [t*x*z - s*y,  t*y*z + s*x,  t*z*z + c,    0],
            [0,            0,            0,            1]
        ])

    @staticmethod
    def look_at(eye: Vector3, target: Vector3, world_up: Vector3) -> 'Matrix4x4':
        """
        Camera/view matrix: positions camera at 'eye' looking at 'target'.

        This is THE most important matrix in 3D graphics and computer vision.
        Every frame rendered in a game, AR app, or robot camera uses this.

        Returns: world-to-camera transformation matrix.
        """
        # Forward = direction from eye to target (but camera looks down -Z)
        forward = (eye - target).normalize()

        # Right = perpendicular to forward and world up
        right = world_up.cross(forward).normalize()

        # True up = perpendicular to right and forward
        up = forward.cross(right)

        # Rotation matrix (camera axes as rows)
        # Translation = -R * eye (move eye to origin)
        return Matrix4x4([
            [right.x, right.y, right.z, -right.dot(eye)],
            [up.x,    up.y,    up.z,    -up.dot(eye)],
            [forward.x, forward.y, forward.z, -forward.dot(eye)],
            [0,       0,       0,       1]
        ])

    @staticmethod
    def perspective(fov_y_rad: Number, aspect: Number, near: Number, far: Number) -> 'Matrix4x4':
        """
        Perspective projection matrix.

        Converts 3D camera-space coordinates into 2D screen coordinates with depth.
        This is how 3D becomes 2D on your screen.

        Args:
            fov_y_rad: Vertical field of view in radians
            aspect: Width/Height ratio
            near: Near clipping plane distance
            far: Far clipping plane distance
        """
        f = 1.0 / math.tan(fov_y_rad / 2.0)
        nf = 1.0 / (near - far)

        return Matrix4x4([
            [f / aspect, 0, 0,                    0],
            [0,          f, 0,                    0],
            [0,          0, (far + near) * nf,    2 * far * near * nf],
            [0,          0, -1,                   0]
        ])

    @staticmethod
    def orthographic(left: Number, right: Number, bottom: Number, 
                     top: Number, near: Number, far: Number) -> 'Matrix4x4':
        """
        Orthographic projection (no perspective, parallel lines stay parallel).
        Used in CAD, architectural visualization, 2D games.
        """
        rl = 1.0 / (right - left)
        tb = 1.0 / (top - bottom)
        nf = 1.0 / (near - far)

        return Matrix4x4([
            [2 * rl, 0,      0,      -(right + left) * rl],
            [0,      2 * tb, 0,      -(top + bottom) * tb],
            [0,      0,      2 * nf, (far + near) * nf],
            [0,      0,      0,      1]
        ])

    # ==================== UTILITY ====================

    def get_translation(self) -> Vector3:
        """Extract translation component."""
        return Vector3(self.m[0][3], self.m[1][3], self.m[2][3])

    def set_translation(self, t: Vector3):
        """Set translation component."""
        self.m[0][3] = t.x
        self.m[1][3] = t.y
        self.m[2][3] = t.z

    def to_list(self) -> List[List[float]]:
        return [row[:] for row in self.m]


# ==================== TEST SUITE ====================

def run_tests():
    print("=" * 70)
    print("MATRIX4x4 TEST SUITE")
    print("=" * 70)

    # Test 1: Identity
    I = Matrix4x4.identity()
    print("\n1. Identity Matrix:")
    print(I)

    # Test 2: Translation
    T = Matrix4x4.translation(3, 4, 5)
    v = Vector3(1, 2, 3)
    v_translated = T * v
    print(f"\n2. Translation: (1,2,3) + (3,4,5) = {v_translated}")
    assert v_translated == Vector3(4, 6, 8), "Translation failed"

    # Test 3: Scale
    S = Matrix4x4.scale(2, 3, 4)
    v_scaled = S * v
    print(f"\n3. Scale: (1,2,3) * (2,3,4) = {v_scaled}")
    assert v_scaled == Vector3(2, 6, 12), "Scale failed"

    # Test 4: Rotation
    R = Matrix4x4.rotation_z(math.pi / 2)  # 90 degrees around Z
    v_rotated = R * Vector3(1, 0, 0)
    print(f"\n4. Rotation 90° around Z: (1,0,0) -> {v_rotated}")
    # Should be approximately (0, 1, 0)
    assert abs(v_rotated.x) < 1e-10 and abs(v_rotated.y - 1.0) < 1e-10

    # Test 5: Matrix multiplication (compose transforms)
    M = T * S  # First scale, then translate
    v_composed = M * v
    print(f"\n5. Compose (Scale then Translate): (1,2,3) -> {v_composed}")
    # Scale first: (2,6,12), then translate: (5,10,17)
    assert v_composed == Vector3(5, 10, 17), "Composition failed"

    # Test 6: Inverse
    T_inv = T.inverse()
    v_back = T_inv * v_translated
    print(f"\n6. Inverse: translate back {v_translated} -> {v_back}")
    assert v_back == v, "Inverse failed"

    # Test 7: Determinant
    det = S.determinant()
    print(f"\n7. Determinant of scale(2,3,4): {det}")
    assert abs(det - 24.0) < 1e-6, "Determinant failed"

    # Test 8: Transpose
    R_t = R.transpose()
    print(f"\n8. Rotation transpose (should be inverse for rotation matrix):")
    should_be_identity = R * R_t
    print(f"R * R^T ≈ I: {should_be_identity == Matrix4x4.identity()}")

    # Test 9: Look-At
    eye = Vector3(0, 0, 5)
    target = Vector3(0, 0, 0)
    up = Vector3(0, 1, 0)
    view = Matrix4x4.look_at(eye, target, up)
    print(f"\n9. Look-At Matrix (camera at z=5 looking at origin):")
    print(view)

    # Test 10: Perspective projection
    proj = Matrix4x4.perspective(math.pi / 4, 16/9, 0.1, 100.0)
    print(f"\n10. Perspective Projection Matrix:")
    print(proj)

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED!")
    print("=" * 70)


# ==================== SPATIAL AI APPLICATION EXAMPLES ====================

def example_object_to_screen():
    """
    Full pipeline: Object -> World -> Camera -> Clip -> Screen
    This is what happens EVERY FRAME in a 3D game or AR app.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE: Full 3D Pipeline (Object -> Screen)")
    print("=" * 70)

    # A vertex of a 3D object in its local space
    vertex_local = Vector3(1, 1, 0)
    print(f"1. Object Space:    {vertex_local}")

    # Step 1: Object -> World (place object in scene)
    # Object is at position (5, 0, 0), rotated 45° around Y, scaled by 2
    obj_transform = (Matrix4x4.translation(5, 0, 0) * 
                     Matrix4x4.rotation_y(math.pi / 4) * 
                     Matrix4x4.uniform_scale(2))
    vertex_world = obj_transform * vertex_local
    print(f"2. World Space:     {vertex_world}")

    # Step 2: World -> Camera
    camera_pos = Vector3(10, 5, 10)
    camera_target = Vector3(0, 0, 0)
    camera_up = Vector3(0, 1, 0)
    view = Matrix4x4.look_at(camera_pos, camera_target, camera_up)
    vertex_camera = view * vertex_world
    print(f"3. Camera Space:    {vertex_camera}")

    # Step 3: Camera -> Clip (perspective projection)
    projection = Matrix4x4.perspective(
        fov_y_rad=math.pi / 3,  # 60° FOV
        aspect=16/9,
        near=0.1,
        far=100.0
    )
    vertex_clip = projection * vertex_camera
    print(f"4. Clip Space:      {vertex_clip}")

    # Step 4: Clip -> Screen (viewport transform)
    # x_screen = (x_clip + 1) * 0.5 * width
    # y_screen = (1 - y_clip) * 0.5 * height (Y is flipped)
    screen_width, screen_height = 1920, 1080
    x_screen = (vertex_clip.x + 1) * 0.5 * screen_width
    y_screen = (1 - vertex_clip.y) * 0.5 * screen_height
    print(f"5. Screen Space:    ({x_screen:.1f}, {y_screen:.1f})")
    print(f"   (on a {screen_width}x{screen_height} display)")

    return vertex_clip


def example_robot_arm_transform():
    """
    Forward kinematics: calculate end effector position from joint angles.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE: Robot Arm Forward Kinematics")
    print("=" * 70)

    # Simple 2-joint arm
    # Base at origin, arm segment 1 length=2, arm segment 2 length=1.5
    # Joint 1 rotates around Y, Joint 2 rotates around Z (elbow)

    joint1_angle = math.pi / 6   # 30 degrees
    joint2_angle = math.pi / 4   # 45 degrees

    # Transform for joint 1 (base rotation + arm length)
    T1 = (Matrix4x4.rotation_y(joint1_angle) * 
          Matrix4x4.translation(2, 0, 0))

    # Transform for joint 2 (relative to joint 1)
    T2 = (Matrix4x4.rotation_z(joint2_angle) * 
          Matrix4x4.translation(1.5, 0, 0))

    # End effector position
    end_effector = (T1 * T2) * Vector3(0, 0, 0)
    print(f"Joint 1 angle: {math.degrees(joint1_angle):.1f}°")
    print(f"Joint 2 angle: {math.degrees(joint2_angle):.1f}°")
    print(f"End Effector Position: {end_effector}")

    return end_effector


def example_ar_anchor():
    """
    AR anchor: place a virtual object on a detected surface.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE: AR Anchor Placement")
    print("=" * 70)

    # Detected plane: horizontal surface at y=0, normal pointing up
    plane_normal = Vector3(0, 1, 0)
    plane_point = Vector3(2, 0, 3)  # User tapped here

    # Create a coordinate system on the plane
    # Y = plane normal (up)
    # X = arbitrary horizontal direction (e.g., world X projected onto plane)
    # Z = X × Y (completes right-handed system)
    world_x = Vector3(1, 0, 0)
    anchor_x = world_x.reject_from(plane_normal).normalize()
    anchor_z = anchor_x.cross(plane_normal).normalize()
    anchor_y = plane_normal.normalize()

    # Build transform matrix from axes
    anchor_transform = Matrix4x4([
        [anchor_x.x, anchor_y.x, anchor_z.x, plane_point.x],
        [anchor_x.y, anchor_y.y, anchor_z.y, plane_point.y],
        [anchor_x.z, anchor_y.z, anchor_z.z, plane_point.z],
        [0,          0,          0,          1]
    ])

    print(f"Detected plane at: {plane_point}")
    print(f"Anchor X axis: {anchor_x}")
    print(f"Anchor Y axis (up): {anchor_y}")
    print(f"Anchor Z axis: {anchor_z}")
    print(f"\nVirtual object placed. Its local (0,0,0) maps to world {plane_point}")

    # Place a cube corner at the anchor
    cube_corner = anchor_transform * Vector3(0.1, 0.1, 0.1)
    print(f"Cube corner (0.1, 0.1, 0.1) in world: {cube_corner}")

    return anchor_transform


def example_slam_pose_update():
    """
    SLAM: Update camera pose from motion (simplified).
    """
    print("\n" + "=" * 70)
    print("EXAMPLE: SLAM Pose Update")
    print("=" * 70)

    # Current camera pose (world-to-camera transform)
    current_pose = Matrix4x4.look_at(
        eye=Vector3(0, 1.6, 0),   # Eye level
        target=Vector3(0, 1.6, 1),  # Looking forward
        world_up=Vector3(0, 1, 0)
    )

    # Odometry: moved 0.1m forward and rotated 2° right
    delta_translation = Vector3(0, 0, 0.1)
    delta_rotation = Matrix4x4.rotation_y(math.radians(-2))

    # Update pose: new_pose = delta * current_pose
    # (In real SLAM, this comes from visual odometry + optimization)
    delta_transform = Matrix4x4.translation(
        delta_translation.x, delta_translation.y, delta_translation.z
    ) * delta_rotation

    new_pose = delta_transform * current_pose

    print("Current camera pose updated:")
    print(f"  Translation: {new_pose.get_translation()}")
    print("  (In real SLAM, this would be refined via bundle adjustment)")

    return new_pose


if __name__ == "__main__":
    run_tests()
    example_object_to_screen()
    example_robot_arm_transform()
    example_ar_anchor()
    example_slam_pose_update()
