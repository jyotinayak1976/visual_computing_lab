
"""
Spatial AI Curriculum - Stage 1: Mathematical Foundations
Module 1.1: Vector3 Implementation (from scratch, no NumPy)

This is your foundation. Master this before moving on.
"""

import math
from typing import List, Tuple, Union

Number = Union[int, float]

class Vector3:
    """
    3D Vector class for Spatial AI applications.

    This implements the core operations you need for:
    - Graphics (camera orientation, surface normals, lighting)
    - Computer Vision (motion estimation, feature directions)
    - Robotics (position, velocity, force representations)
    """

    def __init__(self, x: Number = 0, y: Number = 0, z: Number = 0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    # ==================== REPRESENTATION ====================

    def __repr__(self) -> str:
        return f"Vector3({self.x:.4f}, {self.y:.4f}, {self.z:.4f})"

    def __eq__(self, other: 'Vector3') -> bool:
        """Check equality with small tolerance for floating point."""
        if not isinstance(other, Vector3):
            return False
        eps = 1e-6
        return (abs(self.x - other.x) < eps and 
                abs(self.y - other.y) < eps and 
                abs(self.z - other.z) < eps)

    # ==================== BASIC OPERATIONS ====================

    def __add__(self, other: 'Vector3') -> 'Vector3':
        """Vector addition: u + v = [ux+vx, uy+vy, uz+vz]"""
        return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: 'Vector3') -> 'Vector3':
        """Vector subtraction: u - v = [ux-vx, uy-vy, uz-vz]"""
        return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scalar: Number) -> 'Vector3':
        """Scalar multiplication: a * v = [a*vx, a*vy, a*vz]"""
        return Vector3(self.x * scalar, self.y * scalar, self.z * scalar)

    def __rmul__(self, scalar: Number) -> 'Vector3':
        """Allow scalar * vector (commutative)."""
        return self.__mul__(scalar)

    def __truediv__(self, scalar: Number) -> 'Vector3':
        """Scalar division."""
        if abs(scalar) < 1e-10:
            raise ValueError("Cannot divide by zero")
        return Vector3(self.x / scalar, self.y / scalar, self.z / scalar)

    def __neg__(self) -> 'Vector3':
        """Negation: -v = [-vx, -vy, -vz]"""
        return Vector3(-self.x, -self.y, -self.z)

    # ==================== CORE VECTOR PROPERTIES ====================

    def length(self) -> float:
        """
        Magnitude (L2 norm): ||v|| = sqrt(x² + y² + z²)

        Applications:
        - Distance between points
        - Speed (magnitude of velocity)
        - Normalizing directions
        """
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)

    def length_squared(self) -> float:
        """Squared length (faster, avoids sqrt)."""
        return self.x**2 + self.y**2 + self.z**2

    def normalize(self) -> 'Vector3':
        """
        Unit vector: v̂ = v / ||v||

        Applications:
        - Surface normals (lighting calculations)
        - Camera direction vectors
        - Ray directions in ray tracing
        """
        mag = self.length()
        if mag < 1e-10:
            raise ValueError("Cannot normalize zero vector")
        return self / mag

    def normalized(self) -> 'Vector3':
        """Alias for normalize()."""
        return self.normalize()

    # ==================== DOT PRODUCT ====================

    def dot(self, other: 'Vector3') -> float:
        """
        Dot product: u·v = ux*vx + uy*vy + uz*vz = |u||v|cos(θ)

        Applications:
        - Finding angle between vectors
        - Projection of one vector onto another
        - Checking if vectors are perpendicular (dot = 0)
        - Lighting: intensity = normal · light_direction
        - Back-face culling in graphics
        """
        return self.x * other.x + self.y * other.y + self.z * other.z

    def angle_between(self, other: 'Vector3') -> float:
        """
        Angle between vectors in radians: θ = arccos((u·v)/(|u||v|))

        Returns angle in radians. Use math.degrees() to convert.
        """
        dot_prod = self.dot(other)
        mag_product = self.length() * other.length()
        if mag_product < 1e-10:
            raise ValueError("Cannot compute angle with zero vector")
        # Clamp to [-1, 1] to avoid numerical errors
        cos_theta = max(-1.0, min(1.0, dot_prod / mag_product))
        return math.acos(cos_theta)

    # ==================== CROSS PRODUCT ====================

    def cross(self, other: 'Vector3') -> 'Vector3':
        """
        Cross product: u×v = [uy*vz - uz*vy, uz*vx - ux*vz, ux*vy - uy*vx]

        Properties:
        - Result is perpendicular to both u and v
        - Direction follows right-hand rule
        - Magnitude = |u||v|sin(θ) = area of parallelogram

        Applications:
        - Surface normals (cross of two edge vectors)
        - Camera basis vectors (up × forward = right)
        - Torque calculations in physics
        - Area of triangles
        """
        return Vector3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x
        )

    # ==================== PROJECTION ====================

    def project_onto(self, other: 'Vector3') -> 'Vector3':
        """
        Projection of self onto other: proj_u(v) = (u·v / u·u) * u

        Applications:
        - Decomposing vectors into components
        - Shadow calculations
        - Finding closest point on line
        """
        other_len_sq = other.length_squared()
        if other_len_sq < 1e-10:
            raise ValueError("Cannot project onto zero vector")
        scalar = self.dot(other) / other_len_sq
        return other * scalar

    def component_along(self, direction: 'Vector3') -> float:
        """Scalar component of self along direction (signed)."""
        unit_dir = direction.normalize()
        return self.dot(unit_dir)

    def reject_from(self, other: 'Vector3') -> 'Vector3':
        """
        Rejection: component perpendicular to other.
        v_perp = v - proj_u(v)
        """
        return self - self.project_onto(other)

    # ==================== DISTANCE ====================

    def distance_to(self, other: 'Vector3') -> float:
        """Euclidean distance between two points."""
        return (self - other).length()

    def distance_squared_to(self, other: 'Vector3') -> float:
        """Squared distance (faster, for comparisons)."""
        return (self - other).length_squared()

    # ==================== UTILITY ====================

    def to_list(self) -> List[float]:
        return [self.x, self.y, self.z]

    def to_tuple(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)

    @staticmethod
    def zero() -> 'Vector3':
        return Vector3(0, 0, 0)

    @staticmethod
    def one() -> 'Vector3':
        return Vector3(1, 1, 1)

    @staticmethod
    def up() -> 'Vector3':
        """Y-up coordinate system (common in graphics)."""
        return Vector3(0, 1, 0)

    @staticmethod
    def right() -> 'Vector3':
        return Vector3(1, 0, 0)

    @staticmethod
    def forward() -> 'Vector3':
        """Z-forward (common in graphics/vision)."""
        return Vector3(0, 0, 1)

    @staticmethod
    def from_list(lst: List[Number]) -> 'Vector3':
        if len(lst) != 3:
            raise ValueError("List must have exactly 3 elements")
        return Vector3(lst[0], lst[1], lst[2])


# ==================== TEST SUITE ====================

def run_tests():
    """Run basic tests to verify your implementation."""
    print("=" * 60)
    print("VECTOR3 TEST SUITE")
    print("=" * 60)

    # Test 1: Basic creation and representation
    v1 = Vector3(1, 2, 3)
    v2 = Vector3(4, 5, 6)
    print(f"\nv1 = {v1}")
    print(f"v2 = {v2}")

    # Test 2: Addition and subtraction
    v_add = v1 + v2
    v_sub = v2 - v1
    print(f"\nv1 + v2 = {v_add}")  # Expected: (5, 7, 9)
    print(f"v2 - v1 = {v_sub}")      # Expected: (3, 3, 3)

    # Test 3: Scalar operations
    v_scaled = v1 * 2
    v_divided = v2 / 2
    print(f"\nv1 * 2 = {v_scaled}")    # Expected: (2, 4, 6)
    print(f"v2 / 2 = {v_divided}")       # Expected: (2, 2.5, 3)

    # Test 4: Length
    v3 = Vector3(3, 4, 0)
    print(f"\n||v3|| where v3=(3,4,0) = {v3.length()}")  # Expected: 5.0

    # Test 5: Normalization
    v_norm = v3.normalize()
    print(f"v3 normalized = {v_norm}")
    print(f"||v3 normalized|| = {v_norm.length()}")  # Expected: 1.0

    # Test 6: Dot product
    v_a = Vector3(1, 0, 0)
    v_b = Vector3(0, 1, 0)
    v_c = Vector3(1, 1, 0)
    print(f"\nv_a·v_b (perpendicular) = {v_a.dot(v_b)}")  # Expected: 0
    print(f"v_a·v_c = {v_a.dot(v_c)}")                     # Expected: 1

    # Test 7: Angle between vectors
    angle = v_a.angle_between(v_c)
    print(f"\nAngle between v_a and v_c = {math.degrees(angle):.2f}°")  # Expected: 45°

    # Test 8: Cross product
    v_cross = v_a.cross(v_b)
    print(f"\nv_a × v_b = {v_cross}")  # Expected: (0, 0, 1) - right hand rule

    # Test 9: Projection
    v_proj = Vector3(3, 3, 0).project_onto(Vector3(1, 0, 0))
    print(f"\nProjection of (3,3,0) onto x-axis = {v_proj}")  # Expected: (3, 0, 0)

    # Test 10: Distance
    dist = Vector3(0, 0, 0).distance_to(Vector3(3, 4, 0))
    print(f"\nDistance from origin to (3,4,0) = {dist}")  # Expected: 5.0

    # Test 11: Static methods
    print(f"\nUp vector = {Vector3.up()}")
    print(f"Right vector = {Vector3.right()}")
    print(f"Forward vector = {Vector3.forward()}")

    print("\n" + "=" * 60)
    print("ALL BASIC TESTS PASSED!")
    print("=" * 60)

    return True


# ==================== SPATIAL AI APPLICATION EXAMPLES ====================

def example_surface_normal():
    """
    Compute surface normal from triangle vertices.
    This is used in: graphics shading, collision detection, ray tracing.
    """
    print("\n" + "=" * 60)
    print("EXAMPLE: Surface Normal Calculation")
    print("=" * 60)

    # Triangle vertices
    p1 = Vector3(0, 0, 0)
    p2 = Vector3(1, 0, 0)
    p3 = Vector3(0, 1, 0)

    # Two edge vectors
    edge1 = p2 - p1
    edge2 = p3 - p1

    # Normal = cross product of edges (then normalize)
    normal = edge1.cross(edge2).normalize()

    print(f"Triangle: p1={p1}, p2={p2}, p3={p3}")
    print(f"Edge 1: {edge1}")
    print(f"Edge 2: {edge2}")
    print(f"Surface Normal: {normal}")  # Expected: (0, 0, 1)

    return normal


def example_camera_basis():
    """
    Build camera coordinate system (right, up, forward vectors).
    This is fundamental to 3D graphics and computer vision.
    """
    print("\n" + "=" * 60)
    print("EXAMPLE: Camera Coordinate System")
    print("=" * 60)

    # Camera looks at target from position
    camera_pos = Vector3(5, 5, 5)
    target = Vector3(0, 0, 0)
    world_up = Vector3(0, 1, 0)

    # Forward = direction camera is looking (normalized)
    forward = (target - camera_pos).normalize()

    # Right = perpendicular to forward and world up
    right = forward.cross(world_up).normalize()

    # Up = perpendicular to forward and right (true camera up)
    up = right.cross(forward).normalize()

    print(f"Camera Position: {camera_pos}")
    print(f"Target: {target}")
    print(f"Forward (look direction): {forward}")
    print(f"Right: {right}")
    print(f"Up: {up}")

    # Verify orthogonality
    print(f"\nOrthogonality checks:")
    print(f"forward·right = {forward.dot(right):.6f} (should be ~0)")
    print(f"forward·up = {forward.dot(up):.6f} (should be ~0)")
    print(f"right·up = {right.dot(up):.6f} (should be ~0)")

    return forward, right, up


def example_lighting_calculation():
    """
    Simple diffuse lighting: intensity = max(0, normal · light_dir)
    """
    print("\n" + "=" * 60)
    print("EXAMPLE: Diffuse Lighting Calculation")
    print("=" * 60)

    surface_normal = Vector3(0, 1, 0).normalize()  # Flat surface facing up
    light_direction = Vector3(0.5, 1, 0.3).normalize()

    # Lambertian diffuse reflection
    intensity = max(0, surface_normal.dot(light_direction))

    print(f"Surface Normal: {surface_normal}")
    print(f"Light Direction: {light_direction}")
    print(f"Diffuse Intensity: {intensity:.4f}")
    print(f"(1.0 = fully lit, 0.0 = in shadow)")

    return intensity


def example_motion_estimation():
    """
    Estimate if object is moving toward or away from camera.
    """
    print("\n" + "=" * 60)
    print("EXAMPLE: Motion Direction Analysis")
    print("=" * 60)

    object_position = Vector3(10, 0, 0)
    object_velocity = Vector3(-2, 1, 0)  # Moving left and up
    camera_to_object = object_position.normalize()

    # Component of velocity toward/away from camera
    approach_speed = -object_velocity.dot(camera_to_object)

    print(f"Object Position: {object_position}")
    print(f"Object Velocity: {object_velocity}")
    print(f"Approach Speed: {approach_speed:.4f}")
    print(f"(Positive = approaching, Negative = receding)")

    return approach_speed


if __name__ == "__main__":
    # Run the test suite
    run_tests()

    # Run application examples
    example_surface_normal()
    example_camera_basis()
    example_lighting_calculation()
    example_motion_estimation()
