"""Build a racing track USD from centerline CSV data.

Generates a track with:
  - Flat ground surface (for driving)
  - Inner and outer walls (for LiDAR detection and collision)

The centerline CSV format: x_m, y_m, w_tr_right_m, w_tr_left_m

Usage inside Isaac Sim:
    from envs.track_builder import build_track_mesh, spawn_track
    spawn_track("/World/Track", track_name="Austin")

Or standalone to generate a mesh file:
    python envs/track_builder.py --track Austin --output track.obj
"""

import numpy as np
import os
from typing import Optional


# Track data directory
TRACKS_DIR = "/home/js/End2Race/f1tenth_racetracks"


def load_centerline(track_name: str) -> np.ndarray:
    """Load centerline CSV: columns are [x, y, w_right, w_left]."""
    csv_path = os.path.join(TRACKS_DIR, track_name, f"{track_name}_centerline.csv")
    return np.loadtxt(csv_path, delimiter=",", comments="#")


def compute_normals(points: np.ndarray) -> np.ndarray:
    """Compute outward-pointing normals for a 2D polyline.

    Args:
        points: (N, 2) array of [x, y] positions.

    Returns:
        (N, 2) array of unit normal vectors (pointing left of travel direction).
    """
    n = len(points)
    normals = np.zeros_like(points)

    for i in range(n):
        # Use forward difference, wrapping around for closed loop
        tangent = points[(i + 1) % n] - points[(i - 1) % n]
        # Normal: rotate tangent 90° counter-clockwise (left-pointing)
        normal = np.array([-tangent[1], tangent[0]])
        norm = np.linalg.norm(normal)
        if norm > 1e-8:
            normal /= norm
        normals[i] = normal

    return normals


def build_track_mesh(
    track_name: str,
    wall_height: float = 0.5,
    wall_thickness: float = 0.15,
    ground_z: float = 0.0,
) -> dict:
    """Build track mesh vertices and faces from centerline data.

    Creates:
      1. Ground surface (flat quad strip between inner and outer boundaries)
      2. Inner wall (vertical strip along inner boundary)
      3. Outer wall (vertical strip along outer boundary)

    Args:
        track_name: Name of the track (e.g., "Austin").
        wall_height: Height of track walls in meters. Defaults to 0.5m.
        ground_z: Z position of the ground surface. Defaults to 0.0.

    Returns:
        Dict with 'vertices' (N, 3) and 'faces' (M, 3) arrays.
    """
    data = load_centerline(track_name)
    center = data[:, :2]     # (N, 2)
    w_right = data[:, 2]     # right width
    w_left = data[:, 3]      # left width

    normals = compute_normals(center)
    n_pts = len(center)

    # Boundary points (2D)
    left_inner = center + normals * w_left[:, None]                          # inner left
    left_outer = center + normals * (w_left[:, None] + wall_thickness)       # outer left
    right_inner = center - normals * w_right[:, None]                        # inner right
    right_outer = center - normals * (w_right[:, None] + wall_thickness)     # outer right

    # For backward compat
    left_pts = left_inner
    right_pts = right_inner

    # === Build vertices ===
    # 8 layers × N points each:
    vertices = np.zeros((8 * n_pts, 3), dtype=np.float32)

    def fill(layer, pts_2d, z_val):
        off = layer * n_pts
        vertices[off:off + n_pts, 0] = pts_2d[:, 0]
        vertices[off:off + n_pts, 1] = pts_2d[:, 1]
        vertices[off:off + n_pts, 2] = z_val

    fill(0, left_inner, ground_z)                    # LI ground
    fill(1, right_inner, ground_z)                   # RI ground
    fill(2, left_inner, ground_z + wall_height)      # LI top
    fill(3, right_inner, ground_z + wall_height)     # RI top
    fill(4, left_outer, ground_z)                    # LO ground
    fill(5, right_outer, ground_z)                   # RO ground
    fill(6, left_outer, ground_z + wall_height)      # LO top
    fill(7, right_outer, ground_z + wall_height)     # RO top

    vertices = np.array(vertices, dtype=np.float32)

    # Layer offsets
    LI_G = 0          # left inner ground
    RI_G = n_pts       # right inner ground
    LI_T = 2 * n_pts   # left inner top
    RI_T = 3 * n_pts   # right inner top
    LO_G = 4 * n_pts   # left outer ground
    RO_G = 5 * n_pts   # right outer ground
    LO_T = 6 * n_pts   # left outer top
    RO_T = 7 * n_pts   # right outer top

    faces = []
    for i in range(n_pts):
        j = (i + 1) % n_pts

        # Track surface (ground between inner boundaries)
        faces.append([LI_G + i, LI_G + j, RI_G + i])
        faces.append([RI_G + i, LI_G + j, RI_G + j])

        # Left wall - inner face (visible from track)
        faces.append([LI_G + i, LI_G + j, LI_T + j])
        faces.append([LI_G + i, LI_T + j, LI_T + i])

        # Left wall - outer face
        faces.append([LO_G + j, LO_G + i, LO_T + i])
        faces.append([LO_G + j, LO_T + i, LO_T + j])

        # Left wall - top cap
        faces.append([LI_T + i, LI_T + j, LO_T + j])
        faces.append([LI_T + i, LO_T + j, LO_T + i])

        # Right wall - inner face (visible from track)
        faces.append([RI_G + j, RI_G + i, RI_T + i])
        faces.append([RI_G + j, RI_T + i, RI_T + j])

        # Right wall - outer face
        faces.append([RO_G + i, RO_G + j, RO_T + j])
        faces.append([RO_G + i, RO_T + j, RO_T + i])

        # Right wall - top cap
        faces.append([RI_T + j, RI_T + i, RO_T + i])
        faces.append([RI_T + j, RO_T + i, RO_T + j])

    faces = np.array(faces, dtype=np.int32)

    return {
        "vertices": vertices,
        "faces": faces,
        "n_points": n_pts,
        "track_length": np.sum(np.linalg.norm(np.diff(center, axis=0), axis=1)),
        "center": center,
        "left_boundary": left_pts,
        "right_boundary": right_pts,
    }


def save_obj(mesh_data: dict, output_path: str):
    """Save mesh as OBJ file."""
    verts = mesh_data["vertices"]
    faces = mesh_data["faces"]

    with open(output_path, "w") as f:
        f.write(f"# Track mesh: {len(verts)} vertices, {len(faces)} faces\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            # OBJ uses 1-based indexing
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def spawn_track(
    prim_path: str,
    track_name: str = "Austin",
    wall_height: float = 0.5,
):
    """Spawn track as a collision mesh in Isaac Sim.

    Must be called after SimulationApp is initialized.

    Args:
        prim_path: USD prim path (e.g., "/World/Track").
        track_name: Name of the track.
        wall_height: Height of walls in meters.
    """
    import torch
    from pxr import Usd, UsdGeom, UsdPhysics, Gf, Vt
    import omni.usd

    mesh_data = build_track_mesh(track_name, wall_height=wall_height)
    verts = mesh_data["vertices"]
    faces = mesh_data["faces"]

    stage = omni.usd.get_context().get_stage()

    # Create xform
    xform = UsdGeom.Xform.Define(stage, prim_path)

    # Create mesh
    mesh_path = f"{prim_path}/mesh"
    mesh = UsdGeom.Mesh.Define(stage, mesh_path)

    # Set mesh data
    points = [Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in verts]
    mesh.GetPointsAttr().Set(Vt.Vec3fArray(points))

    # Face vertex counts (all triangles)
    face_counts = [3] * len(faces)
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(face_counts))

    # Face vertex indices
    face_indices = faces.flatten().tolist()
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(face_indices))

    # Make it double-sided for visibility
    mesh.GetDoubleSidedAttr().Set(True)

    # Add collision
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
    mesh_collision.GetApproximationAttr().Set("none")  # exact triangle mesh collision

    # Set color (gray track surface)
    mesh.GetDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0.4, 0.4, 0.4)]))

    return mesh_data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build track mesh from centerline")
    parser.add_argument("--track", type=str, default="Austin")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--wall-height", type=float, default=0.5)
    args = parser.parse_args()

    mesh_data = build_track_mesh(args.track, wall_height=args.wall_height)

    print(f"Track: {args.track}")
    print(f"  Vertices: {len(mesh_data['vertices'])}")
    print(f"  Faces: {len(mesh_data['faces'])}")
    print(f"  Track length: {mesh_data['track_length']:.1f} m")
    print(f"  Wall height: {args.wall_height} m")

    if args.output:
        save_obj(mesh_data, args.output)
        print(f"  Saved to: {args.output}")
    else:
        out = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "assets", f"track_{args.track.lower()}.obj",
        )
        save_obj(mesh_data, out)
        print(f"  Saved to: {out}")
