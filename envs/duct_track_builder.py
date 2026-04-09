"""Build a dual-pipe duct track from centerline data.

Two cylindrical pipes run parallel along both sides of the centerline,
sitting on the ground. Each pipe has ring-shaped ribs at regular intervals.

  [LEFT PIPE with ribs]   centerline   [RIGHT PIPE with ribs]

Usage:
    from envs.duct_track_builder import build_duct_mesh, spawn_duct_track
    spawn_duct_track("/World/envs/env_0/Track", track_name="Austin",
                     pipe_radius=0.05, pipe_offset=0.4, rib_spacing=0.5)
"""

import numpy as np
import os

TRACKS_DIR = "/home/js/End2Race/f1tenth_racetracks"


def load_centerline(track_name: str) -> np.ndarray:
    csv_path = os.path.join(TRACKS_DIR, track_name, f"{track_name}_centerline.csv")
    return np.loadtxt(csv_path, delimiter=",", comments="#")


def compute_frenet_frames(center: np.ndarray) -> tuple:
    """Compute tangent, normal, binormal along the centerline path."""
    n = len(center)
    center3d = np.zeros((n, 3), dtype=np.float32)
    center3d[:, :2] = center

    tangents = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        fwd = center3d[(i + 1) % n] - center3d[(i - 1) % n]
        fwd[2] = 0
        norm = np.linalg.norm(fwd)
        tangents[i] = fwd / max(norm, 1e-8)

    binormals = np.zeros((n, 3), dtype=np.float32)
    binormals[:, 2] = 1.0

    normals = np.cross(binormals, tangents)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-8)

    return tangents, normals, binormals


def _build_pipe_mesh(centers_3d, normals, binormals, tangents,
                     pipe_center_offsets, pipe_radius, pipe_resolution):
    """Build a cylindrical pipe mesh along a path."""
    n_pts = len(centers_3d)
    angles = np.linspace(0, 2 * np.pi, pipe_resolution, endpoint=False)

    vertices = np.zeros((n_pts * pipe_resolution, 3), dtype=np.float32)

    for i in range(n_pts):
        pipe_c = centers_3d[i] + pipe_center_offsets[i]
        n_vec = normals[i]
        b_vec = binormals[i]

        base = i * pipe_resolution
        for j, angle in enumerate(angles):
            offset = n_vec * (pipe_radius * np.cos(angle)) + b_vec * (pipe_radius * np.sin(angle))
            vertices[base + j] = pipe_c + offset

    faces = []
    for i in range(n_pts):
        ni = (i + 1) % n_pts
        for j in range(pipe_resolution):
            nj = (j + 1) % pipe_resolution

            v0 = i * pipe_resolution + j
            v1 = i * pipe_resolution + nj
            v2 = ni * pipe_resolution + j
            v3 = ni * pipe_resolution + nj

            faces.append([v0, v1, v3])
            faces.append([v0, v3, v2])

    return vertices, np.array(faces, dtype=np.int32)


def _build_ring_rib(pipe_center, normal, binormal, tangent,
                    pipe_radius, rib_thickness, rib_height, rib_resolution):
    """Build a ring-shaped rib around a single pipe at a given position.

    The rib is a torus-like ring wrapping around the pipe.
    Outer radius = pipe_radius + rib_height, inner radius = pipe_radius.

    Args:
        pipe_center: (3,) center of the pipe at this location
        normal: (3,) left-pointing normal
        binormal: (3,) up direction
        tangent: (3,) forward direction along path
        pipe_radius: radius of the pipe
        rib_thickness: thickness of rib along the path direction
        rib_height: how far the rib sticks out from the pipe surface
        rib_resolution: number of segments around the ring

    Returns:
        vertices: (4 * rib_resolution, 3) - front/back x inner/outer
        faces: triangle indices
    """
    inner_r = pipe_radius
    outer_r = pipe_radius + rib_height
    half_t = tangent * (rib_thickness / 2)

    angles = np.linspace(0, 2 * np.pi, rib_resolution, endpoint=False)

    verts = []
    # 4 rings: front-inner, front-outer, back-inner, back-outer
    for t_offset in [-half_t, half_t]:  # back, front
        for r in [inner_r, outer_r]:    # inner, outer
            for angle in angles:
                pt = (pipe_center + t_offset
                      + normal * (r * np.cos(angle))
                      + binormal * (r * np.sin(angle)))
                verts.append(pt)

    verts = np.array(verts, dtype=np.float32)
    n_seg = rib_resolution

    # Indices layout:
    # back_inner:  0 .. n_seg-1
    # back_outer:  n_seg .. 2*n_seg-1
    # front_inner: 2*n_seg .. 3*n_seg-1
    # front_outer: 3*n_seg .. 4*n_seg-1
    bi, bo, fi, fo = 0, n_seg, 2 * n_seg, 3 * n_seg

    faces = []
    for k in range(n_seg):
        nk = (k + 1) % n_seg

        # Outer surface (front-outer to back-outer)
        faces.append([fo + k, fo + nk, bo + nk])
        faces.append([fo + k, bo + nk, bo + k])

        # Inner surface (back-inner to front-inner)
        faces.append([bi + k, bi + nk, fi + nk])
        faces.append([bi + k, fi + nk, fi + k])

        # Front face (front-inner to front-outer)
        faces.append([fi + k, fi + nk, fo + nk])
        faces.append([fi + k, fo + nk, fo + k])

        # Back face (back-outer to back-inner)
        faces.append([bo + k, bo + nk, bi + nk])
        faces.append([bo + k, bi + nk, bi + k])

    return verts, np.array(faces, dtype=np.int32)


def build_duct_mesh(
    track_name: str,
    pipe_radius: float = 0.05,
    pipe_offset: float = 0.4,
    pipe_resolution: int = 12,
    rib_spacing: float = 0.5,
    rib_thickness: float = 0.02,
    rib_height: float = 0.02,
    rib_resolution: int = 12,
) -> dict:
    """Build dual-pipe duct track mesh.

    Two cylindrical pipes sit on the ground on both sides of the centerline.
    Each pipe has ring-shaped ribs at regular intervals.

    Args:
        track_name: Name of the track (e.g., "Austin").
        pipe_radius: Radius of each pipe in meters.
        pipe_offset: Distance from centerline to each pipe center.
        pipe_resolution: Number of vertices around each pipe circle.
        rib_spacing: Distance between ribs along the path (0 = no ribs).
        rib_thickness: Thickness of each rib along the path direction.
        rib_height: How far ribs protrude outward from the pipe surface.
        rib_resolution: Number of segments around each rib ring.

    Returns:
        Dict with 'duct_vertices/faces', 'rib_vertices/faces', and metadata.
    """
    data = load_centerline(track_name)
    center = data[:, :2].astype(np.float32)
    n_pts = len(center)

    tangents, normals, binormals = compute_frenet_frames(center)

    # Centerline in 3D
    center3d = np.zeros((n_pts, 3), dtype=np.float32)
    center3d[:, :2] = center

    # Pipe centers: on ground, so pipe_center_z = pipe_radius (touching ground)
    left_offsets = normals * pipe_offset
    left_offsets[:, 2] = pipe_radius  # bottom of pipe touches z=0

    right_offsets = -normals * pipe_offset
    right_offsets[:, 2] = pipe_radius

    # Build left pipe
    left_verts, left_faces = _build_pipe_mesh(
        center3d, normals, binormals, tangents,
        left_offsets, pipe_radius, pipe_resolution)

    # Build right pipe
    right_verts, right_faces = _build_pipe_mesh(
        center3d, normals, binormals, tangents,
        right_offsets, pipe_radius, pipe_resolution)
    right_faces = right_faces + len(left_verts)

    duct_verts = np.vstack([left_verts, right_verts])
    duct_faces = np.vstack([left_faces, right_faces])

    # Build ring ribs on each pipe
    rib_verts_list = []
    rib_faces_list = []
    n_ribs = 0

    if rib_spacing > 0:
        diffs = np.diff(center, axis=0)
        seg_lengths = np.sqrt((diffs ** 2).sum(axis=1))
        cum_length = np.zeros(n_pts)
        cum_length[1:] = np.cumsum(seg_lengths)
        total_length = cum_length[-1]

        rib_positions = np.arange(0, total_length, rib_spacing)
        v_offset = len(duct_verts)

        for rib_dist in rib_positions:
            idx = np.searchsorted(cum_length, rib_dist) - 1
            idx = max(0, min(idx, n_pts - 2))

            t = (rib_dist - cum_length[idx]) / max(seg_lengths[idx], 1e-8)
            t = min(max(t, 0), 1)
            idx_next = min(idx + 1, n_pts - 1)

            # Interpolate
            c = center3d[idx] * (1 - t) + center3d[idx_next] * t
            n_vec = normals[idx] * (1 - t) + normals[idx_next] * t
            n_norm = np.linalg.norm(n_vec)
            if n_norm > 1e-8:
                n_vec = n_vec / n_norm
            b_vec = np.array([0, 0, 1], dtype=np.float32)
            t_vec = tangents[idx] * (1 - t) + tangents[idx_next] * t
            t_norm = np.linalg.norm(t_vec)
            if t_norm > 1e-8:
                t_vec = t_vec / t_norm

            # Left pipe center at this position
            left_c = c + n_vec * pipe_offset
            left_c[2] = pipe_radius

            # Right pipe center
            right_c = c - n_vec * pipe_offset
            right_c[2] = pipe_radius

            # Ring rib on left pipe
            rv, rf = _build_ring_rib(left_c, n_vec, b_vec, t_vec,
                                     pipe_radius, rib_thickness, rib_height, rib_resolution)
            rf = rf + v_offset
            v_offset += len(rv)
            rib_verts_list.append(rv)
            rib_faces_list.append(rf)

            # Ring rib on right pipe
            rv, rf = _build_ring_rib(right_c, n_vec, b_vec, t_vec,
                                     pipe_radius, rib_thickness, rib_height, rib_resolution)
            rf = rf + v_offset
            v_offset += len(rv)
            rib_verts_list.append(rv)
            rib_faces_list.append(rf)

            n_ribs += 1

    if rib_verts_list:
        rib_verts = np.vstack(rib_verts_list)
        rib_faces = np.vstack(rib_faces_list)
    else:
        rib_verts = np.zeros((0, 3), dtype=np.float32)
        rib_faces = np.zeros((0, 3), dtype=np.int32)

    # Combined
    if len(rib_verts) > 0:
        all_verts = np.vstack([duct_verts, rib_verts])
        all_faces = np.vstack([duct_faces, rib_faces])
    else:
        all_verts = duct_verts
        all_faces = duct_faces

    diffs = np.diff(center, axis=0)
    track_length = np.sqrt((diffs ** 2).sum(axis=1)).sum()

    return {
        "vertices": all_verts,
        "faces": all_faces,
        "duct_vertices": duct_verts,
        "duct_faces": duct_faces,
        "rib_vertices": rib_verts,
        "rib_faces": rib_faces,
        "n_points": n_pts,
        "track_length": track_length,
        "center": center,
        "pipe_radius": pipe_radius,
        "pipe_offset": pipe_offset,
        "n_ribs": n_ribs,
    }


def spawn_duct_track(
    prim_path: str,
    track_name: str = "Austin",
    pipe_radius: float = 0.05,
    pipe_offset: float = 0.4,
    pipe_resolution: int = 12,
    rib_spacing: float = 0.5,
    rib_thickness: float = 0.02,
    rib_height: float = 0.02,
    rib_resolution: int = 12,
    duct_color=(1.0, 0.5, 0.0),
    rib_color=(0.05, 0.05, 0.05),
):
    """Spawn a dual-pipe duct track in Isaac Sim with separate colors."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Gf, Vt, Sdf
    import omni.usd

    mesh_data = build_duct_mesh(
        track_name, pipe_radius=pipe_radius, pipe_offset=pipe_offset,
        pipe_resolution=pipe_resolution, rib_spacing=rib_spacing,
        rib_thickness=rib_thickness, rib_height=rib_height,
        rib_resolution=rib_resolution,
    )

    stage = omni.usd.get_context().get_stage()
    UsdGeom.Xform.Define(stage, prim_path)

    def _create_mesh(path, verts, faces_arr, color):
        mesh = UsdGeom.Mesh.Define(stage, path)
        points = [Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in verts]
        mesh.GetPointsAttr().Set(Vt.Vec3fArray(points))
        face_counts = [3] * len(faces_arr)
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(face_counts))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(faces_arr.flatten().tolist()))
        mesh.GetDoubleSidedAttr().Set(True)

        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        mc = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
        mc.GetApproximationAttr().Set("none")

        mat_path = path + "_Mat"
        mat = UsdShade.Material.Define(stage, mat_path)
        sh = UsdShade.Shader.Define(stage, mat_path + "/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(float(color[0]), float(color[1]), float(color[2])))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        return mesh

    # Duct pipes (orange) - faces indexed from 0
    _create_mesh(f"{prim_path}/duct", mesh_data["duct_vertices"],
                 mesh_data["duct_faces"], duct_color)

    # Rib rings (black) - re-index faces to local
    rib_verts = mesh_data["rib_vertices"]
    rib_faces_raw = mesh_data["rib_faces"]
    if len(rib_verts) > 0:
        rib_faces_local = rib_faces_raw - len(mesh_data["duct_vertices"])
        _create_mesh(f"{prim_path}/ribs", rib_verts, rib_faces_local, rib_color)

    return mesh_data


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", default="Austin")
    parser.add_argument("--pipe-radius", type=float, default=0.05)
    parser.add_argument("--pipe-offset", type=float, default=0.4)
    parser.add_argument("--rib-spacing", type=float, default=0.5)
    args = parser.parse_args()

    mesh = build_duct_mesh(args.track, pipe_radius=args.pipe_radius,
                           pipe_offset=args.pipe_offset, rib_spacing=args.rib_spacing)
    print(f"Duct Track: {args.track}")
    print(f"  Pipe: r={args.pipe_radius}m, offset={args.pipe_offset}m (on ground)")
    print(f"  Duct: {len(mesh['duct_vertices'])} verts, {len(mesh['duct_faces'])} faces")
    print(f"  Ribs: {mesh['n_ribs']} x2 rings, {len(mesh['rib_vertices'])} verts")
    print(f"  Total: {len(mesh['vertices'])} verts, {len(mesh['faces'])} faces")
    print(f"  Track length: {mesh['track_length']:.1f}m")
