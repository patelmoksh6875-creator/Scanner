import open3d as o3d
import sys
import os


class MeshVisualizer:

    def __init__(self):
        pass

    def visualize_single(self, mesh_path: str, window_name: str = "3D Mesh Visualizer"):
        """Renders a single mesh in an interactive window."""
        if not os.path.exists(mesh_path):
            raise FileNotFoundError(f"Mesh file not found: {mesh_path}")

        print(f"👁️ Opening visualizer for: {mesh_path}")
        mesh = o3d.io.read_triangle_mesh(mesh_path)
        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()

        # Create coordinate frame for scale reference
        coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.5, origin=[0, 0, 0]
        )

        o3d.visualization.draw_geometries(
            [mesh, coord_frame],
            window_name=window_name,
            width=1024,
            height=768,
            mesh_show_wireframe=True,
            mesh_show_back_face=True,
        )

    def visualize_comparison(self, raw_path: str, processed_path: str):
        """Displays side-by-side comparison of Raw vs Processed meshes."""
        if not os.path.exists(raw_path) or not os.path.exists(processed_path):
            raise FileNotFoundError("One or both input mesh files do not exist.")

        print(f"🔍 Comparing Raw ({raw_path}) vs Processed ({processed_path})")

        mesh_raw = o3d.io.read_triangle_mesh(raw_path)
        mesh_proc = o3d.io.read_triangle_mesh(processed_path)

        if not mesh_raw.has_vertex_normals():
            mesh_raw.compute_vertex_normals()
        if not mesh_proc.has_vertex_normals():
            mesh_proc.compute_vertex_normals()

        # Shift processed mesh along the X axis for side-by-side inspection
        bbox = mesh_raw.get_axis_aligned_bounding_box()
        x_shift = (bbox.get_extent()[0] * 1.5) if bbox.get_extent()[0] > 0 else 2.0
        mesh_proc.translate([x_shift, 0, 0])

        # Color-code for clarity: Raw = Red-tinted, Processed = Green-tinted
        mesh_raw.paint_uniform_color([0.85, 0.35, 0.35])
        mesh_proc.paint_uniform_color([0.35, 0.85, 0.45])

        coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.5, origin=[0, 0, 0]
        )

        print("🔴 Left: Raw Mesh | 🟢 Right: Processed Mesh")
        o3d.visualization.draw_geometries(
            [mesh_raw, mesh_proc, coord_frame],
            window_name="3D Pipeline: Before vs After Comparison",
            width=1280,
            height=720,
            mesh_show_wireframe=False,
        )


if __name__ == "__main__":
    viz = MeshVisualizer()

    if len(sys.argv) == 2:
        viz.visualize_single(sys.argv[1])
    elif len(sys.argv) >= 3:
        viz.visualize_comparison(sys.argv[1], sys.argv[2])
    else:
        print("Usage:")
        print("  Single Mesh:     python src/phase5_visualizer.py <mesh.ply>")
        print("  Compare Two:     python src/phase5_visualizer.py <raw.ply> <processed.ply>")