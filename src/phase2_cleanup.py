import open3d as o3d
import numpy as np
import os


class MeshCleaner:

    def __init__(self, mesh_path: str):
        self.mesh_path = mesh_path
        self.mesh = o3d.io.read_triangle_mesh(mesh_path)

        if self.mesh.is_empty():
            raise ValueError(
                f"Failed to load mesh or file is empty: {mesh_path}"
            )

    def clean_mesh(
        self, min_cluster_size_ratio: float = 0.01
    ) -> o3d.geometry.TriangleMesh:
        """Applies a full cleanup pipeline to fix geometry issues and remove noise."""
        print(f"\n🧹 Starting cleanup for: {self.mesh_path}")
        initial_verts = len(self.mesh.vertices)
        initial_faces = len(self.mesh.triangles)

        # 1. Remove duplicated and unreferenced vertices
        self.mesh.remove_duplicated_vertices()
        self.mesh.remove_unreferenced_vertices()

        # 2. Remove degenerate triangles
        self.mesh.remove_degenerate_triangles()

        # 3. Remove non-manifold elements
        self.mesh.remove_non_manifold_edges()
        self.mesh.remove_duplicated_triangles()

        # 4. Prune floating artifact clusters (mesh islands)
        (
            triangle_clusters,
            cluster_n_triangles,
            _,
        ) = self.mesh.cluster_connected_triangles()
        cluster_n_triangles = np.asarray(cluster_n_triangles)

        if len(cluster_n_triangles) > 1:
            max_cluster_size = cluster_n_triangles.max()
            min_triangles = int(max_cluster_size * min_cluster_size_ratio)

            # Mask out triangles in clusters below the size threshold
            triangles_to_remove = [
                i
                for i, cluster_id in enumerate(triangle_clusters)
                if cluster_n_triangles[cluster_id] < min_triangles
            ]
            self.mesh.remove_triangles_by_index(triangles_to_remove)
            self.mesh.remove_unreferenced_vertices()

        # 5. Recompute normals for clean lighting/rendering
        self.mesh.compute_vertex_normals()

        final_verts = len(self.mesh.vertices)
        final_faces = len(self.mesh.triangles)

        print(
            f"✅ Cleanup complete!\n"
            f"   Vertices: {initial_verts:,} ➡️ {final_verts:,}\n"
            f"   Faces:    {initial_faces:,} ➡️ {final_faces:,}\n"
        )

        return self.mesh

    def save_mesh(self, output_path: str):
        """Saves the processed mesh to disk."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        o3d.io.write_triangle_mesh(output_path, self.mesh)
        print(f"💾 Cleaned mesh saved to: {output_path}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        input_path = sys.argv[1]
        output_path = (
            sys.argv[2]
            if len(sys.argv) > 2
            else "data/meshes/cleaned_mesh.ply"
        )

        cleaner = MeshCleaner(input_path)
        cleaner.clean_mesh()
        cleaner.save_mesh(output_path)
    else:
        print(
            "Usage: python src/phase2_cleanup.py <input_mesh.ply> [output_mesh.ply]"
        )