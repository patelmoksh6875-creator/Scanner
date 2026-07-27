import open3d as o3d
import numpy as np
import os


class MeshReconstructor:

    def __init__(self, input_path: str):
        self.input_path = input_path
        self.pcd = None
        self.mesh = None

        # Try loading as a PointCloud first
        pcd_attempt = o3d.io.read_point_cloud(input_path)
        if len(pcd_attempt.points) > 0:
            self.pcd = pcd_attempt
        else:
            # Fallback to TriangleMesh if point cloud read is empty
            mesh_attempt = o3d.io.read_triangle_mesh(input_path)
            if not mesh_attempt.is_empty():
                self.mesh = mesh_attempt
            else:
                raise ValueError(f"Failed to load point cloud or mesh from: {input_path}")

    def reconstruct_watertight(
        self, depth: int = 8, density_quantile: float = 0.02
    ) -> o3d.geometry.TriangleMesh:
        """Reconstructs a smooth, watertight mesh using Poisson Surface Reconstruction."""
        print(
            f"\n🔄 Running Poisson Surface Reconstruction (Depth={depth})..."
        )

        # Build point cloud object with normals
        if self.pcd is None:
            self.pcd = o3d.geometry.PointCloud()
            self.pcd.points = self.mesh.vertices
            if self.mesh.has_vertex_normals():
                self.pcd.normals = self.mesh.vertex_normals

        # Estimate and orient normals if missing
        if not self.pcd.has_normals():
            self.pcd.estimate_normals()
            self.pcd.orient_normals_consistent_tangent_plane(k=15)

        # Poisson Surface Reconstruction
        poisson_mesh, densities = (
            o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                self.pcd, depth=depth
            )
        )

        # Crop low-density floating artifacts
        densities = np.asarray(densities)
        if len(densities) > 0:
            density_threshold = np.quantile(densities, density_quantile)
            vertices_to_remove = densities < density_threshold
            poisson_mesh.remove_vertices_by_mask(vertices_to_remove)

        self.mesh = poisson_mesh
        print("✅ Poisson Reconstruction Complete!")
        return self.mesh

    def normalize(self, target_scale: float = 1.0) -> o3d.geometry.TriangleMesh:
        """Centers the mesh at origin (0,0,0) and rescales to fit a bounding box."""
        if self.mesh is None:
            raise ValueError("No reconstructed mesh available to normalize.")

        print("📏 Normalizing mesh position and scale...")

        # Center at origin
        center = self.mesh.get_center()
        self.mesh.translate(-center)

        # Rescale uniformly
        bounding_box = self.mesh.get_axis_aligned_bounding_box()
        max_extent = np.max(bounding_box.get_extent())

        if max_extent > 0:
            scale_factor = target_scale / max_extent
            self.mesh.scale(scale_factor, center=(0, 0, 0))

        print(
            f"✅ Normalization Complete! Max dimension centered and scaled to {target_scale:.2f}"
        )
        return self.mesh

    def save_mesh(self, output_path: str):
        """Saves the reconstructed mesh."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        o3d.io.write_triangle_mesh(output_path, self.mesh)
        print(f"💾 Processed mesh saved to: {output_path}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        input_file = sys.argv[1]
        output_file = (
            sys.argv[2]
            if len(sys.argv) > 2
            else "data/meshes/reconstructed_mesh.ply"
        )

        reconstructor = MeshReconstructor(input_file)
        reconstructor.reconstruct_watertight(depth=8)
        reconstructor.normalize(target_scale=1.0)
        reconstructor.save_mesh(output_file)
    else:
        print(
            "Usage: python src/phase3_reconstruction.py <input.ply> [output.ply]"
        )