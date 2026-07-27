import open3d as o3d
import numpy as np
from typing import Dict, Any


class MeshDiagnostics:
    def __init__(self, mesh_path: str):
        self.mesh_path = mesh_path
        self.mesh = o3d.io.read_triangle_mesh(mesh_path)

        if self.mesh.is_empty():
            raise ValueError(f"Failed to load mesh or file is empty: {mesh_path}")

        # Ensure vertex normals exist for rendering and calculations
        if not self.mesh.has_vertex_normals():
            self.mesh.compute_vertex_normals()

    def run_full_diagnostic(self) -> Dict[str, Any]:
        """Runs geometric health checks on the mesh."""

        # 1. Geometry counts
        num_vertices = len(self.mesh.vertices)
        num_triangles = len(self.mesh.triangles)

        # 2. Manifold checks
        # Non-manifold edges: Edges shared by more than 2 triangles
        is_edge_manifold = self.mesh.is_edge_manifold(allow_boundary_edges=True)
        is_vertex_manifold = self.mesh.is_vertex_manifold()
        non_manifold_edges = np.asarray(
            self.mesh.get_non_manifold_edges(allow_boundary_edges=True)
        )

        # 3. Watertight check (True if edge-manifold with ZERO boundary holes)
        is_watertight = self.mesh.is_watertight()

        # 4. Connected components / Floating fragments
        # Groups triangles into contiguous surface islands
        (
            triangle_clusters,
            cluster_n_triangles,
            _,
        ) = self.mesh.cluster_connected_triangles()
        cluster_n_triangles = np.asarray(cluster_n_triangles)

        # 5. Degenerate faces (triangles with repeated vertex indices)
        triangles = np.asarray(self.mesh.triangles)
        if len(triangles) > 0:
            degenerate_mask = (
                (triangles[:, 0] == triangles[:, 1])
                | (triangles[:, 1] == triangles[:, 2])
                | (triangles[:, 2] == triangles[:, 0])
            )
            num_degenerate = int(np.sum(degenerate_mask))
        else:
            num_degenerate = 0

        return {
            "num_vertices": num_vertices,
            "num_triangles": num_triangles,
            "is_watertight": is_watertight,
            "is_edge_manifold": is_edge_manifold,
            "is_vertex_manifold": is_vertex_manifold,
            "num_non_manifold_edges": len(non_manifold_edges),
            "num_clusters": len(cluster_n_triangles),
            "largest_cluster_faces": (
                int(cluster_n_triangles.max())
                if len(cluster_n_triangles) > 0
                else 0
            ),
            "num_floating_fragments": (
                len(cluster_n_triangles) - 1
                if len(cluster_n_triangles) > 0
                else 0
            ),
            "num_degenerate_triangles": num_degenerate,
        }

    def print_report(self, results: Dict[str, Any]):
        """Prints formatted health check summary."""
        bad_edges = results