import os
import sys
import time
from typing import Dict, Any

from phase1_diagnostics import MeshDiagnostics
from phase2_cleanup import MeshCleaner
from phase3_reconstruction import MeshReconstructor


class PipelineRunner:

    def __init__(
        self,
        poisson_depth: int = 8,
        min_cluster_ratio: float = 0.01,
        target_scale: float = 1.0,
    ):
        self.poisson_depth = poisson_depth
        self.min_cluster_ratio = min_cluster_ratio
        self.target_scale = target_scale

    def process_file(
        self, input_path: str, output_path: str
    ) -> Dict[str, Any]:
        """Runs a single mesh through the entire processing pipeline."""
        start_time = time.time()
        print(f"\n==========================================")
        print(f"🚀 Processing: {input_path}")
        print(f"==========================================")

        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")

        # --- Phase 1: Initial Diagnostics ---
        print("\n--- Phase 1: Initial Diagnostics ---")
        diag_before = MeshDiagnostics(input_path)
        initial_stats = diag_before.run_full_diagnostic()
        diag_before.print_report(initial_stats)

        # --- Phase 2: Cleanup ---
        print("--- Phase 2: Mesh Cleanup ---")
        cleaner = MeshCleaner(input_path)
        cleaner.clean_mesh(min_cluster_size_ratio=self.min_cluster_ratio)

        # Temporary save location for cleaned intermediate mesh
        temp_cleaned_path = "data/meshes/temp_cleaned.ply"
        cleaner.save_mesh(temp_cleaned_path)

        # --- Phase 3: Reconstruction & Normalization ---
        print("\n--- Phase 3: Surface Reconstruction & Normalization ---")
        reconstructor = MeshReconstructor(temp_cleaned_path)
        reconstructor.reconstruct_watertight(depth=self.poisson_depth)
        reconstructor.normalize(target_scale=self.target_scale)
        reconstructor.save_mesh(output_path)

        # Remove temp file
        if os.path.exists(temp_cleaned_path):
            os.remove(temp_cleaned_path)

        # --- Final Diagnostics Check ---
        print("\n--- Final Verification ---")
        diag_after = MeshDiagnostics(output_path)
        final_stats = diag_after.run_full_diagnostic()
        diag_after.print_report(final_stats)

        elapsed = time.time() - start_time
        print(f"✨ Pipeline completed successfully in {elapsed:.2f} seconds!")
        print(f"📁 Output saved to: {output_path}\n")

        return {
            "input_path": input_path,
            "output_path": output_path,
            "initial_faces": initial_stats["num_triangles"],
            "final_faces": final_stats["num_triangles"],
            "is_watertight": final_stats["is_watertight"],
            "elapsed_seconds": round(elapsed, 2),
        }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
        output_file = (
            sys.argv[2]
            if len(sys.argv) > 2
            else "data/meshes/final_processed_mesh.ply"
        )

        runner = PipelineRunner()
        runner.process_file(input_file, output_file)
    else:
        print("Usage: python src/phase4_pipeline.py <input_mesh.ply> [output_mesh.ply]")