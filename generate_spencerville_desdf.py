import os
import cv2
import numpy as np
from utils.generate_desdf import raycast_desdf
import tqdm

def generate_spencerville_desdf():
    """
    Generates a DESDF file for the Spencerville map using the official recommended workflow.
    """
    # map_path = os.path.join("data", "gibson_g", "Spencerville", "map.png")
    map_path = 'demo_files/map.png'
    output_dir = os.path.join("data", "desdf", "Spencerville")
    output_path = os.path.join(output_dir, "desdf.npy")

    print(f"Loading map: {map_path}")
    occ = cv2.imread(map_path, cv2.IMREAD_GRAYSCALE)
    if occ is None:
        raise FileNotFoundError(f"Could not load map file from {map_path}")
    print(f"Original map size: {occ.shape}")

    # Official workflow: downsize the map to half (2x downsampling)
    downscale_factor = 1
    print(f"Downscaling image by {downscale_factor}x as per official workflow...")
    new_width = occ.shape[1] // downscale_factor
    new_height = occ.shape[0] // downscale_factor
    occ = cv2.resize(occ, (new_width, new_height), interpolation=cv2.INTER_NEAREST)
    print(f"Downscaled map size: {occ.shape}")

    # --- Pre-processing ---
    print("Thresholding map: free space = 255, obstacles = 0")
    occ_thresholded = np.copy(occ)
    occ_thresholded[occ_thresholded > 250] = 255  # Free space
    occ_thresholded[occ_thresholded <= 250] = 0   # Obstacles

    # --- Bounding Box and Cropping ---
    obstacle_value = 0
    obstacle_indices = np.where(occ_thresholded == obstacle_value)
    
    if obstacle_indices[0].size == 0:
        print("Warning: No obstacles found in map. Cropping will not be effective.")
        l, r, t, b = 0, occ_thresholded.shape[1], 0, occ_thresholded.shape[0]
    else:
        print("Calculating bounding box of the obstacles (walls)...")
        l = np.min(obstacle_indices[1]) // 5 * 5
        r = (np.max(obstacle_indices[1]) // 5 + 1) * 5
        t = np.min(obstacle_indices[0]) // 5 * 5
        b = (np.max(obstacle_indices[0]) // 5 + 1) * 5
    
    print(f"Bounding box in downscaled coordinates (t, b, l, r): ({t}, {b}, {l}, {r})")

    occ_processed = occ_thresholded[t:b, l:r]
    print(f"Cropped map size: {occ_processed.shape}")

    # --- DESDF Generation ---
    desdf = {}
    desdf["l"] = l * downscale_factor
    desdf["t"] = t * downscale_factor
    desdf["comment"] = f"DESDF for {map_path}, generated with official 2x downscale workflow."

    # Parameters from the official recommended workflow
    input_map_resolution = 0.01 * downscale_factor # Should be 0.02
    target_desdf_resolution = 0.1
    max_dist_meters = 10

    print(f"Generating DESDF with input res: {input_map_resolution}, target res: {target_desdf_resolution}, max_dist: {max_dist_meters}")

    desdf["desdf"] = raycast_desdf(
        occ_processed,
        orn_slice=36,
        max_dist=max_dist_meters,
        original_resolution=input_map_resolution,
        resolution=target_desdf_resolution
    )

    # --- Save Result ---
    print(f"Saving DESDF to: {output_path}")
    np.save(output_path, desdf)
    print(f"Successfully generated and saved DESDF file to {output_path}")


if __name__ == "__main__":
    generate_spencerville_desdf()
