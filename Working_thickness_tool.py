import cv2
import numpy as np
import os
import pandas as pd
from skimage.morphology import skeletonize
from scipy.ndimage import distance_transform_edt
import glob # For finding files

def measure_mask_thickness(image_path, config, output_dir):
    """
    Measures thickness of a single binary mask and returns the raw measurements.
    """
    # 1. --- Load and Prepare Mask ---
    original_image_for_overlay = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if original_image_for_overlay is None:
        return None
    h, w, _ = original_image_for_overlay.shape
    
    gray_mask = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    _, onl_mask = cv2.threshold(gray_mask, 127, 255, cv2.THRESH_BINARY)
    onl_mask = cv2.bitwise_not(onl_mask)
    
    # 2. --- Create a Clean Skeleton ---
    kernel = np.ones((7, 7), np.uint8)
    cleaned_mask = cv2.morphologyEx(onl_mask, cv2.MORPH_OPEN, kernel, iterations=3)
    
    dist_map = distance_transform_edt(cleaned_mask)
    skeleton = skeletonize(dist_map > 0)
    skeleton_img = (skeleton * 255).astype(np.uint8)

    # 3. --- Get Ordered Skeleton Path and Trim It ---
    contours_skel, _ = cv2.findContours(skeleton_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours_skel:
        print(f"  -> Warning: Could not trace a skeleton for {os.path.basename(image_path)}.")
        return None
        
    skeleton_path = max(contours_skel, key=len)
    sc = config['skeleton_cut_off_margin']
    if len(skeleton_path) < sc * 2:
        print(f"  -> Warning: Skeleton too short to be trimmed for {os.path.basename(image_path)}.")
        return None
    
    trimmed_path = np.squeeze(skeleton_path[sc:-sc])
    skeleton_trimmed_for_vis = np.zeros_like(skeleton_img)
    cv2.drawContours(skeleton_trimmed_for_vis, [trimmed_path], -1, (255), 1)

    # 4. --- Get Points Spaced by Microns ---
    distances = np.cumsum(np.sqrt(np.sum(np.diff(trimmed_path, axis=0)**2, axis=1)))
    distances = np.insert(distances, 0, 0)
    total_path_length_px = distances[-1]
    
    sps = config['spatial_scale']
    spacing_px = config['spacing_microns'] * sps
    if spacing_px <= 0:
        print("  -> Error: Spacing in pixels is zero or negative.")
        return None
    target_dists = np.arange(0, total_path_length_px, spacing_px)
    
    interp_x = np.interp(target_dists, distances, trimmed_path[:, 0])
    interp_y = np.interp(target_dists, distances, trimmed_path[:, 1])
    skel_points = np.vstack((interp_x, interp_y)).T
    
    all_skel_points = np.squeeze(skeleton_path)
    xx = all_skel_points[:, 0]
    yy = all_skel_points[:, 1]

    # 5. --- Measure Thickness at Each Point ---
    thickness_values = []
    caliper_lines = []
    grid_half = config['grid_size'] // 2

    for (cx, cy) in skel_points:
        local_mask = (yy >= cy - grid_half) & (yy <= cy + grid_half) & \
                     (xx >= cx - grid_half) & (xx <= cx + grid_half)
        local_yy, local_xx = yy[local_mask], xx[local_mask]
        
        if len(local_xx) < 5: continue

        points = np.vstack((local_xx, local_yy)).T
        mean = np.mean(points, axis=0)
        centered_points = points - mean
        cov = np.cov(centered_points, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eig(cov)
        principal_eigenvector = eigenvectors[:, np.argmax(eigenvalues)]
        angle_rad = np.arctan2(principal_eigenvector[1], principal_eigenvector[0])
            
        perp_angle_rad = angle_rad + np.pi / 2.0
        vx, vy = np.cos(perp_angle_rad), np.sin(perp_angle_rad)

        dist1, dist2 = 0, 0
        while True:
            px, py = int(round(cx + dist1 * vx)), int(round(cy + dist1 * vy))
            if not (0 <= py < h and 0 <= px < w and cleaned_mask[py, px] > 0): break
            dist1 += 1
        p1 = (int(round(cx + (dist1-1)*vx)), int(round(cy + (dist1-1)*vy)))

        while True:
            px, py = int(round(cx - dist2 * vx)), int(round(cy - dist2 * vy))
            if not (0 <= py < h and 0 <= px < w and cleaned_mask[py, px] > 0): break
            dist2 += 1
        p2 = (int(round(cx - (dist2-1)*vx)), int(round(cy - (dist2-1)*vy)))
        
        local_thickness = np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
        thickness_values.append(local_thickness)
        caliper_lines.append((p1, p2))

    # 6. --- Prepare and Return Data ---
    thickness_px = np.array(thickness_values)
    thickness_um = thickness_px / sps
    image_name = os.path.basename(image_path)
    
    # 7. --- Save Individual Processed Image ---
    vis_image = original_image_for_overlay.copy()
    for p1, p2 in caliper_lines:
        cv2.line(vis_image, p1, p2, (0, 255, 0), 1)
    vis_image[skeleton_trimmed_for_vis > 0] = (0, 0, 255)
    output_image_name = f"{os.path.splitext(image_name)[0]}_processed.jpg"
    cv2.imwrite(os.path.join(output_dir, output_image_name), vis_image)
    
    # Return the image name and its list of measurements
    return image_name, thickness_um

if __name__ == '__main__':
    # --- Configuration Parameters ---
    config_params = {
        "spatial_scale": 1,
        "spacing_microns": 100,
        "skeleton_cut_off_margin": 50,
        "grid_size": 200 #25
    }

    # --- User Input ---
    folder_path = ""
    while not os.path.isdir(folder_path):
        folder_path = input("Please enter the full path to the folder containing your images: ")
        if not os.path.isdir(folder_path):
            print("Error: The path provided is not a valid folder. Please try again.")

    # --- Main Batch Processing Loop ---
    output_dir = os.path.join(folder_path, "Processed_Results")
    os.makedirs(output_dir, exist_ok=True)
    
    image_extensions = ["*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"]
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(folder_path, ext)))

    if not image_files:
        print(f"No images found in the specified folder: {folder_path}")
    else:
        # --- NEW: Collect results in a list of lists ---
        all_results_list = []
        print(f"\nFound {len(image_files)} images to process...")
        
        for i, file_path in enumerate(image_files):
            print(f"Processing image {i+1}/{len(image_files)}: {os.path.basename(file_path)}")
            result = measure_mask_thickness(file_path, config_params, output_dir)
            if result is not None:
                image_name, thicknesses = result
                # Prepend the image name to the list of thicknesses for the row
                all_results_list.append([image_name] + list(thicknesses))
        
        # --- NEW: Assemble the "wide" DataFrame and save to CSV ---
        if all_results_list:
            # Find the max number of measurements to define the number of columns
            max_measurements = max(len(row) for row in all_results_list) - 1
            
            # Create the column headers
            headers = ['Image Name'] + [f'Measurement {i+1} (µm)' for i in range(max_measurements)]
            
            # Create the final DataFrame. Pandas handles the padding automatically.
            final_df = pd.DataFrame(all_results_list, columns=headers)
            
            final_csv_path = os.path.join(output_dir, "all_measurements_wide.csv")
            final_df.to_csv(final_csv_path, index=False)
            print(f"\n✅ Batch processing complete!")
            print(f"Wide-format CSV saved to: {final_csv_path}")
        else:
            print("\nNo measurements could be made for any of the images.")