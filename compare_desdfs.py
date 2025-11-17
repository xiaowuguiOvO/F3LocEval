import numpy as np
import matplotlib.pyplot as plt
import sys
import os

def visualize_both(file_path_a, file_path_b):
    """
    Loads two DESDF .npy files and visualizes their orientation slices
    in two separate, synchronized windows.
    """
    try:
        print(f"Loading File A: {file_path_a}")
        data_a = np.load(file_path_a, allow_pickle=True).item()
        desdf_a = data_a['desdf']

        print(f"Loading File B: {file_path_b}")
        data_b = np.load(file_path_b, allow_pickle=True).item()
        desdf_b = data_b['desdf']
    except Exception as e:
        print(f"Error loading or processing files: {e}")
        return

    num_orientations_a = desdf_a.shape[2]
    num_orientations_b = desdf_b.shape[2]
    max_orientations = max(num_orientations_a, num_orientations_b)

    # Create two separate figures
    fig1, ax1 = plt.subplots(figsize=(7, 7))
    fig2, ax2 = plt.subplots(figsize=(7, 7))
    
    fig1.canvas.manager.set_window_title('File A')
    fig2.canvas.manager.set_window_title('File B')

    # Add initial colorbars
    cbar1 = None
    cbar2 = None

    for i in range(max_orientations):
        # Update Figure 1 for DESDF A
        if i < num_orientations_a:
            ax1.clear()
            slice_a = desdf_a[:, :, i]
            im1 = ax1.imshow(slice_a, cmap='viridis')
            ax1.set_title(f"File A: {os.path.basename(file_path_a)}\nOrientation {i}\nMin: {slice_a.min():.2f}, Max: {slice_a.max():.2f}")
            if cbar1 is None:
                cbar1 = fig1.colorbar(im1, ax=ax1)
            else:
                cbar1.update_normal(im1)

        else:
            ax1.clear()
            ax1.set_title(f"File A: End of slices")

        # Update Figure 2 for DESDF B
        if i < num_orientations_b:
            ax2.clear()
            slice_b = desdf_b[:, :, i]
            im2 = ax2.imshow(slice_b, cmap='viridis')
            ax2.set_title(f"File B: {os.path.basename(file_path_b)}\nOrientation {i}\nMin: {slice_b.min():.2f}, Max: {slice_b.max():.2f}")
            if cbar2 is None:
                cbar2 = fig2.colorbar(im2, ax=ax2)
            else:
                cbar2.update_normal(im2)
        else:
            ax2.clear()
            ax2.set_title(f"File B: End of slices")

        plt.pause(0.5)

    plt.show()


if __name__ == "__main__":
    # Hardcode the file paths here
    file_a = r"C:\Users\12748\Desktop\projects\loc\f3loc\data\desdf\Spencerville\desdf.npy"
    file_b = r"C:\Users\12748\Desktop\projects\loc\f3loc\data\desdf\Spencerville\desdf copy.npy"

    # Check if files exist before running
    if not os.path.exists(file_a):
        print(f"Error: File not found at {file_a}")
    elif not os.path.exists(file_b):
        print(f"Error: File not found at {file_b}")
    else:
        visualize_both(file_a, file_b)
