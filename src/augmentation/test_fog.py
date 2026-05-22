import numpy as np
import matplotlib.pyplot as plt
from fog import add_synthetic_fog

def create_test_image(height=400, width=600):
    """Creates a simple test image (sky, ground, and a simple building)."""
    # Create an empty RGB image
    img = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Sky: Light blue gradient
    for y in range(height // 2):
        blue_val = int(255 - (y / (height // 2)) * 100)
        img[y, :, :] = [135, 206, blue_val]  # RGB for sky blue
        
    # Ground: Greenish gradient
    for y in range(height // 2, height):
        green_val = int(100 + ((y - height // 2) / (height // 2)) * 100)
        img[y, :, :] = [34, green_val, 34]  # RGB for forest green
        
    # A red "building" in the middle
    building_width = 100
    building_height = 150
    start_x = width // 2 - building_width // 2
    start_y = height // 2 - building_height // 2
    img[start_y:start_y+building_height, start_x:start_x+building_width] = [200, 50, 50]
    
    # A yellow "sun" in the sky
    cv2_available = False
    try:
        import cv2
        cv2.circle(img, (150, 100), 40, (255, 255, 0), -1)
        cv2_available = True
    except ImportError:
        # Fallback if cv2 is not available
        y, x = np.ogrid[:height, :width]
        mask = (x - 150)**2 + (y - 100)**2 <= 40**2
        img[mask] = [255, 255, 0]

    return img

def main():
    print("Generating test image...")
    img = create_test_image()
    
    # Define parameters for fog
    beta_values = [0.0, 1.5, 3.0, 5.0]  # Different densities
    A = 220.0  # Light gray atmospheric light
    
    # Create a figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    for i, beta in enumerate(beta_values):
        print(f"Applying fog with beta = {beta}...")
        foggy_img = add_synthetic_fog(img, beta=beta, A=A)
        
        ax = axes[i]
        ax.imshow(foggy_img)
        if beta == 0.0:
            ax.set_title("Original Image (beta = 0.0)")
        else:
            ax.set_title(f"Foggy Image (beta = {beta}, A = {A})")
        ax.axis('off')
        
    plt.tight_layout()
    output_path = "results/figures/fog_test_results.png"
    plt.savefig(output_path, dpi=150)
    print(f"Saved results to {output_path}")
    plt.show()

if __name__ == "__main__":
    main()
