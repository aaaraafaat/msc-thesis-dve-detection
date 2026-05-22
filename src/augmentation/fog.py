import numpy as np

def add_synthetic_fog(image: np.ndarray, beta: float, A: float) -> np.ndarray:
    """
    Adds synthetic fog to an image using the atmospheric scattering model.
    Model: I(x) = J(x) * t(x) + A * (1 - t(x))
    where transmission map t(x) = exp(-beta * d(x))
    
    Args:
        image (np.ndarray): Input image, shape (H, W, 3) or (H, W).
        beta (float): Fog density / scattering coefficient. Higher means denser fog.
        A (float): Atmospheric light value. Should match the scale of the image 
                   (e.g., 255 for 8-bit images, 1.0 for normalized float images).
                   
    Returns:
        np.ndarray: The resulting foggy image with the same dtype as the input.
    """
    H, W = image.shape[:2]
    
    # Create a simple linear depth map d(x)
    # Assumes horizon is at the top (depth=1) and camera is at the bottom (depth=0)
    depth_profile = np.linspace(1.0, 0.0, H)
    depth_map = np.tile(depth_profile[:, np.newaxis], (1, W))
    
    # Calculate transmission map t(x)
    t = np.exp(-beta * depth_map)
    
    # Expand transmission map to match color channels if necessary
    if len(image.shape) == 3:
        t = t[:, :, np.newaxis]
        
    # Convert image to float for accurate calculation
    image_float = image.astype(np.float32)
    
    # Apply the atmospheric scattering model
    foggy_image = image_float * t + A * (1 - t)
    
    # Clip values to valid range and cast back to original dtype
    if image.dtype == np.uint8:
        foggy_image = np.clip(foggy_image, 0, 255).astype(np.uint8)
    else:
        # For float images, clip based on max expected value (1.0 or A)
        max_expected = max(1.0, A)
        foggy_image = np.clip(foggy_image, 0, max_expected).astype(image.dtype)
        
    return foggy_image
