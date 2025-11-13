import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional, Union
from scipy import ndimage


class MomentOfAreaProblem:
    """
    NumPy-based Moment of Area Calculator for circular cross-sections
    """

    def __init__(self,
                 image_path: Optional[str] = None,
                 image_array: Optional[np.ndarray] = None,
                 threshold: float = 0.5,
                 circle_radius_ratio: float = 0.423,
                 image_size: Tuple[int, int] = (64,64),
                 white_is_material: bool = False):
        """
        Initialize the moment of area problem

        Args:
            image_path: Path to grayscale image file
            image_array: 2D numpy array representing grayscale image
            threshold: Threshold for binary conversion (0-1 range)
            circle_radius_ratio: Ratio of circle radius to image dimension
            image_size: Target size for resizing (height, width)
            white_is_material: If True, white pixels = material; if False, dark pixels = material
        """
        self.threshold = threshold
        self.circle_radius_ratio = circle_radius_ratio
        self.image_size = image_size
        self.white_is_material = white_is_material

        # Load and preprocess image
        self.image_array = self._load_image(image_path, image_array)
        self.image_array = 1-self.image_array
        self.height, self.width = self.image_array.shape
        self.binary_array = self._create_binary_mask()
        self.binary_array = 1- self.binary_array
        # self.binary_array = self.image_array
        self.circle_mask = self._create_circle_mask()

        #print(self.binary_array)


    def _load_image(self, image_path: Optional[str], image_array: Optional[np.ndarray]) -> np.ndarray:
        """Load image and convert to numpy array"""
        if image_path is not None:
            img = Image.open(image_path).convert('L')
            img = img.resize(self.image_size[::-1])  # PIL uses (width, height)
            image_np = np.array(img, dtype=np.float32)
        elif image_array is not None:
            image_np = image_array.astype(np.float32)
            if image_np.shape != self.image_size:
                # Resize using scipy
                zoom_factors = (self.image_size[0] / image_np.shape[0],
                                self.image_size[1] / image_np.shape[1])
                image_np = ndimage.zoom(image_np, zoom_factors, order=1)
        else:
            raise ValueError("Either image_path or image_array must be provided")

        # Normalize to [0, 1]
        if image_np.max() > 1.0:
            image_np = image_np / 255.0

        return image_np

    def _create_binary_mask(self) -> np.ndarray:
        """Create binary mask (1 for material, 0 for air)"""
        if self.white_is_material:
            # White pixels (high values) = material
            return (self.image_array > self.threshold).astype(np.float32)
        else:
            # Dark pixels (low values) = material
            return (self.image_array < self.threshold).astype(np.float32)

    def _create_circle_mask(self) -> np.ndarray:
        """Create circular mask to analyze only pixels within the circle"""
        # Use proper center coordinates for 0-indexed pixels
        center_x = (self.width - 1) / 2
        center_y = (self.height - 1) / 2
        radius = min(self.width, self.height) * self.circle_radius_ratio
        # Create coordinate grids
        y_coords, x_coords = np.mgrid[0:self.height, 0:self.width].astype(np.float32)

        # Calculate distances from center
        distances = np.sqrt((x_coords - center_x) ** 2 + (y_coords - center_y) ** 2)

        # Create circular mask
        circle_mask = (distances <= radius).astype(np.float32)
        return circle_mask

    def calculate_density(self) -> Dict[str, float]:

        density = np.sum(self.binary_array)/(self.image_size[0]**2)
        return  density

        # return np.sum

    def calculate_centroid(self) -> Tuple[float, float]:
        # matrix =ones(n,m);

        matrix = self.binary_array
        # matrix[0][0]=1
        # print(matrix)
        # print(np.sum(matrix)/(self.image_size[0]**2))
        ### suggestion
        x0 = 0
        y0 = 0
        A = 0
        for i in range(self.image_size[0]):
            for j in range(self.image_size[1]):
                x0 +=  (j) * matrix[i][j]
                y0 +=  (i) * matrix[i][j]
                A += matrix[i][j]

        return x0/A, y0/A

    def calculate_moments_of_area(self) -> Tuple[float, float]:
        """Calculate second moments of area Ix, Iy about centroid"""
        x0, y0 = self.calculate_centroid()

        matrix = self.binary_array
        # print(matrix.shape)
        moment_x = 0
        moment_y = 0
        area = 0
        for i in range(self.image_size[0]):
            for j in range(self.image_size[1]):
                moment_x += ((j-x0)/self.image_size[0])**2 * matrix[i][j]
                moment_y += ((i-y0)/self.image_size[1])**2 * matrix[i][j]
                area += matrix[i][j]
        Ix = moment_x/(self.image_size[0]*self.image_size[1])
        Iy = moment_y/(self.image_size[0]*self.image_size[1])
        I_polar = np.sqrt(Ix**2 + Iy**2)
        return Ix, Iy,I_polar, x0, y0


    def solve(self) -> Dict[str, float]:
        """Solve the complete moment of area problem"""
        density_results = self.calculate_density()
        Ix, Iy,J,x0,y0 = self.calculate_moments_of_area()

        results = {
            'density': density_results,
            'moment_x': Ix,
            'moment_y': Iy,
            'polar_moment': J,
            'centroid_x': x0,
            'centroid_y': y0
        }

        return results

    def display_results(self) -> Dict[str, float]:
        """Display all calculated results"""
        results = self.solve()

        print("=== NUMPY MOMENT OF AREA ANALYSIS ===")
        print(f"Image dimensions: {self.width} x {self.height}")
        print(f"Moment about x-axis (Iₓ): {results['moment_x']:.10f}")
        print(f"Moment about y-axis (Iᵧ): {results['moment_y']:.10f}")
        print(f"Polar moment: {results['polar_moment']:.10f}")

        return results

    def visualize(self, show_centroid: bool = True):
        """Visualize the analysis results"""
        material_in_circle = self.binary_array * self.circle_mask

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Original image
        matrix = self.image_array
        matrix[0][0] = 1
        axes[0].imshow(matrix, cmap='gray')
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        # Material within circle
        axes[1].imshow(material_in_circle, cmap='gray')
        axes[1].set_title('Material within Circle)')

        if show_centroid:
            plt.gca().invert_yaxis()
            x0, y0 = self.calculate_centroid()
            axes[1].plot(x0, y0, 'r+', markersize=15,
                         markeredgewidth=3, label=f'Centroid ({x0:.1f}, {y0:.1f})')
            axes[1].legend()

        axes[1].axis('off')

        # Full image with circle boundary
        axes[2].imshow(self.binary_array, cmap='gray', alpha=0.7)

        # Draw circle boundary
        center_x = (self.width - 1) / 2
        center_y = (self.height - 1) / 2
        radius = min(self.width, self.height) * self.circle_radius_ratio

        circle = plt.Circle((center_x, center_y), radius, fill=False, color='red', linewidth=2)
        axes[2].add_patch(circle)
        axes[2].set_title('Full Image with Circle Boundary')
        axes[2].axis('off')

        plt.tight_layout()
        plt.show()


