import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import glob
from tqdm import tqdm

class BeamDesignDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        """
        Args:
            image_paths (list): List of paths to the images
            transform (callable, optional): Optional transform to be applied on an image
        """
        self.image_paths = image_paths
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # Load image
        image = Image.open(img_path).convert('L')  # Convert to grayscale
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        
        # Return only the image
        return image

def prepare_dataset(root_dir, image_size=(64, 64), batch_size=32, val_ratio=0.2, test_ratio=0.1):
    """
    Prepare dataset for training the VAE model
    
    Args:
        root_dir (str): Root directory containing image folders
        image_size (tuple): Size to resize images to
        batch_size (int): Batch size for DataLoader
        val_ratio (float): Ratio of data to use for validation
        test_ratio (float): Ratio of data to use for testing
        
    Returns:
        dict: Dictionary containing train, val, and test DataLoaders and dataset sizes
    """
    print(f"Searching for images in {root_dir}...")
    
    # Find all PNG images in subdirectories
    image_paths = []
    for dirpath, _, _ in os.walk(root_dir):
        image_paths.extend(glob.glob(os.path.join(dirpath, "*.png")))
    
    print(f"Found {len(image_paths)} images")
    
    # Set up image transformation pipeline
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        # VAE works with binary images, threshold if needed
        transforms.Lambda(lambda x: (x > 0.5).float())
    ])
    
    # Create dataset
    dataset = BeamDesignDataset(image_paths, transform=transform)
    
    # Split dataset into train, val, test
    dataset_size = len(dataset)
    test_size = int(test_ratio * dataset_size)
    val_size = int(val_ratio * dataset_size)
    train_size = dataset_size - val_size - test_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size], 
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'train_size': train_size,
        'val_size': val_size,
        'test_size': test_size,
        'dataset_size': dataset_size
    }

def visualize_batch(dataloader, num_images=5):
    """Visualize a batch of images"""
    dataiter = iter(dataloader)
    images = next(dataiter)
    
    fig, axes = plt.subplots(1, num_images, figsize=(15, 3))
    for i in range(num_images):
        axes[i].imshow(images[i][0], cmap='gray')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

def calculate_dataset_stats(train_loader):
    """Calculate statistics of the dataset for normalization"""
    num_images = 0
    mean_sum = 0
    # For binary images we might not need mean/std normalization
    
    for images in tqdm(train_loader, desc="Calculating dataset statistics"):
        batch_size = images.size(0)
        images = images.view(batch_size, -1)
        mean_sum += images.mean(dim=1).sum().item()
        num_images += batch_size
    
    mean = mean_sum / num_images
    
    # Second pass for std
    std_sum = 0
    for images in tqdm(train_loader, desc="Calculating std"):
        batch_size = images.size(0)
        images = images.view(batch_size, -1)
        std_sum += ((images - mean).pow(2)).mean(dim=1).sum().item()
    
    std = np.sqrt(std_sum / num_images)
    
    return mean, std

def main():
    # Directory containing all image subdirectories
    root_dir = '/home/ubuntu/duc.nm195858/beam_design'
    
    # Prepare datasets and dataloaders
    data = prepare_dataset(root_dir, image_size=(64, 64), batch_size=32)
    
    print(f"Dataset prepared with:")
    print(f"  - Training samples: {data['train_size']}")
    print(f"  - Validation samples: {data['val_size']}")
    print(f"  - Test samples: {data['test_size']}")
    
    # Show example batch
    print("Visualizing sample batch:")
    visualize_batch(data['train_loader'])
    
    # Calculate dataset statistics (optional, for standardization)
    # mean, std = calculate_dataset_stats(data['train_loader'])
    # print(f"Dataset statistics: Mean = {mean:.4f}, Std = {std:.4f}")
    
    return data

if __name__ == "__main__":
    data = main()