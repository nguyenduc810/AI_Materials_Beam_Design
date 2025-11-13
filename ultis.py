import os
import torch
import matplotlib.pyplot as plt
import numpy as np
def visualize_latent_distribution(model, dataloader, device, output_dir, n_samples=1000, plot_type='tsne'):
    """
    Visualize the distribution of data points in latent space.
    
    Args:
        model: Trained VAE model
        dataloader: DataLoader containing the dataset
        device: Device to run model on (CPU or GPU)
        output_dir: Directory to save the figure
        n_samples: Maximum number of samples to plot
        plot_type: Type of plot ('scatter', 'tsne', 'umap', or 'pca')
    """
    model.eval()
    
    # Lists to store latent representations and their corresponding data
    latent_points = []
    original_images = []
    
    # Collect latent vectors
    with torch.no_grad():
        for batch in dataloader:
            # Limit the number of samples
            if len(latent_points) * batch.size(0) >= n_samples:
                break
                
            # Move batch to device
            batch = batch.to(device)
            
            # Encode batch
            mu, logvar = model.encode(batch)
            z = model.reparameterize(mu, logvar)
            
            # Store latent vectors and original images
            latent_points.append(z.cpu().numpy())
            original_images.append(batch.cpu().numpy())
    
    # Concatenate all batches
    latent_points = np.vstack(latent_points)[:n_samples]
    original_images = np.vstack(original_images)[:n_samples]
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot based on the specified type
    if plot_type == 'scatter' and model.latent_dim >= 2:
        plot_latent_scatter(latent_points, original_images, output_dir)
    elif plot_type == 'tsne':
        plot_latent_tsne(latent_points, original_images, output_dir)
    elif plot_type == 'umap':
        plot_latent_umap(latent_points, original_images, output_dir)
    elif plot_type == 'pca':
        plot_latent_pca(latent_points, original_images, output_dir)
    else:
        print(f"Cannot create {plot_type} plot for latent dimension {model.latent_dim}")
        
def plot_latent_scatter(latent_points, original_images, output_dir):
    """Create a scatter plot of the first two dimensions of the latent space"""
    plt.figure(figsize=(10, 8))
    
    # Create scatter plot
    scatter = plt.scatter(latent_points[:, 0], latent_points[:, 1], alpha=0.6, s=10)
    plt.xlabel('Latent Dimension 1')
    plt.ylabel('Latent Dimension 2')
    plt.title('Latent Space Distribution (First 2 Dimensions)')
    plt.grid(True, alpha=0.3)
    
    plt.savefig(os.path.join(output_dir, 'latent_scatter.png'), dpi=300)
    plt.close()
    
    # Create scatter plot with sample images (if original_images has shape [n, 1, h, w])
    plt.figure(figsize=(12, 10))
    plt.scatter(latent_points[:, 0], latent_points[:, 1], alpha=0.1, s=5, c='gray')
    
    # Select a subset of points to show images (avoid overcrowding)
    n_images = min(20, len(latent_points))
    indices = np.random.choice(len(latent_points), n_images, replace=False)
    
    # Plot sample images at their latent positions
    for idx in indices:
        x, y = latent_points[idx, 0], latent_points[idx, 1]
        img = original_images[idx][0]  # Assuming shape [1, h, w]
        
        # Create a small axes for the image
        img_size = 0.05  # Adjust as needed
        img_ax = plt.axes([x - img_size/2, y - img_size/2, img_size, img_size], transform=plt.gca().transData)
        img_ax.imshow(img, cmap='gray')
        img_ax.axis('off')
    
    plt.xlabel('Latent Dimension 1')
    plt.ylabel('Latent Dimension 2')
    plt.title('Latent Space with Sample Images')
    plt.grid(True, alpha=0.3)
    
    plt.savefig(os.path.join(output_dir, 'latent_scatter_with_samples.png'), dpi=300)
    plt.close()
    
    # If latent space has more than 2 dimensions, create pairwise scatter plots
    if latent_points.shape[1] > 2:
        max_dims = min(8, latent_points.shape[1])  # Limit to first 8 dimensions
        
        fig, axes = plt.subplots(max_dims, max_dims, figsize=(15, 15))
        fig.subplots_adjust(hspace=0.3, wspace=0.3)
        
        for i in range(max_dims):
            for j in range(max_dims):
                if i == j:  # Diagonal: histogram
                    axes[i, j].hist(latent_points[:, i], bins=20, alpha=0.7)
                    axes[i, j].set_title(f'Dim {i+1}')
                elif i < j:  # Upper triangle: scatter plot
                    axes[i, j].scatter(latent_points[:, j], latent_points[:, i], 
                                      alpha=0.1, s=5)
                    axes[i, j].set_xlabel(f'Dim {j+1}')
                    axes[i, j].set_ylabel(f'Dim {i+1}')
                else:  # Lower triangle: leave empty
                    axes[i, j].axis('off')
        
        plt.suptitle('Pairwise Relationships Between Latent Dimensions')
        plt.savefig(os.path.join(output_dir, 'latent_pairwise.png'), dpi=300)
        plt.close()

def plot_latent_tsne(latent_points, original_images, output_dir):
    """Create a t-SNE visualization of the latent space"""
    try:
        from sklearn.manifold import TSNE
        
        # Apply t-SNE to get 2D representation
        tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
        latent_tsne = tsne.fit_transform(latent_points)
        
        # Create scatter plot
        plt.figure(figsize=(10, 8))
        plt.scatter(latent_tsne[:, 0], latent_tsne[:, 1], alpha=0.6, s=10)
        plt.xlabel('t-SNE Dimension 1')
        plt.ylabel('t-SNE Dimension 2')
        plt.title('t-SNE Visualization of Latent Space')
        plt.grid(True, alpha=0.3)
        
        plt.savefig(os.path.join(output_dir, 'latent_tsne.png'), dpi=300)
        plt.close()
        
        # Create t-SNE with sample images
        plt.figure(figsize=(12, 10))
        plt.scatter(latent_tsne[:, 0], latent_tsne[:, 1], alpha=0.1, s=5, c='gray')
        
        # Select a subset of points to show images
        n_images = min(20, len(latent_points))
        indices = np.random.choice(len(latent_points), n_images, replace=False)
        
        # Plot sample images at their t-SNE positions
        for idx in indices:
            x, y = latent_tsne[idx, 0], latent_tsne[idx, 1]
            img = original_images[idx][0]
            
            # Create a small axes for the image
            img_size = min(0.05 * (plt.xlim()[1] - plt.xlim()[0]),
                          0.05 * (plt.ylim()[1] - plt.ylim()[0]))
            img_ax = plt.axes([x - img_size/2, y - img_size/2, img_size, img_size], transform=plt.gca().transData)
            img_ax.imshow(img, cmap='gray')
            img_ax.axis('off')
        
        plt.xlabel('t-SNE Dimension 1')
        plt.ylabel('t-SNE Dimension 2')
        plt.title('t-SNE with Sample Images')
        
        plt.savefig(os.path.join(output_dir, 'latent_tsne_with_samples.png'), dpi=300)
        plt.close()
    
    except ImportError:
        print("sklearn not installed. Cannot create t-SNE visualization.")

def plot_latent_umap(latent_points, original_images, output_dir):
    """Create a UMAP visualization of the latent space"""
    try:
        import umap
        
        # Apply UMAP to get 2D representation
        reducer = umap.UMAP(random_state=42)
        latent_umap = reducer.fit_transform(latent_points)
        
        # Create scatter plot
        plt.figure(figsize=(10, 8))
        plt.scatter(latent_umap[:, 0], latent_umap[:, 1], alpha=0.6, s=10)
        plt.xlabel('UMAP Dimension 1')
        plt.ylabel('UMAP Dimension 2')
        plt.title('UMAP Visualization of Latent Space')
        plt.grid(True, alpha=0.3)
        
        plt.savefig(os.path.join(output_dir, 'latent_umap.png'), dpi=300)
        plt.close()
        
    except ImportError:
        print("umap-learn not installed. Cannot create UMAP visualization.")

def plot_latent_pca(latent_points, original_images, output_dir):
    """Create a PCA visualization of the latent space"""
    try:
        from sklearn.decomposition import PCA
        
        # Apply PCA to get 2D representation
        pca = PCA(n_components=2)
        latent_pca = pca.fit_transform(latent_points)
        
        # Create scatter plot
        plt.figure(figsize=(10, 8))
        plt.scatter(latent_pca[:, 0], latent_pca[:, 1], alpha=0.6, s=10)
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.title('PCA Visualization of Latent Space')
        plt.grid(True, alpha=0.3)
        
        plt.savefig(os.path.join(output_dir, 'latent_pca.png'), dpi=300)
        plt.close()
        
        # Plot explained variance ratio
        if latent_points.shape[1] > 2:
            # Apply PCA with more components
            n_comp = min(latent_points.shape[1], 20)
            pca_full = PCA(n_components=n_comp)
            pca_full.fit(latent_points)
            
            plt.figure(figsize=(10, 6))
            plt.plot(np.cumsum(pca_full.explained_variance_ratio_), marker='o')
            plt.xlabel('Number of Components')
            plt.ylabel('Cumulative Explained Variance')
            plt.title('PCA Explained Variance')
            plt.grid(True)
            plt.savefig(os.path.join(output_dir, 'latent_pca_variance.png'), dpi=300)
            plt.close()
        
    except ImportError:
        print("sklearn not installed. Cannot create PCA visualization.")

def plot_latent_traversal(model, device, output_dir, n_dims=8, n_steps=10, range_val=3.0):
    """
    Create visualizations of traversals through the latent space
    
    Args:
        model: Trained VAE model
        device: Device to run model on
        output_dir: Directory to save figures
        n_dims: Number of dimensions to traverse (starting from first dimension)
        n_steps: Number of steps in each traversal
        range_val: Range of values for traversal (from -range_val to +range_val)
    """
    model.eval()
    
    # Limit to available dimensions
    n_dims = min(n_dims, model.latent_dim)
    
    # Create figure
    fig, axes = plt.subplots(n_dims, n_steps, figsize=(n_steps, n_dims))
    fig.subplots_adjust(hspace=0.1, wspace=0.1)
    
    # For each dimension
    for dim in range(n_dims):
        # Create values for traversal
        values = np.linspace(-range_val, range_val, n_steps)
        
        # For each value
        for i, val in enumerate(values):
            # Create a zero vector
            z = torch.zeros(1, model.latent_dim, device=device)
            
            # Set the current dimension to the traversal value
            z[0, dim] = val
            
            # Generate image
            with torch.no_grad():
                image = model.decode(z)
            
            # Display image
            if n_dims > 1:
                ax = axes[dim, i]
            else:
                ax = axes[i]
                
            ax.imshow(image[0, 0].cpu().numpy(), cmap='gray')
            ax.axis('off')
            
            # Add value as text for the first and last columns
            if i == 0:
                ax.set_title(f"dim{dim+1}={val:.1f}")
            elif i == n_steps - 1:
                ax.set_title(f"{val:.1f}")
    
    plt.suptitle("Latent Space Traversal")
    plt.savefig(os.path.join(output_dir, 'latent_traversal.png'), dpi=300)
    plt.close()

def plot_latent_heatmap(model, dataloader, device, output_dir):
    """
    Create a heatmap showing activation patterns across latent dimensions
    
    Args:
        model: Trained VAE model
        dataloader: DataLoader containing the dataset
        device: Device to run model on
        output_dir: Directory to save figures
    """
    model.eval()
    
    # Store mean activations
    all_mus = []
    
    # Collect latent means
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            mu, _ = model.encode(batch)
            all_mus.append(mu.cpu().numpy())
    
    # Concatenate all batches
    all_mus = np.vstack(all_mus)
    
    # Create correlation matrix
    corr_matrix = np.corrcoef(all_mus.T)
    
    # Plot correlation heatmap
    plt.figure(figsize=(10, 8))
    plt.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar(label='Correlation')
    plt.title('Correlation Between Latent Dimensions')
    plt.xlabel('Latent Dimension')
    plt.ylabel('Latent Dimension')
    
    # Add grid
    n_dims = corr_matrix.shape[0]
    plt.xticks(range(n_dims))
    plt.yticks(range(n_dims))
    plt.grid(False)
    
    plt.savefig(os.path.join(output_dir, 'latent_correlation.png'), dpi=300)
    plt.close()
    
    # Plot activation patterns
    plt.figure(figsize=(12, 8))
    
    # Limit to first 100 samples for visibility
    n_samples = min(100, all_mus.shape[0])
    n_dims = min(20, all_mus.shape[1])  # Limit to first 20 dimensions
    
    plt.imshow(all_mus[:n_samples, :n_dims], aspect='auto', cmap='viridis')
    plt.colorbar(label='Activation')
    plt.xlabel('Latent Dimension')
    plt.ylabel('Sample')
    plt.title(f'Latent Space Activations (First {n_samples} Samples)')
    
    plt.savefig(os.path.join(output_dir, 'latent_activations.png'), dpi=300)
    plt.close()