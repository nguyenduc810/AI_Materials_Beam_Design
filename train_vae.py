import os
import torch
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import argparse
from datetime import datetime
from model.vae import *
# Import our modules
from ultis import *
import wandb

import torch
import torch.nn as nn
import math

from data_preparation import prepare_dataset, visualize_batch

def cyclical_annealing(epoch, cycle_length=50, min_beta=0.0, max_beta=1.0):
    # Calculate cycle position
    cycle_position = (epoch % cycle_length) / cycle_length
    
    # Linear increase in first half of cycle
    # if cycle_position < 0.8:
    # beta = min_beta + (max_beta - min_beta) * (2.0 * cycle_position)
    # else:
        # beta = max_beta
    beta = min_beta + (max_beta - min_beta) * cycle_position
    return beta

def warm_restart_annealing(t, T_0=20, T_mult=2):
    """
    Warm restart annealing với chu kỳ tăng dần
    
    Args:
        t: Bước thời gian hiện tại
        T: Tổng số bước thời gian
        T_0: Độ dài chu kỳ ban đầu
        T_mult: Hệ số nhân chu kỳ
    
    Returns:
        gamma: Hệ số annealing
    """
    cycle_idx = 0
    cycle_length = T_0
    restart_point = 0
    
    # Tìm chu kỳ hiện tại
    while restart_point + cycle_length < t:
        restart_point += cycle_length
        cycle_idx += 1
        cycle_length *= T_mult
    
    # Tính vị trí trong chu kỳ hiện tại
    cycle_progress = (t - restart_point) / cycle_length
    return 0.5 * (1 + math.cos(math.pi * cycle_progress))

def train_model_improved(args):
    # Initialize wandb
    wandb_run = wandb.init(
        project="beam-design-vae",
        name=f"improved_vae_{args.latent_dim}d_beta{args.beta}",
        config={
            "model": "ImprovedVAE",
            "latent_dim": args.latent_dim,
            "beta": args.beta,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "scheduler": args.lr_scheduler,
            "epochs": args.epochs,
            "weight_decay": args.weight_decay,
            "image_size": f"{args.img_height}x{args.img_width}",
        }
    )
    
    # Set device
    device = torch.device(f'cuda:{args.device_id}' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    data = prepare_dataset(
        root_dir=args.data_dir,
        image_size=(args.img_height, args.img_width),
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio
    )
    
    train_loader = data['train_loader']
    val_loader = data['val_loader']
    
    # Create model instance - sử dụng ImprovedVAE
    input_shape = (args.img_height, args.img_width)
    # print(input_shape)
    # model = ImprovedVAE(input_shape, args.latent_dim).to(device)
    model = FlexibleVAE(input_shape, args.latent_dim).to(device)
    
    # Log model architecture to wandb
    wandb.watch(model, log="all", log_freq=100)
    
    # Create optimizer with weight decay để giảm overfitting
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    if args.lr_scheduler == 'step':
        # Step decay - reduces learning rate by gamma every step_size epochs
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=args.lr_step_size, gamma=args.lr_gamma)
        
    elif args.lr_scheduler == 'exponential':
        # Exponential decay - reduces learning rate by gamma every epoch
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=args.lr_gamma)
        
    elif args.lr_scheduler == 'cosine':
        # Cosine annealing - smoothly reduces learning rate following a cosine curve
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.lr_min)
        
    elif args.lr_scheduler == 'plateau':
        # Reduce on plateau - reduces learning rate when validation loss plateaus
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=args.lr_gamma, 
            patience=args.lr_patience, min_lr=args.lr_min)
        
    # In the train_model_improved function, modify the cyclic scheduler initialization:
    elif args.lr_scheduler == 'cyclic':
        # Cyclic learning rate - cycles between base_lr and max_lr
        # Disable cycle_momentum since AdamW doesn't support momentum parameter
        scheduler = torch.optim.lr_scheduler.CyclicLR(
            optimizer, base_lr=args.lr_min, max_lr=args.learning_rate,
            step_size_up=args.lr_step_size * len(train_loader), 
            mode='triangular2',
            cycle_momentum=False  # Add this line to fix the error
        )
        
    elif args.lr_scheduler == 'one_cycle':
        # One cycle policy - uses a single cycle with cosine annealing
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=args.learning_rate,
            steps_per_epoch=len(train_loader), epochs=args.epochs)
        
    else:
        scheduler = None
    # Early stopping setup
    patience = 40
    early_stop_counter = 0
    
    # Training loop
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    for epoch in range(args.epochs):
        # Tính beta hiện tại với KL annealing
        if args.annealing_type == 'cyclic':
            current_beta = cyclical_annealing(epoch, cycle_length=20, min_beta=0.0, max_beta=args.beta)
        elif args.annealing_type == 'warm_restart':
            factor = warm_restart_annealing(epoch, T_0=10, T_mult=1.5)
            current_beta = args.beta *(1- factor)
        else:
            current_beta = args.beta

        
        print(f"Epoch {epoch+1}/{args.epochs}, Beta: {current_beta:.4f}")
        
        # Training
        model.train()
        train_loss = 0
        recon_loss_sum = 0
        kl_loss_sum = 0
        
        with tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]") as t:
            for batch_idx, data in enumerate(t):
                data = data.to(device)
                
                optimizer.zero_grad()
                recon_batch, mu, logvar = model(data)
                
                # Normalized loss - chia cho batch size để ổn định quá trình huấn luyện
                batch_size = data.size(0)
                loss, recon_loss, kl_loss = model.loss_function(
                    recon_batch, data, mu, logvar, current_beta
                )
                
                # Normalize loss
                normalized_loss = loss / batch_size
                normalized_loss.backward()
                
                # Gradient clipping để tránh exploding gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                train_loss += loss.item()
                recon_loss_sum += recon_loss.item()
                kl_loss_sum += kl_loss.item()
                
                # Log training batch metrics to wandb
                if batch_idx % 10 == 0:  # Log every 10 batches to avoid too many data points
                    wandb.log({
                        "batch/train_loss": loss.item() / batch_size,
                        "batch/train_recon_loss": recon_loss.item() / batch_size,
                        "batch/train_kl_loss": kl_loss.item() / batch_size,
                        "batch/beta": current_beta,
                        "batch": epoch * len(train_loader) + batch_idx
                    })
                
                # Update progress bar
                t.set_postfix(
                    loss=f"{loss.item()/batch_size:.4f}",
                    recon=f"{recon_loss.item()/batch_size:.4f}",
                    kl=f"{kl_loss.item()/batch_size:.4f}"
                )
        
        avg_train_loss = train_loss / len(train_loader.dataset)
        avg_train_recon_loss = recon_loss_sum / len(train_loader.dataset)
        avg_train_kl_loss = kl_loss_sum / len(train_loader.dataset)
        train_losses.append(avg_train_loss)
        if args.lr_scheduler == 'plateau':
            scheduler.step(avg_val_loss)
        elif args.lr_scheduler in ['step', 'exponential', 'cosine']:
            scheduler.step()
        
        # Validation
        model.eval()
        val_loss = 0
        val_recon_loss = 0
        val_kl_loss = 0
        
        # Only visualize latent distribution periodically to avoid slowing down training
        if epoch % 10 == 0:
            print("Visualizing latent distribution...")
            latent_dir = './latent_analysis'
            latent_fig = visualize_latent_distribution(model, val_loader, device, latent_dir, 
                                   n_samples=50, plot_type='scatter', return_fig=True)
            if latent_fig:
                wandb.log({"latent_distribution": wandb.Image(latent_fig)})
        
        with torch.no_grad():
            with tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Val]") as t:
                for data in t:
                    data = data.to(device)
                    batch_size = data.size(0)
                    
                    recon_batch, mu, logvar = model(data)
                    batch_loss, recon_loss, kl_loss = model.loss_function(
                        recon_batch, data, mu, logvar, current_beta
                    )
                    
                    val_loss += batch_loss.item()
                    # val_loss = val_loss+ recon_loss.item() +current_beta*kl_loss.item()
                    val_recon_loss += recon_loss.item()
                    val_kl_loss += kl_loss.item()
        
        avg_val_loss = val_loss / len(val_loader.dataset)
        avg_val_recon_loss = val_recon_loss / len(val_loader.dataset)
        avg_val_kl_loss = val_kl_loss / len(val_loader.dataset)
        val_losses.append(avg_val_loss)
        
        # Log epoch metrics to wandb
        wandb.log({
            "epoch": epoch,
            "train/loss": avg_train_loss,
            "train/recon_loss": avg_train_recon_loss,
            "train/kl_loss": avg_train_kl_loss,
            "val/loss": avg_val_loss,
            "val/recon_loss": avg_val_recon_loss,
            "val/kl_loss": avg_val_kl_loss,
            "beta": current_beta,
            "lr": optimizer.param_groups[0]['lr']
        })
        
        # Log example reconstructions to wandb
        if epoch % 5 == 0:  # Log reconstructions every 5 epochs
            example_data = next(iter(val_loader))[:8].to(device)
            with torch.no_grad():
                recon_data, _, _ = model(example_data)
            
            # Create a grid of original vs reconstructed images
            reconstruction_fig = plt.figure(figsize=(12, 6))
            for i in range(4):
                # Original images
                plt.subplot(2, 8, i+1)
                plt.imshow(example_data[i][0].cpu(), cmap='gray')
                plt.axis('off')
                
                plt.subplot(2, 8, i+5)
                plt.imshow(example_data[i+4][0].cpu(), cmap='gray')
                plt.axis('off')
                
                # Reconstructions
                plt.subplot(2, 8, i+9)
                plt.imshow(recon_data[i][0].cpu().detach(), cmap='gray')
                plt.axis('off')
                
                plt.subplot(2, 8, i+13)
                plt.imshow(recon_data[i+4][0].cpu().detach(), cmap='gray')
                plt.axis('off')
            
            wandb.log({"reconstructions": wandb.Image(reconstruction_fig)})
            plt.close(reconstruction_fig)
        
        # Print stats
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"  Train Loss: {avg_train_loss:.4f} (Recon: {avg_train_recon_loss:.4f}, "
              f"KL: {avg_train_kl_loss:.4f})")
        print(f"  Val Loss: {avg_val_loss:.4f} (Recon: {avg_val_recon_loss:.4f}, "
              f"KL: {avg_val_kl_loss:.4f})")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            early_stop_counter = 0
            print(f"  Saving best model with validation loss: {best_val_loss:.4f}")
            
            # Create output directory if it doesn't exist
            os.makedirs(args.output_dir, exist_ok=True)
            
            # Save model
            model_path = os.path.join(args.output_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'train_loss': avg_train_loss,
                'args': vars(args)
            }, model_path)
            
            # Log best model artifact
            wandb.save(model_path)
            wandb.run.summary["best_val_loss"] = best_val_loss
            wandb.run.summary["best_epoch"] = epoch
        else:
            early_stop_counter += 1
            
        # Early stopping
        if early_stop_counter >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs")
            wandb.run.summary["early_stopped"] = True
            wandb.run.summary["total_epochs"] = epoch + 1
            break
    
    # Save final model
    final_model_path = os.path.join(args.output_dir, 'final_model.pth')
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': avg_val_loss,
        'train_loss': avg_train_loss,
        'args': vars(args)
    }, final_model_path)
    wandb.save(final_model_path)
    
    # Plot training and validation loss
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training loss')
    plt.plot(val_losses, label='Validation loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    loss_plot_path = os.path.join(args.output_dir, 'loss_plot.png')
    plt.savefig(loss_plot_path)
    plt.close()
    wandb.log({"loss_curve": wandb.Image(loss_plot_path)})
    
    # Visualize reconstructions và latent space (giữ nguyên code cũ)
    recon_fig = visualize_reconstructions(model, val_loader, device, args.output_dir, return_fig=True)
    if recon_fig:
        wandb.log({"final_reconstructions": wandb.Image(recon_fig)})
    
    latent_fig = visualize_latent_space(model, device, args.output_dir, return_fig=True)
    if latent_fig:
        wandb.log({"latent_space": wandb.Image(latent_fig)})
    
    # Close wandb run
    wandb.finish()
    
    return model, train_losses, val_losses
def train_model(args):
    # Set device
    device = torch.device(f'cuda:{args.device_id}' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    data = prepare_dataset(
        root_dir=args.data_dir,
        image_size=(args.img_height, args.img_width),
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio
    )
    
    train_loader = data['train_loader']
    val_loader = data['val_loader']
    
    # Create model instance
    input_shape = (args.img_height, args.img_width)
    model = VAE(input_shape, args.latent_dim).to(device)
    
    # Create optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    
    # Training loop
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    for epoch in range(args.epochs):
        # Training
        model.train()
        train_loss = 0
        recon_loss_sum = 0
        kl_loss_sum = 0
        
        with tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]") as t:
            for batch_idx, data in enumerate(t):
                data = data.to(device)
                
                optimizer.zero_grad()
                recon_batch, mu, logvar = model(data)
                
                loss, recon_loss, kl_loss = model.loss_function(
                    recon_batch, data, mu, logvar, args.beta
                )
                
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                recon_loss_sum += recon_loss.item()
                kl_loss_sum += kl_loss.item()
                
                # Update progress bar
                t.set_postfix(loss=f"{loss.item()/len(data):.4f}")
        
        avg_train_loss = train_loss / len(train_loader.dataset)
        train_losses.append(avg_train_loss)
        
        # Validation
        model.eval()
        val_loss = 0
        val_recon_loss = 0
        val_kl_loss = 0
        
        with torch.no_grad():
            with tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Val]") as t:
                for data in t:
                    data = data.to(device)
                    
                    recon_batch, mu, logvar = model(data)
                    batch_loss, recon_loss, kl_loss = model.loss_function(
                        recon_batch, data, mu, logvar, args.beta
                    )
                    
                    val_loss += batch_loss.item()
                    val_recon_loss += recon_loss.item()
                    val_kl_loss += kl_loss.item()
        
        avg_val_loss = val_loss / len(val_loader.dataset)
        val_losses.append(avg_val_loss)
        
        # Print stats
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"  Train Loss: {avg_train_loss:.4f} (Recon: {recon_loss_sum/len(train_loader.dataset):.4f}, "
              f"KL: {kl_loss_sum/len(train_loader.dataset):.4f})")
        print(f"  Val Loss: {avg_val_loss:.4f} (Recon: {val_recon_loss/len(val_loader.dataset):.4f}, "
              f"KL: {val_kl_loss/len(val_loader.dataset):.4f})")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            print(f"  Saving best model with validation loss: {best_val_loss:.4f}")
            
            # Create output directory if it doesn't exist
            os.makedirs(args.output_dir, exist_ok=True)
            
            # Save model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'train_loss': avg_train_loss,
                'args': vars(args)
            }, os.path.join(args.output_dir, 'best_model.pth'))
    
    # Save final model
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': avg_val_loss,
        'train_loss': avg_train_loss,
        'args': vars(args)
    }, os.path.join(args.output_dir, 'final_model.pth'))
    
    # Plot training and validation loss
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training loss')
    plt.plot(val_losses, label='Validation loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.savefig(os.path.join(args.output_dir, 'loss_plot.png'))
    
    # Visualize some reconstructions
    visualize_reconstructions(model, val_loader, device, args.output_dir)
    
    # Generate samples from the latent space
    visualize_latent_space(model, device, args.output_dir)
    
    return model, train_losses, val_losses

def visualize_reconstructions(model, dataloader, device, output_dir, num_images=10, return_fig=False):
    """Visualize original images and their reconstructions"""
    model.eval()
    
    # Get a batch of data
    dataiter = iter(dataloader)
    images = next(dataiter)
    
    # Select a few images
    images = images[:num_images].to(device)
    
    # Get reconstructions
    with torch.no_grad():
        reconstructions, _, _ = model(images)
    
    # Plot the results
    fig, axes = plt.subplots(2, num_images, figsize=(num_images*2, 4))
    
    for i in range(num_images):
        # Original
        axes[0, i].imshow(images[i][0].cpu(), cmap='gray')
        axes[0, i].set_title("Original")
        axes[0, i].axis('off')
        
        # Reconstruction
        axes[1, i].imshow(reconstructions[i][0].cpu(), cmap='gray')
        axes[1, i].set_title("Reconstruction")
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'reconstructions.png'))
    
    if return_fig:
        return fig
    
    plt.close(fig)

def visualize_latent_space(model, device, output_dir, num_samples=10, return_fig=False):
    """Visualize samples from the latent space"""
    model.eval()
    
    # Sample from a grid in latent space
    if model.latent_dim >= 2:
        z = torch.randn(num_samples * num_samples, model.latent_dim, device=device)
        
        # Generate images
        with torch.no_grad():
            samples = model.decode(z)
        
        # Plot
        fig, axes = plt.subplots(num_samples, num_samples, figsize=(num_samples*2, num_samples*2))
        
        for i in range(num_samples):
            for j in range(num_samples):
                idx = i * num_samples + j
                ax = axes[i, j] if num_samples > 1 else axes
                ax.imshow(samples[idx][0].cpu(), cmap='gray')
                ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'latent_samples.png'))
        
        if return_fig:
            return fig
        
        plt.close(fig)
    else:
        # For 1D latent spaces
        z = torch.linspace(-3, 3, num_samples, device=device).unsqueeze(1)
        
        with torch.no_grad():
            samples = model.decode(z)
        
        fig, axes = plt.subplots(1, num_samples, figsize=(num_samples*2, 2))
        for i in range(num_samples):
            axes[i].imshow(samples[i][0].cpu(), cmap='gray')
            axes[i].set_title(f"z={z[i].item():.1f}")
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'latent_samples.png'))
        
        if return_fig:
            return fig
        
        plt.close(fig)
def visualize_latent_distribution(model, dataloader, device, output_dir, n_samples=1000, plot_type='scatter', return_fig=False):
    """Visualize the distribution of latent vectors"""
    model.eval()
    
    # Collect latent vectors
    latent_vectors = []
    labels = []
    
    with torch.no_grad():
        for i, data in enumerate(dataloader):
            if len(latent_vectors) * data.size(0) >= n_samples:
                break
                
            data = data.to(device)
            mu, logvar = model.encode(data)
            z = model.reparameterize(mu, logvar)
            
            latent_vectors.append(z.cpu().numpy())
    
    latent_vectors = np.vstack(latent_vectors)
    if len(latent_vectors) > n_samples:
        latent_vectors = latent_vectors[:n_samples]
    
    # Create directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Different visualizations based on latent dimension
    fig = plt.figure(figsize=(10, 8))
    
    if model.latent_dim == 2:
        # Direct 2D scatter plot
        plt.scatter(latent_vectors[:, 0], latent_vectors[:, 1], alpha=0.5, s=10)
        plt.xlabel('Latent Dim 1')
        plt.ylabel('Latent Dim 2')
        plt.title('2D Latent Space')
        
    elif model.latent_dim > 2:
        if plot_type == 'scatter':
            # Use PCA to reduce dimensions for visualization
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2)
            latent_2d = pca.fit_transform(latent_vectors)
            
            plt.scatter(latent_2d[:, 0], latent_2d[:, 1], alpha=0.5, s=10)
            plt.xlabel('PCA Component 1')
            plt.ylabel('PCA Component 2')
            plt.title(f'PCA of {model.latent_dim}D Latent Space')
            
        elif plot_type == 'hist':
            # Plot histogram of first few dimensions
            dims_to_plot = min(model.latent_dim, 6)
            for i in range(dims_to_plot):
                plt.hist(latent_vectors[:, i], bins=30, alpha=0.6, label=f'Dim {i+1}')
            plt.legend()
            plt.xlabel('Latent Value')
            plt.ylabel('Count')
            plt.title('Histograms of Latent Dimensions')
            
    else:  # 1D case
        plt.hist(latent_vectors.flatten(), bins=30)
        plt.xlabel('Latent Value')
        plt.ylabel('Count')
        plt.title('1D Latent Space Distribution')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'latent_distribution.png'))
    
    if return_fig:
        return fig
        
    plt.close(fig)
def generate_from_random_vectors(model, device, output_dir, num_samples=25, latent_dim=None):
    """
    Generate beam designs from random latent vectors and save as a figure
    
    Args:
        model: Trained VAE model
        device: Device to run model on (CPU or GPU)
        output_dir: Directory to save the figure
        num_samples: Number of samples to generate (will be arranged in a grid)
        latent_dim: Dimension of latent vectors (if None, use model's latent_dim)
    """
    model.eval()
    
    # Use model's latent dimension if not specified
    if latent_dim is None:
        latent_dim = model.latent_dim
    
    # Create a grid layout
    grid_size = int(np.sqrt(num_samples))
    if grid_size**2 < num_samples:
        grid_size += 1
    
    # Generate random latent vectors
    z = 10*torch.randn(grid_size**2, latent_dim, device=device) - 5
    
    # Generate samples
    with torch.no_grad():
        samples = model.decode(z)
    
    # Plot samples in a grid
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    
    for i in range(grid_size):
        for j in range(grid_size):
            idx = i * grid_size + j
            if idx < len(samples):
                if grid_size > 1:
                    axes[i, j].imshow(samples[idx][0].cpu(), cmap='gray')
                    axes[i, j].axis('off')
                else:
                    axes[j].imshow(samples[idx][0].cpu(), cmap='gray')
                    axes[j].axis('off')
            else:
                if grid_size > 1:
                    axes[i, j].axis('off')
                else:
                    axes[j].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'random_latent_samples.png'), dpi=300)
    plt.close(fig)
    
    return samples


def main():
    parser = argparse.ArgumentParser(description='Train VAE for beam design')
    
    # Data parameters
    parser.add_argument('--data-dir', type=str, default='/home/ubuntu/shared/duc.nm/beam_design/data',
                        help='Directory containing image data')
    parser.add_argument('--output-dir', type=str, default='./output',
                        help='Directory to save models and results')
    parser.add_argument('--img-height', type=int, default=256,
                        help='Image height')
    parser.add_argument('--img-width', type=int, default=256,
                        help='Image width')
    parser.add_argument('--val-ratio', type=float, default=0.2,
                        help='Validation data ratio')
    parser.add_argument('--test-ratio', type=float, default=0.1,
                        help='Test data ratio')
    
    # Model parameters - điều chỉnh các tham số mặc định
    parser.add_argument('--latent-dim', type=int, default= 32,  # Tăng kích thước không gian tiềm ẩn
                        help='Dimension of latent space')
    parser.add_argument('--beta', type=float, default = 5,  # Giảm trọng số KL loss
                        help='Weight for KL divergence term')
    parser.add_argument('--annealing_type', type=str, default='cyclic', help='Type of annealing for beta: cyclic, warm_restart')
    
    # Training parameters
    parser.add_argument('--batch-size', type=int, default=64,  # Tăng batch size
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=300,  # Giảm số epochs
                        help='Number of epochs')
    parser.add_argument('--learning-rate', type=float, default=1e-4,  # Điều chỉnh learning rate
                        help='Learning rate')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='Disable CUDA training')
    parser.add_argument('--device_id', type=str, default='5',
                        help='Device to run model on (CPU or GPU)')
    
    # Thêm các tham số mới
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                        help='Weight decay for regularization')
    parser.add_argument('--capacity', type=float, default=0.0,
                        help='Capacity parameter for KL divergence')
    # parser.add_argument('--improved', action='store_true', default=True,
    #                     help='Use improved training method')
    parser.add_argument('--method', type=str, choices=['basic', 'improved'], default='improved',
                        help='Training method to use (basic, improved)')
    
    parser.add_argument('--wandb-project', type=str, default='beam-design-vae',
                        help='WandB project name')
    parser.add_argument('--wandb-entity', type=str, default=None,
                        help='WandB entity name')
    parser.add_argument('--no-wandb', action='store_true', default=False,
                        help='Disable WandB logging')
    
    parser.add_argument('--lr-scheduler', type=str, default=None,
                        choices=['step', 'exponential', 'cosine', 'plateau', 'cyclic', 'one_cycle'],
                        help='Learning rate scheduler type')
    parser.add_argument('--lr-step-size', type=int, default=30,
                        help='Step size for step and cyclic schedulers')
    parser.add_argument('--lr-gamma', type=float, default=0.1,
                        help='Decay factor for step, exponential, and plateau schedulers')
    parser.add_argument('--lr-patience', type=int, default=10,
                        help='Patience for plateau scheduler')
    parser.add_argument('--lr-min', type=float, default=1e-6,
                        help='Minimum learning rate for cosine, plateau, and cyclic schedulers')

    
    
    args = parser.parse_args()
    
    # Create timestamp subfolder in output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    args.output_dir = os.path.join(args.output_dir, f'run_{timestamp}')
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save arguments
    with open(os.path.join(args.output_dir, 'args.txt'), 'w') as f:
        for arg, value in vars(args).items():
            f.write(f"{arg}: {value}\n")
    

    if args.method == 'improved':
        model, train_losses, val_losses = train_model_improved(args)
    else:
        model, train_losses, val_losses = train_model(args)
    
    print(f"Training completed. Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()