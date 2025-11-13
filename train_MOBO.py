import torch
from momentProblem import * 
from model.psl_model import ParetoSetModel
import os
import torch
import argparse
import matplotlib.pyplot as plt
from model.vae import *
from datetime import datetime
import pandas as pd

# from momentProblem import MomentOfAreaProblem
from momentProblem import MomentOfAreaProblem
from mobo.gp_model.gaussian_process import GaussianProcess

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import glob

from SVGD.moosvgd import get_gradient
from torch.autograd import Variable


def load_existing_pareto_front(csv_path, density_col='density', moment_col='polar_moment'):
    """
    Load existing Pareto front from CSV file
    
    Args:
        csv_path: Path to CSV file containing Pareto front data
        density_col: Name of the density column (default: 'density')
        moment_col: Name of the polar moment column (default: 'polar_moment')
        
    Returns:
        numpy array of shape (n_points, 2) with [density, polar_moment] values
        or None if file doesn't exist or error occurs
    """
    try:
        if not os.path.exists(csv_path):
            print(f"Warning: CSV file not found at {csv_path}")
            return None
        
        # Read CSV file with low_memory=False to avoid dtype warning
        # na_values parameter treats 'n.a.' as missing values
        print(f"Reading CSV file: {csv_path}")
        df = pd.read_csv(csv_path, low_memory=False, na_values=['n.a.', 'N.A.', 'na', 'NA', ''])
        
        # Check if columns exist
        if density_col not in df.columns or moment_col not in df.columns:
            print(f"Error: Required columns '{density_col}' and/or '{moment_col}' not found in CSV")
            print(f"Available columns: {df.columns.tolist()}")
            return None
        
        # Extract the two columns and convert to numeric, coercing errors to NaN
        density_data = pd.to_numeric(df[density_col], errors='coerce')
        moment_data = pd.to_numeric(df[moment_col], errors='coerce')
        
        # Create dataframe with both columns
        pf_df = pd.DataFrame({
            'density': density_data,
            'moment': moment_data
        })
        
        # Count initial rows
        initial_rows = len(pf_df)
        
        # Remove rows with NaN values (non-numeric, missing data, or 'n.a.')
        pf_df = pf_df.dropna()
        
        # Report if any rows were dropped
        dropped_rows = initial_rows - len(pf_df)
        if dropped_rows > 0:
            print(f"Info: Dropped {dropped_rows} rows with non-numeric, missing, or 'n.a.' values")
        
        if len(pf_df) == 0:
            print(f"Error: No valid numeric data found in columns '{density_col}' and '{moment_col}'")
            return None
        
        # Convert to numpy array
        pf_existing = pf_df.values
        
        print(f"Successfully loaded {len(pf_existing)} valid Pareto front points")
        print(f"  Density range: [{pf_existing[:, 0].min():.6f}, {pf_existing[:, 0].max():.6f}]")
        print(f"  Moment range: [{pf_existing[:, 1].min():.6f}, {pf_existing[:, 1].max():.6f}]")
        
        return pf_existing
        
    except Exception as e:
        print(f"Error loading Pareto front from CSV: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def create_output_dirs(base_dir):
    """
    Create organized directory structure for outputs
    
    Args:
        base_dir: Base directory for all outputs
        
    Returns:
        Dictionary containing paths to all subdirectories
    """
    # Create timestamp for unique run identification
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(base_dir, f'run_{timestamp}')
    
    # Create subdirectories
    dirs = {
        'run': run_dir,
        'initial_images': os.path.join(run_dir, 'initial_images'),
        'iteration_images': os.path.join(run_dir, 'iteration_images'),
        'models': os.path.join(run_dir, 'models'),
        'data': os.path.join(run_dir, 'data'),
        'plots': os.path.join(run_dir, 'plots'),
        'logs': os.path.join(run_dir, 'logs')
    }
    
    # Create all directories
    for dir_path in dirs.values():
        os.makedirs(dir_path, exist_ok=True)
    
    print(f"Created output directories in: {run_dir}")
    return dirs

def load_model(model_path, device):
    """
    Load a trained VAE model from checkpoint
    
    Args:
        model_path: Path to the model checkpoint (.pth file)
        device: Device to load the model onto
        
    Returns:
        Loaded VAE model
    """
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    
    # Get model arguments from checkpoint
    args = checkpoint['args']
    
    # Create model with same architecture
    input_shape = (args['img_height'], args['img_width'])
    model = FlexibleVAE(input_shape, args['latent_dim']).to(device)
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"Loaded model from {model_path}")
    print(f"  Epoch: {checkpoint['epoch']}")
    print(f"  Validation Loss: {checkpoint['val_loss']:.4f}")
    print(f"  Latent Dimension: {args['latent_dim']}")
    
    return model, args

def gen_img(model, z):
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
    # Generate samples
    with torch.no_grad():
        samples = model.decode(z)
    return samples

def min_max_normalize(x, min_val, max_val):
    if max_val == min_val:
        raise ValueError("max_val and min_val cannot be equal")
    return (x - min_val) / (max_val - min_val)

def plot_pareto_front(Y_numpy, pf_existing_numpy=None, output_path='', title="Pareto Front"):
    """
    Plot and save the Pareto front
    
    Args:
        Y_numpy: Array of objective values for current iteration
        pf_existing_numpy: Optional array of existing Pareto front points to overlay
        output_path: Path to save the plot
        title: Plot title
    """
    plt.figure(figsize=(10, 8))
    
    # Plot current points
    plt.scatter(Y_numpy[:, 0], Y_numpy[:, 1], alpha=0.6, s=50, 
                c='blue', label='Current Points', edgecolors='black', linewidth=0.5)
    
    # Plot existing Pareto front if provided
    if pf_existing_numpy is not None and len(pf_existing_numpy) > 0:
        plt.scatter(pf_existing_numpy[:, 0], pf_existing_numpy[:, 1], 
                   alpha=0.8, s=70, c='red', marker='^', 
                   label='Existing Pareto Front', edgecolors='darkred', linewidth=0.5)
    
    plt.xlabel('Density Loss', fontsize=12)
    plt.ylabel('Polar Moment', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to: {output_path}")
    
    plt.close()

def save_training_log(log_file, iteration, epoch, loss, density_loss, moment_loss):
    """
    Save training logs to file
    
    Args:
        log_file: Path to log file
        iteration: Current iteration number
        epoch: Current epoch number
        loss: Total loss value
        density_loss: Density loss value
        moment_loss: Moment loss value
    """
    with open(log_file, 'a') as f:
        f.write(f"Iteration {iteration}, Epoch {epoch}, Loss: {loss:.4f}, "
                f"Density: {density_loss:.4f}, Moment: {moment_loss:.4f}\n")

def train_moo_model(args, model, model_decoder, optimizer, scalar, device, output_dirs, pf_existing=None, num_epochs=1000):
    """
    Train the MOO model on the provided dataset.

    Args:
        model: The Pareto Set model to train.
        train_loader: DataLoader for the training dataset.
        optimizer: Optimizer for training.
        criterion: Loss function.
        device: Device to run the model on (CPU or GPU).
        output_dirs: Dictionary containing output directory paths
        num_epochs: Number of epochs to train for.

    Returns:
        Trained model.
    """
    model.train()
    n_obj = model.n_obj
    
    # Create log file
    log_file = os.path.join(output_dirs['logs'], 'training_log.txt')
    with open(log_file, 'w') as f:
        f.write(f"Training started at {datetime.now()}\n")
        f.write(f"Scalar: {scalar}, Use SVH: {args.use_svh}\n")
        f.write("="*80 + "\n\n")

    # Generate initial random images
    init_x = 6*torch.rand(50, 32).to(device) - 3
    imgs = gen_img(model_decoder, init_x.float())

    Y = []
    Y_numpy = []
    for i in range(imgs.shape[0]):
        img = imgs[i].squeeze(0)
        
        # Save initial images
        img_np = img.detach().cpu().numpy()
        img_scaled = (img_np * 255).astype(np.uint8)
        Image.fromarray(img_scaled, mode='L').save(
            os.path.join(output_dirs['initial_images'], f'initial_{i:03d}.png'))

        problem = MomentOfAreaProblem(image_array=img.detach().cpu().numpy(), image_size=(64, 64))
        results = problem.solve()
        density_loss = results['density']
        moment_loss = results['polar_moment']
        
        Y_numpy.append([density_loss, moment_loss])
        density_loss = min_max_normalize(density_loss, 0.317562, 0.511147)
        moment_loss = min_max_normalize(moment_loss, 0.031346, 0.037047)
        Y.append([density_loss, moment_loss])
        
    Y_numpy = np.stack(Y_numpy, axis=0)
    
    # Save initial Y values
    np.save(os.path.join(output_dirs['data'], 'initial_Y.npy'), Y_numpy)
    
    # Plot initial Pareto front
    plot_pareto_front(Y_numpy, 
                     pf_existing_numpy=pf_existing,
                     output_path=os.path.join(output_dirs['plots'], 'initial_pareto_front.png'),
                     title="Initial Pareto Front")
    
    Y = torch.tensor(Y).float().to(device)
    print(f"Initial Y shape: {Y.shape}")

    # Training loop
    for i_run in range(15):
        print(f'\n{"="*80}')
        print(f'Training iteration {i_run + 1}/15')
        print(f'{"="*80}')
        
        # Create iteration-specific directory
        iter_dir = os.path.join(output_dirs['iteration_images'], f'iteration_{i_run:02d}')
        os.makedirs(iter_dir, exist_ok=True)
        
        print('Training surrogate model...')
        surrogate_model = GaussianProcess(X=init_x, y=Y, training_iters=300, 
                                         n_var=32, n_obj=2, nu=2.5, device=device)
        surrogate_model.fit(init_x, Y)

        params = list(model.parameters())
        print('Training MOO model...')
        
        for epoch in range(num_epochs):
            model.train()
            total_loss = 0.0
            alpha = np.ones(n_obj)
            pref = np.random.dirichlet(alpha, 4)
            pref_vec = torch.tensor(pref).to(device).float() 

            x = model(pref_vec).float()
            mean, std = surrogate_model.predict(x)      
            mean = torch.stack(mean)
            std = torch.stack(std)
            
            value = mean - std  
            if scalar == 'ls':
                loss = pref_vec[0][0] * value[0] - pref_vec[0][1] * value[1]
            elif scalar == 'tch':
                loss = torch.max(torch.stack([pref_vec[0][0] * value[0], pref_vec[0][1] * value[1]]))
            
            if args.use_svh:
                grad = []
                for idx, loss_ in enumerate(loss):
                    grad_ = []
                    loss_.backward(retain_graph=True)
                    for i, param in enumerate(params):
                        grad_.append(Variable(param.grad.data.clone().flatten(), requires_grad=False))
                        param.grad.zero_()
                    grad.append(torch.cat(grad_, dim=0))
                grad = torch.stack(grad, dim=0)
                grad_1 = grad
                grad_2 = None
                optimizer.zero_grad()
                value = value.T
                grad = get_gradient(grad_1=grad_1, inputs=params, losses=value, 
                                  alpha=0.5, c=1, grad_2=grad_2)
                grad = torch.sum(grad, dim=0)

                idx = 0
                for i, param in enumerate(params):
                    param.grad.data = grad[idx:idx+param.numel()].reshape(param.shape)
                    idx += param.numel()
                optimizer.step()
            else:
                loss = torch.sum(loss)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            # Log progress every 100 epochs
            if (epoch + 1) % 100 == 0:
                print(f"  Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss:.4f}")
        
        # Evaluation phase
        model.eval()
        pref = np.random.dirichlet(alpha, 10)
        pref_vec = torch.tensor(pref).to(device).float() 
        
        loss_eval = []
        loss_eval_for_next = []
        x_eval = []
        
        for i in range(pref_vec.shape[0]):
            x = model(pref_vec[i])
            x_eval.append(x)

            img = gen_img(model_decoder, x.float())
            img = img.squeeze(0).squeeze(0)
            
            problem = MomentOfAreaProblem(image_array=img.detach().cpu().numpy(), 
                                         image_size=(64, 64))
            results = problem.solve()
            density_loss = results['density']
            density_loss_for_next = min_max_normalize(density_loss, 0.317562, 0.511147)
            moment_loss = results['polar_moment']
            moment_loss_for_next = min_max_normalize(moment_loss, 0.031346, 0.037047)

            loss_eval.append(np.array([density_loss, moment_loss]))
            loss_eval_for_next.append(np.array([density_loss_for_next, moment_loss_for_next]))

            # Save generated image
            img_np = img.detach().cpu().numpy()
            img_scaled = (img_np * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_scaled, mode='L')
            pil_img.save(os.path.join(iter_dir, f'sample_{i:03d}.png'))

        x_eval = torch.stack(x_eval, dim=0).detach().cpu().numpy()
        loss_eval = np.array(loss_eval)
        loss_eval_for_next = np.array(loss_eval_for_next)
        
        # Save iteration results
        np.save(os.path.join(output_dirs['data'], f'loss_eval_iter_{i_run:02d}.npy'), 
                loss_eval)
        np.save(os.path.join(output_dirs['data'], f'x_eval_iter_{i_run:02d}.npy'), 
                x_eval)
        
        # Plot Pareto front for this iteration
        plot_pareto_front(loss_eval, 
                         pf_existing_numpy=pf_existing,
                         output_path=os.path.join(output_dirs['plots'], f'pareto_front_iter_{i_run:02d}.png'),
                         title=f"Pareto Front - Iteration {i_run + 1}")
        
        # Update training data
        init_x = torch.cat((init_x, torch.tensor(x_eval).float().to(device).squeeze(1)), dim=0)
        Y = torch.cat((Y, torch.from_numpy(loss_eval_for_next).float().to(device)), dim=0).to(device)
        
        # Save model checkpoint
        model_path = os.path.join(output_dirs['models'], f'model_iter_{i_run:02d}.pth')
        torch.save({
            'iteration': i_run,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, model_path)
        
        print(f'Iteration {i_run + 1} complete')
        print(f'  Saved {len(loss_eval)} samples to {iter_dir}')
        print(f'  Total training samples: {init_x.shape[0]}')
    
    # Save final results
    final_Y = Y.detach().cpu().numpy()
    final_X = init_x.detach().cpu().numpy()
    
    np.save(os.path.join(output_dirs['data'], 'final_Y.npy'), final_Y)
    np.save(os.path.join(output_dirs['data'], 'final_X.npy'), final_X)
    
    # Plot final Pareto front
    plot_pareto_front(final_Y, 
                     pf_existing_numpy=pf_existing,
                     output_path=os.path.join(output_dirs['plots'], 'final_pareto_front.png'),
                     title="Final Pareto Front")
    
    # Save final model
    final_model_path = os.path.join(output_dirs['models'], 'final_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'args': vars(args)
    }, final_model_path)
    
    print(f"\n{'='*80}")
    print("Training complete!")
    print(f"All outputs saved to: {output_dirs['run']}")
    print(f"{'='*80}")
    
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MOO training')
    
    # Model parameters
    parser.add_argument('--model-path', type=str, 
                       default='/home/ubuntu/duc.nm195858/AI_Materials_Beam_Design/output/run_20251112_120214/best_model.pth',
                       help='Path to trained model checkpoint (.pth file)')
    parser.add_argument('--output-dir', type=str, 
                       default='./moo_outputs',
                       help='Base directory for all outputs')
    parser.add_argument('--pf-csv', type=str, default='/home/ubuntu/duc.nm195858/AI_Materials_Beam_Design/batch_processing_moment_results_20250824_030106(in).csv',
                       help='Path to CSV file containing existing Pareto front (optional)')
    parser.add_argument('--density-col', type=str, default='density',
                       help='Name of density column in CSV (default: density)')
    parser.add_argument('--moment-col', type=str, default='polar_moment',
                       help='Name of polar moment column in CSV (default: polar_moment)')
    parser.add_argument('--scalar', type=str, default='ls')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                       help='Disable CUDA')
    parser.add_argument('--use_svh', action='store_true', default=False)
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cuda:4' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directories
    output_dirs = create_output_dirs(args.output_dir)
    
    # Load existing Pareto front if provided
    pf_existing = None
    if args.pf_csv:
        pf_existing = load_existing_pareto_front(args.pf_csv, 
                                                 density_col=args.density_col,
                                                 moment_col=args.moment_col)
    
    # Initialize models
    hypernet_model = ParetoSetModel(n_dim=32, n_obj=2)
    hypernet_model.to(device)
    model_decoder, model_args = load_model(args.model_path, device)
    
    for param in model_decoder.parameters():
        param.requires_grad = False

    # Train model
    train_moo_model(args, hypernet_model, model_decoder, 
                   optimizer=torch.optim.Adam(hypernet_model.parameters(), lr=1e-4), 
                   scalar=args.scalar, device=device, output_dirs=output_dirs,
                   pf_existing=pf_existing, num_epochs=500)