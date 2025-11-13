import torch
import torch.nn as nn
import os
import torch
import torch.optim as optim
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.LeakyReLU(0.2)
        
        # Skip connection với 1x1 conv nếu dimensions không khớp
        self.skip_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None
        
    def forward(self, x):
        residual = x
        if self.skip_conv:
            residual = self.skip_conv(x)
            
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += residual
        return self.relu(out)

class FlexibleVAE(torch.nn.Module):
    def __init__(self, input_shape, latent_dim=128, base_channels=32):
        """
        Flexible VAE architecture that adapts to any input size
        
        Args:
            input_shape: tuple (height, width) - input image dimensions
            latent_dim: int - dimensionality of latent space
            base_channels: int - base number of channels (will be multiplied by 2^layer)
        """
        super(FlexibleVAE, self).__init__()
        self.input_shape = input_shape
        self.latent_dim = latent_dim
        self.base_channels = base_channels
        self.exploration_scale = 0.3
        
        # Tính số lượng downsampling layers cần thiết
        # Downsampling đến khi đạt kích thước tối thiểu 4x4
        min_size = 4
        self.num_layers = 0
        temp_size = min(input_shape)
        while temp_size > min_size:
            temp_size //= 2
            self.num_layers += 1
        
        print(f"Input shape: {input_shape}")
        print(f"Number of downsampling layers: {self.num_layers}")
        
        # Tạo encoder layers động
        encoder_layers = []
        in_channels = 1
        
        for i in range(self.num_layers):
            out_channels = base_channels * (2 ** i)
            
            # Thêm residual block (optional cho layer đầu)
            if i < 2:  # Chỉ dùng residual block cho 2 layer đầu
                encoder_layers.extend([
                    ResidualBlock(in_channels, out_channels),
                    nn.BatchNorm2d(out_channels),
                    nn.LeakyReLU(0.2)
                ])
            else:
                encoder_layers.extend([
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.LeakyReLU(0.2)
                ])
            
            # Thêm downsampling layer
            encoder_layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1))
            
            in_channels = out_channels
        
        # Final layers
        final_channels = base_channels * (2 ** (self.num_layers - 1))
        encoder_layers.extend([
            nn.BatchNorm2d(final_channels),
            nn.LeakyReLU(0.2),
            nn.Flatten()
        ])
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Tính toán kích thước output của encoder
        with torch.no_grad():
            x = torch.zeros(1, 1, input_shape[0], input_shape[1])
            h = self.encoder(x)
            self.encoder_output_size = h.shape[1]
            
            # Tính final spatial dimensions
            final_h = input_shape[0] // (2 ** self.num_layers)
            final_w = input_shape[1] // (2 ** self.num_layers)
            self.final_spatial_size = (final_h, final_w)
            
            print(f"Encoder output size: {self.encoder_output_size}")
            # print(f"Final spatial dimensions: {self.final_spatial_size}")
        
        # Latent representation
        self.dropout = nn.Dropout(0.2)
        self.fc_mu = nn.Linear(self.encoder_output_size, latent_dim)
        self.fc_logvar = nn.Linear(self.encoder_output_size, latent_dim)
        
        # Decoder
        self.decoder_input = nn.Linear(latent_dim, self.encoder_output_size)
        
        # Tạo decoder layers động (mirror của encoder)
        decoder_layers = []
        channels_list = [base_channels * (2 ** i) for i in range(self.num_layers)]
        channels_list.reverse()  # Reverse cho decoder
        
        for i in range(self.num_layers):
            in_channels = channels_list[i]
            out_channels = channels_list[i + 1] if i < self.num_layers - 1 else 1
            
            # Upsampling layer
            decoder_layers.extend([
                nn.ConvTranspose2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(in_channels) if i < self.num_layers - 1 else nn.Identity(),
                nn.LeakyReLU(0.2) if i < self.num_layers - 1 else nn.Identity()
            ])
            
            # Convolution layer (trừ layer cuối cùng)
            if i < self.num_layers - 1:
                if i >= self.num_layers - 2:  # Residual block cho 2 layer cuối
                    # Không thể dùng ResidualBlock trực tiếp vì out_channels khác
                    decoder_layers.extend([
                        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
                        nn.BatchNorm2d(out_channels),
                        nn.LeakyReLU(0.2)
                    ])
                else:
                    decoder_layers.extend([
                        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
                        nn.BatchNorm2d(out_channels),
                        nn.LeakyReLU(0.2)
                    ])
            else:
                # Layer cuối cùng
                decoder_layers.extend([
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
                    nn.Sigmoid()
                ])
        
        self.decoder = nn.Sequential(*decoder_layers)
        
        # Store final channels để reshape
        self.final_channels = base_channels * (2 ** (self.num_layers - 1))
        
    def encode(self, x):
        h = self.encoder(x)
        h = self.dropout(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std + self.exploration_scale * torch.randn_like(std)
        return z
    
    def decode(self, z):
        h = self.decoder_input(z)
        # Reshape về spatial dimensions
        h = h.view(-1, self.final_channels, self.final_spatial_size[0], self.final_spatial_size[1])
        reconstruction = self.decoder(h)
        return reconstruction
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar
    
    def loss_function(self, recon_x, x, mu, logvar, beta=1.0, capacity=0.0):
        """
        Loss function với capacity parameter để kiểm soát KL loss
        """
        # Kiểm tra shape và resize nếu cần
        if recon_x.shape != x.shape:
            print(f"Shape mismatch - Recon: {recon_x.shape}, Original: {x.shape}")
            recon_x = torch.nn.functional.interpolate(
                recon_x, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False
            )
            print(f"After resize - Recon: {recon_x.shape}")
        
        # Reconstruction loss
        l1_loss = torch.nn.functional.l1_loss(recon_x, x, reduction='sum')
        recon_loss = torch.nn.functional.mse_loss(recon_x, x, reduction='sum')
        
        # KL divergence loss với capacity term
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = torch.abs(kl_loss - capacity)
        
        # Total loss
        loss = l1_loss+ 0.5*recon_loss + beta * kl_loss
        
        return loss, recon_loss, kl_loss

# Convenience function để tạo VAE cho các kích thước phổ biến
def create_vae_for_size(image_size, latent_dim=128, base_channels=32):
    """
    Tạo VAE cho kích thước ảnh cụ thể
    
    Args:
        image_size: int hoặc tuple - kích thước ảnh (sẽ được chuyển thành square nếu là int)
        latent_dim: int - kích thước latent space
        base_channels: int - số channels cơ bản
    """
    if isinstance(image_size, int):
        input_shape = (image_size, image_size)
    else:
        input_shape = image_size
    
    return FlexibleVAE(input_shape, latent_dim, base_channels)

class VAE(torch.nn.Module):
    def __init__(self, input_shape, latent_dim):
        super(VAE, self).__init__()
        self.input_shape = input_shape
        self.latent_dim = latent_dim
        self.input_size = input_shape[0] * input_shape[1]
        
        # Encoder
        self.encoder = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.Flatten()
        )
        
        # Calculate the size of the encoder output
        x = torch.zeros(1, 1, input_shape[0], input_shape[1])
        h = self.encoder(x)
        self.encoder_output_size = h.shape[1]
        
        # Latent representation
        self.fc_mu = torch.nn.Linear(self.encoder_output_size, latent_dim)
        self.fc_logvar = torch.nn.Linear(self.encoder_output_size, latent_dim)
        
        # Decoder
        self.decoder_input = torch.nn.Linear(latent_dim, self.encoder_output_size)
        
        # Calculate the size after reshaping
        self.decoder_output_shape = h.shape[1:]
        
        # Decoder network - mirroring the encoder
        self.decoder = torch.nn.Sequential(
            torch.nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            torch.nn.Sigmoid()  # Output values between 0 and 1
        )
    
    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def decode(self, z):
        h = self.decoder_input(z)
        h = h.view(-1, 256, 4, 4)  # Reshape to match encoder output
        return self.decoder(h)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar
    
    def loss_function(self, recon_x, x, mu, logvar, beta=1.0):
        # Reconstruction loss (binary cross entropy for binary images)
        recon_loss = torch.nn.functional.binary_cross_entropy(
            recon_x, x, reduction='sum'
        )
        
        # KL divergence loss
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        # Total loss
        loss = recon_loss + beta * kl_loss
        
        return loss, recon_loss, kl_loss