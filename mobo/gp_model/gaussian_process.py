import numpy as np
from mobo.gp_model.base_surrogate_model import SurrogateModel
from mobo.gp_model.models import GP_Model
import torch


def generate_random_projection_matrix(input_dim, output_dim, orthogonal=True):
    """
    Tạo ma trận chiếu ngẫu nhiên.
    Args:
        input_dim (int): Chiều dữ liệu gốc.
        output_dim (int): Chiều của không gian con chiếu.
        orthogonal (bool): Nếu True, sử dụng ma trận trực giao (đảm bảo bảo toàn khoảng cách tốt hơn).
    Returns:
        torch.Tensor: Ma trận chiếu ngẫu nhiên.
    """
    if orthogonal:
        # Sử dụng QR decomposition để tạo ma trận trực giao
        if input_dim < output_dim:
            raise ValueError("Output dimension cannot be greater than input dimension for orthogonal projection.")
        
        Q, _ = torch.linalg.qr(torch.randn(input_dim, output_dim))
        return Q
    else:
        # Ma trận chiếu Gaussian đơn giản
        return torch.randn(input_dim, output_dim)


class GaussianProcess(SurrogateModel):
    def __init__(self,X,y, training_iters, n_var, n_obj, nu = 2.5, device = None, use_rembo=True, rembo_dim=None, **kwargs):
        super().__init__(n_var, n_obj)
        self.nu = nu
        self.gps = []
        self.X_original = X
        self.y = y
        self.device = device
        self.training_iters = training_iters
        self.use_rembo = use_rembo
        self.rembo_dim = rembo_dim
        self.projection_matrix = None
        # print(n_obj)

        if self.use_rembo:
            if self.rembo_dim is None:
                # Chọn chiều thấp hơn, ví dụ sqrt(D) hoặc log(D)
                # self.rembo_dim = int(np.sqrt(self.n_var)) 
                self.rembo_dim = 32
                # Hoặc một giá trị cố định nhỏ hơn nhiều, ví dụ 5-10
                # self.rembo_dim = min(self.rembo_dim, 10) 
            # Tạo ma trận chiếu ngẫu nhiên
            self.projection_matrix = generate_random_projection_matrix(
                self.n_var, self.rembo_dim
            ).to(self.device)
            
            # Chiếu dữ liệu X huấn luyện ban đầu
            self.X_projected = self.project_data(self.X_original)
            
            # Cập nhật n_var của base class cho GP_Model
            # Vì GP_Model sẽ hoạt động trên không gian chiếu
            self.n_var_effective = self.rembo_dim
        else:
            self.X_projected = self.X_original
            self.n_var_effective = self.n_var
        for i in range(n_obj):
            gp = GP_Model(self.X_projected, self.y[:, i], 
                          training_iters=self.training_iters, nu=self.nu, device=self.device, **kwargs)
            self.gps.append(gp)
        
        # for i in range(n_obj):
        #     # if i ==1:
        #     #     gp = GP_Model(self.X, self.y[:,i],nu =self.nu, n_restarts=2, device = self.device)
        #     # else:
        #     # print(self.X.shape)
        #     # print(self.y[:,i].shape)
        #     # print(i)
        #     gp = GP_Model(self.X, self.y[:,i],training_iters= self.training_iters, nu =self.nu, device = self.device)
        #     self.gps.append(gp)
    
    def project_data(self, X_input):
        """
        Chiếu dữ liệu từ không gian chiều cao xuống không gian chiều thấp sử dụng ma trận chiếu.
        Args:
            X_input (torch.Tensor or np.ndarray): Dữ liệu cần chiếu (n_samples, original_dim).
        Returns:
            torch.Tensor: Dữ liệu đã chiếu (n_samples, rembo_dim).
        """
        # X_tensor = torch.tensor(X_input, device=self.device)
        return torch.matmul(X_input, self.projection_matrix)

    # def fit(self, X,y):
    #     for i,gp in enumerate(self.gps):
    #         gp.fit(X, y[:,i])
    
    # def predict(self, X):
    #     F, S= [], []
    #     for gp in self.gps:
    #         mean_ = gp.predict(X)
    #         std_ = gp.variance(X)

    #         F.append(mean_)
    #         S.append(std_)
        
    #     return F, S
    def fit(self, X, y):
        """
        Huấn luyện các mô hình GP.
        X (torch.Tensor): Dữ liệu đầu vào (trong không gian gốc nếu dùng REMBO,
                          hoặc đã chiếu nếu bạn quản lý bên ngoài).
        y (torch.Tensor): Giá trị mục tiêu.
        """
        self.X_original = X
        self.y = y

        if self.use_rembo:
            # Chiếu dữ liệu X trước khi truyền vào GP
            X_fit = self.project_data(self.X_original)
        else:
            X_fit = self.X_original

        for i, gp in enumerate(self.gps):
            gp.fit(X_fit, y[:, i])
    
    def predict(self, X):
        """
        Dự đoán đầu ra cho dữ liệu mới.
        X (torch.Tensor): Dữ liệu đầu vào mới (trong không gian gốc).
        """
        if self.use_rembo:
            # Chiếu dữ liệu X trước khi dự đoán
            X_predict = self.project_data(X)
        else:
            X_predict = X

        F, S = [], []
        for gp in self.gps:
            mean_ = gp.predict(X_predict)
            std_ = gp.variance(X_predict)

            F.append(mean_)
            S.append(std_)
        
        return F, S