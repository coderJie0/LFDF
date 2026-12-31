import torch
from torch.optim import AdamW

class AdaptiveAdamW(AdamW):
    """
    动态学习率调整的AdamW优化器
    D_k = self_attn_loss (特征距离)
    eta_k = eta_0 * (1 + 1 / D_k)
    """
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=1e-2, amsgrad=False, 
                 epsilon=1.0,      # 平滑项，防止 D_k -> 0 时爆炸
                 lr_max=1.0,
                 lr_min=1e-6):
        super(AdaptiveAdamW, self).__init__(params, lr=lr, betas=betas, eps=eps,
                                           weight_decay=weight_decay, amsgrad=amsgrad)
        self.epsilon = epsilon
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.base_lr = lr
        self.D_k = None
        print(f"AdaptiveAdamW: base_lr={lr}, epsilon={epsilon}")
    
    def set_feature_distance(self, D_k):
        """设置当前步的特征距离 D_k = self_attn_loss"""
        self.D_k = D_k
        
    def step(self, closure=None):
        if self.D_k is not None:
            self._adjust_learning_rate(self.D_k)
        return super(AdaptiveAdamW, self).step(closure)
    
    def _adjust_learning_rate(self, D_k):
        # 确保是标量
        if isinstance(D_k, torch.Tensor):
            D_k = D_k.item() if D_k.numel() == 1 else D_k.mean().item()
        
        # 关键：添加平滑项 epsilon 防止除零（对应审稿人 R1-2, R2-3）
        D_k_safe = D_k + self.epsilon
        
        # eta_k = eta_0 * (1 + 1 / D_k)
        new_lr = self.base_lr * (1.0 + 1.0 / D_k_safe) # 0.1 * (1+ 1/(0.0+1.0))
        
        # 裁剪学习率防止数值不稳定
        new_lr = max(self.lr_min, min(new_lr, self.lr_max))
        print(f"学习率更新为：{new_lr}")
        for param_group in self.param_groups:
            param_group['lr'] = new_lr
