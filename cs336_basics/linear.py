
import einx
import torch
import torch.nn as nn
class Linear(nn.Module):

    def __init__(
        self, 
        in_features: int,
        out_features: int, 
        device=None, 
        dtype=None,
        ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.dtype = dtype
        sigma_square = 2/(in_features+out_features)
        sigma = sigma_square**.5
        weights = torch.zeros((out_features, in_features))
        torch.nn.init.trunc_normal_(weights, 0, sigma_square, -3*sigma, 3*sigma )
        self.weight = nn.Parameter(weights)
    
    def forward(self, 
        x: torch.Tensor) -> torch.Tensor:

        return einx.dot("out [in], ... [in] -> ... out", self.weight, x)
        


        
