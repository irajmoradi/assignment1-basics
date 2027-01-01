
import einx
import torch
import torch.nn as nn
import math

def silu_activation(
    x: torch.Tensor
) -> torch.Tensor:
    return x * torch.sigmoid(x)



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
        


        
class Embedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype
        weights = torch.zeros(num_embeddings, embedding_dim)
        torch.nn.init.trunc_normal_(weights, 0, 1, -3, 3)
        self.embed_mat = nn.Parameter(weights)

    def forward(
        self,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        return einx.get_at("[vocab] d_mod, batch seqlen -> batch seqlen d_mod", self.embed_mat, token_ids)


class RMSNorm(nn.Module):

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device = None, 
        dtype = None,
        ):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        self.weights = nn.Parameter(torch.ones(d_model))

    def forward(self, 
    x: torch.Tensor,
    ) -> torch.Tensor:

        in_dtype = x.dtype
        x = x.to(torch.float32)

        act_sqr = torch.square(x)
        sum_act_sqr = einx.sum("batch seqlen [dmodel] -> batch seqlen", act_sqr)
        presqrt = ((1/self.d_model) * sum_act_sqr) + self.eps
        rms = torch.sqrt(presqrt)
        pre_param = einx.divide("batch seqlen d_model, batch seqlen -> batch seqlen d_model", x, rms)
        result = einx.multiply("batch seqlen dmodel, dmodel -> batch seqlen dmodel", pre_param, self.weights)
        return result.to(in_dtype)




class positionwise_feedfoward(nn.Module):
    def __init__(
        self, 
        in_dim: int,
        d_ff: int | None = None,
        device = None, 
        dtype = None,

    ):
        super().__init__()
        self.in_dim = in_dim
        # Round feedforward dim to nearest multiple of 64
        if d_ff == None:
            self.ff_dim = math.ceil(in_dim/64)*64
        else:
            self.ff_dim = d_ff
        self.device = device
        self.dtype = dtype
        self.w1 = Linear(self.in_dim, self.ff_dim)
        self.w3 = Linear(self.in_dim, self.ff_dim)
        self.w2 = Linear(self.ff_dim, self.in_dim)

    def forward(
        self,
        x: torch.Tensor,
    ):
        int_act = silu_activation(self.w1(x))
        return self.w2(einx.multiply("... seq_len dff, ... seq_len dff -> ... seq_len dff", int_act, self.w3(x)))
