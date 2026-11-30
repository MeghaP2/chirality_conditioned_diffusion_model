"""
Architecture: wraps a vanilla (energy-model) MACE instance, replacing its
energy readout with an equivariant 1x1o vector readout (predicted noise per
atom) and 1x1e readout to distinguish between desired chirality, and adds two separate conditioning pathways:
  - timestep/noise-level, injected by ADDITION into the scalar node features
    (standard, DDPM-style)
  - chirality label y, injected by CONCATENATION + learned projection (more
    expressive than addition -- lets the projection learn arbitrary per-
    dimension combinations, at the cost of needing the concat_dim -> scalar_dim
    projection layer)
"""
import torch
import torch.nn as nn
from e3nn import o3

from configs.config import R_MAX


class TimeEmbedding(nn.Module):
    """Sinusoidal (Transformer-style) timestep embedding + small MLP."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-torch.arange(half, device=t.device) * (torch.log(torch.tensor(10000.0)) / (half - 1)))
        args = t.float()[:, None] * freqs[None, :]   # outer product via broadcasting
        return self.mlp(torch.cat([torch.sin(args), torch.cos(args)], dim=-1))


class MaceVectorReadout(nn.Module):
    """MACE's 'representative to the outside world': collapses the internal,
    multi-irrep, multi-layer feature representation down to one clean 1x1o
    (predicted noise) vector per atom, via an equivariant linear combination."""

    def __init__(self, in_irreps):
        super().__init__()
        # o3.Linear, not nn.Linear -- only mixes components of matching irrep
        # type, so equivariance is preserved (a plain nn.Linear would break it)
        self.readout = o3.Linear(o3.Irreps(in_irreps), o3.Irreps("1x1o"))

    def forward(self, node_feats):
        return self.readout(node_feats)

class MaceVectorReadoutE(nn.Module):
    def __init__(self, in_irreps):
        super().__init__()
        self.readout = o3.Linear(o3.Irreps(in_irreps), o3.Irreps("1x1e"))
    def forward(self, node_feats):
        return self.readout(node_feats)

class MaceDiffusionWrapper(nn.Module):
    def __init__(self, mace_model, y_dim, cond_dim, r_max=R_MAX, num_layers=None):
        super().__init__()
        self.mace = mace_model
        self.r_max = r_max

        self.chiral_scale = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 1)) # controls how strongly the chirality-dependent contribution is weighted, depending on the noise level.
        
        scalar_dim = mace_model.node_embedding.linear.irreps_out.count(o3.Irrep(0, 1))
        self.scalar_dim = scalar_dim

        self.role_embed = nn.Embedding(5, scalar_dim)
        self.time_embed = TimeEmbedding(scalar_dim)

        # separate conditioning MLP, not summed into time_embed
        self.y_embed = nn.Sequential(
            nn.Linear(y_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim)
        )
        # concat [node_scalar_feats, y_cond] -> back down to scalar_dim
        self.cond_proj = nn.Linear(scalar_dim + cond_dim, scalar_dim)

        # ---- locate the 1o block inside the hidden irreps ----
        #irreps = mace_model.products[0].linear.irreps_out #o3.Irreps(HIDDEN_IRREPS)
        #start = 0
        #self.l1o_start = None
        #for mul, ir in irreps:
        #    if ir.l == 1 and ir.p == -1: # ir.l --> angular order; ir.p --> parity (+1,-1)
        #        self.l1o_start = start
        #        self.l1o_mul = mul
        #        self.l1o_dim = mul * ir.dim # ir.dim=2l+1
        #        break
        #    start += mul * ir.dim
        #assert self.l1o_start is not None, "no 1o block in HIDDEN_IRREPS"

        ## ---- explicit learned triple product: (a_m x a_n) . a_k  -> 0o ----
        #v_irreps = o3.Irreps(f"{self.l1o_mul}x1o")
        #c_irreps = o3.Irreps(f"{self.l1o_mul}x1e")
        #self.tp_cross  = o3.FullyConnectedTensorProduct(v_irreps, v_irreps, c_irreps)
        #self.tp_pseudo = o3.FullyConnectedTensorProduct(c_irreps, v_irreps, o3.Irreps("1x0o"))

        #self.pseudo_scale = nn.Parameter(torch.tensor(0.1))

        n_layers = num_layers if num_layers is not None else len(mace_model.interactions)
        hidden_irreps = mace_model.interactions[0].hidden_irreps
        scalar_only_irreps = o3.Irreps(str(hidden_irreps[0]))
        concat_irreps = hidden_irreps * (n_layers - 1) + scalar_only_irreps
        self.vector_readout = MaceVectorReadout(concat_irreps)
        self.chiral_readout = MaceVectorReadoutE(concat_irreps)

       #def compute_pseudoscalar(self, node_feats):
    #    v = node_feats[:, self.l1o_start : self.l1o_start + self.l1o_dim]
    #    s1 = v.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-3).detach()
    #    v = v / s1
    #    cross = self.tp_cross(v, v)
    #    s2 = cross.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-3).detach()
    #    cross = cross / s2
    #    return self.tp_pseudo(cross, v)

    def forward(self, data, x_t, t_per_atom, sigma, x0, y):
        node_attrs = data["node_attrs"]
        batch_idx  = data["batch"]

        edge_index_large = data["edge_index"]
        edge_vec_clean   = data["edge_vec_clean"]

        dx = x_t - x0
        i, j = edge_index_large
        edge_vec_noisy = edge_vec_clean + dx[j] - dx[i]
        lengths_all = edge_vec_noisy.norm(dim=-1)
        mask = lengths_all <= self.r_max
        edge_index = edge_index_large[:, mask]
        vectors = edge_vec_noisy[mask]
        lengths = lengths_all[mask].unsqueeze(-1)

        sigma_per_atom = sigma.squeeze(-1)
        node_feats = self.mace.node_embedding(node_attrs) + self.time_embed(torch.log(sigma_per_atom))

        y_emb = self.y_embed(y.abs())                 # magnitude only -> parity-even
        y_emb_per_atom = y_emb[batch_idx]

        node_feats = self.cond_proj(torch.cat([node_feats, y_emb_per_atom], dim=-1))
        node_feats = node_feats + self.role_embed(data["role"])
        edge_attrs = self.mace.spherical_harmonics(vectors)
        edge_feats, cutoff = self.mace.radial_embedding(lengths, node_attrs, edge_index, self.mace.atomic_numbers)
        lam = nn.functional.softplus(self.chiral_scale(torch.log(sigma_per_atom).unsqueeze(-1))) # controls how strongly the chirality-dependent contribution is weighted, depending on the noise level.
        #p_total = 0.0
        node_feats_concat = []
        for idx_layer, (interaction, product) in enumerate(zip(self.mace.interactions, self.mace.products)):
            node_feats, sc = interaction(
                node_attrs=node_attrs, node_feats=node_feats, edge_attrs=edge_attrs,
                edge_feats=edge_feats, edge_index=edge_index, cutoff=cutoff,
                first_layer=(idx_layer == 0), lammps_class=None, lammps_natoms=None,
            )
            node_feats = product(node_feats=node_feats, sc=sc, node_attrs=node_attrs)
            scalars, highers = node_feats[:, :self.scalar_dim], node_feats[:, self.scalar_dim:]
            scalars = scalars + self.cond_proj(torch.cat([scalars, y_emb_per_atom], dim=-1))
            node_feats = torch.cat([scalars, highers], dim=-1)
            node_feats_concat.append(node_feats)
            # If higher-order features exist, compute_pseudoscalar calculates a pseudoscalar contribution and accumulates it in p_total.
            #if node_feats.shape[1] > self.scalar_dim:
               # node_feats = torch.cat([scalars, highers], dim=-1)
                #p_total = p_total + self.compute_pseudoscalar(node_feats)

        node_feats_out = torch.cat(node_feats_concat, dim=-1)
        #centre_mask = torch.zeros_like(p_total)
        #q_idx = data["chiral_index"]
        #if q_idx.shape[1] > 0:
        #    centre_mask[q_idx[0]] = 1.0
        F_main = self.vector_readout(node_feats_out)         # (N, 3), ordinary vector
        #u      = self.chiral_readout(node_feats_out)         # (N, 3), ordinary vector
        role_mask = (data["role"] > 0).float().unsqueeze(-1)            # centre + its 3 substituents
        F_chiral = self.chiral_readout(node_feats_out)                  # (N, 3), pseudovector
        F = F_main + lam * torch.sign(y[batch_idx]) * F_chiral * role_mask

        return F, edge_index


def build_mace_model(cfg, avg_num_neighbors, atomic_energies, device):
    """
    Constructs the vanilla (energy-model) MACE backbone. avg_num_neighbors and
    atomic_energies are dataset-derived and must be supplied explicitly (see
    train.py's compute_avg_num_neighbors) -- they are NOT fixed hyperparameters.
    """
    from mace.modules.models import MACE

    mace_model = MACE(
        r_max=cfg.R_MAX,
        num_bessel=cfg.NUM_BESSEL,
        num_polynomial_cutoff=cfg.NUM_POLYNOMIAL_CUTOFF,
        max_ell=cfg.MAX_ELL,
        interaction_cls=cfg.INTERACTION_CLS,
        interaction_cls_first=cfg.INTERACTION_CLS_FIRST,
        num_interactions=cfg.NUM_LAYERS,
        num_elements=cfg.NUM_ELEMENTS,
        hidden_irreps=cfg.HIDDEN_IRREPS,
        MLP_irreps=cfg.MLP_IRREPS,
        atomic_energies=atomic_energies,
        avg_num_neighbors=avg_num_neighbors,
        atomic_numbers=cfg.ATOMIC_NUMBERS,
        correlation=cfg.CORRELATION,
        gate=cfg.GATE,
        radial_MLP=cfg.RADIAL_MLP
    )
    return mace_model.to(device)

# model.py
#def build_wrapper(cfg, avg_num_neighbors, sigma_data, device):
#    atomic_energies = np.zeros(cfg.NUM_ELEMENTS)
#    mace_model = build_mace_model(cfg, avg_num_neighbors, atomic_energies, device)
#    wrapper = MaceDiffusionWrapper(
#        mace_model, y_dim=cfg.Y_DIM, cond_dim=cfg.COND_DIM, sigma_data=sigma_data,
#        r_max=cfg.R_MAX, num_layers=cfg.NUM_LAYERS,
#    ).to(device)
#    return wrapper
