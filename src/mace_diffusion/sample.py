"""
Deterministic (no stochasticity in the integration loop -- only the initial
noise draw is random) Heun sampler over EDM's probability flow ODE, conditioned
on a chirality label y and a template structure (topology + atom count only;
this is a CONFORMER generator, not a de novo structure generator -- see
project README for what that distinction means and what would need to change).
"""
import torch
from mace.tools.torch_geometric import Batch
from pathlib import Path
from .diffusion import get_karras_sigmas, edm_scalings
from .dataset import unit_signed_volume

@torch.no_grad()
def sample_mace_heun(wrapper, template_graph, sigmas, sigma_data, sample_sigma_min, sample_sigma_max,y,num_steps=500,guidance_scale=0.1,create_graph:bool=True,chiral_w=5.0,track=None):
    device = template_graph.positions.device
    x0_template = template_graph.positions
    
    N = x0_template.shape[0]
    y = y.to(device).unsqueeze(0) if y.dim() == 1 else y.to(device)  # ensure (1, 5) shape for a single graph
    # valency=g_batch.valency.to(device)
    sigma_schedule = get_karras_sigmas(num_steps, sample_sigma_min, sample_sigma_max)
    x = x0_template + torch.randn_like(x0_template) * sigma_schedule[0]
    #print(abs(x-x0_template).mean()) 
    disp = (x - x0_template).norm(dim=-1)   # per-atom displacement magnitude, shape (N,)
    #print(f"mean displacement: {disp.mean():.4f} Å, std: {disp.std():.4f} Å, "
    #  f"min: {disp.min():.4f}, max: {disp.max():.4f}")
    x = x - x.mean(dim=0, keepdim=True)

    g_batch = Batch.from_data_list([template_graph]).to(device) # although it is just one molecule, but that's how the training is done, hence batching is used here as well
    #valency=g_batch.valency #.to(device)
    batch_idx=g_batch.batch
    q = g_batch.chiral_index                                                     # NEW (2): stereocentre quad
    h = torch.sign(y).squeeze()                                                  #          +1 → push toward S
    # reject-sample the initial noise until its handedness matches the request
    for _ in range(50):
        x = x0_template + torch.randn_like(x0_template) * sigma_schedule[0]
        x = x - x.mean(dim=0, keepdim=True)
        if q.shape[1] > 0 and torch.sign(unit_signed_volume(x, q)).item() == h.item():
            break
    for i in range(num_steps):
        sigma_cur = sigma_schedule[i]
        sigma_next = sigma_schedule[i+1]
        guidance_scale_t = guidance_scale * (sigma_cur / sample_sigma_max)
        t_idx_cur = torch.argmin((sigmas - sigma_cur).abs()).unsqueeze(0)
        t_per_atom_cur = t_idx_cur.expand(N)
        sigma_t = torch.full((N, 1), sigma_cur, device=device)
        c_in, c_skip, c_out = edm_scalings(sigma_t, sigma_data)
        #w_t = chiral_w if sigma_cur > 0.5 else 0.0
        w_t = chiral_w * (sigma_cur**2 / (sigma_cur**2 + sigma_data**2)) # if sigma_cur > 0.5 else 0.0
        F, edge_index = wrapper(g_batch.to_dict(), x, t_per_atom_cur, sigma_t, x0_template, y)#,valency)
        if w_t > 0:
            with torch.enable_grad():
                x_req = x.detach().requires_grad_(True)
                gV = torch.autograd.grad((h * unit_signed_volume(x_req, q)).sum(), x_req)[0]
            F = F + w_t * gV
           
        #sigma_per_atom=sigma_cur[batch_idx].unsqueeze(-1)
        #x0_pred = (sigma_t**2)*(score_func) + x
        x0_pred = c_skip * x + c_out * F
        x0_pred = x0_pred - x0_pred.mean(dim=0, keepdim=True)
        #track=[]
        # inside sample_mace_heun, after x0_pred is computed in the first Heun evaluation:
        #if track is not None:
        #    Vc = (h * unit_signed_volume(x0_pred, q)).item()
        #    Vx = (h * unit_signed_volume(x,      q)).item()
        #    track.append((sigma_cur.item(), Vc, Vx, edge_index.shape[1]))
        #x0_pred = c_skip * x + c_out * F
        d_cur = (x - x0_pred) / sigma_cur
        x_next = x + (sigma_next - sigma_cur) * d_cur
        # check sign matching
        #with_x0_pred=unit_signed_volume(x0_pred,q)
        #with_x=unit_signed_volume(x,q)
        #if torch.sign(with_x0_pred)==h and torch.sign(x)==h:
        #    continue
        #else:
        #    assert torch.sign(with_x0_pred)==h and torch.sign(x)==h
        if sigma_next > 0:
            t_idx_next = torch.argmin((sigmas - sigma_next).abs()).unsqueeze(0)
            t_per_atom_next = t_idx_next.expand(N)
            sigma_t_next = torch.full((N, 1), sigma_next, device=device)
            c_in2, c_skip2, c_out2 = edm_scalings(sigma_t_next, sigma_data)
            #w_next = chiral_w if sigma_next > 0.5 else 0.0                       # NEW (4): same push, second evaluation
            w_next = chiral_w * (sigma_next**2 / (sigma_next**2 + sigma_data**2)) # if sigma_next > 0.5 else 0.0
                #x_in2 = c_in2 * x_next_req
            F2, _ = wrapper(g_batch.to_dict(), x_next, t_per_atom_next, sigma_t_next, x0_template, y)#,valency)
            if w_next > 0:
                with torch.enable_grad():
                    x_req = x_next.detach().requires_grad_(True)
                    gV = torch.autograd.grad((h * unit_signed_volume(x_req, q)).sum(), x_req)[0]
                F2 = F2 + w_next * gV
            #sigma_per_atom2=sigma_t_next[batch_idx].unsqueeze(-1)
            x0_pred2 =  c_skip2 * x_next + c_out2 * F2 # (score_func2)*(sigma_t_next**2) + x_next
            x0_pred2 = x0_pred2 - x0_pred2.mean(dim=0, keepdim=True)
            #x0_pred2 = c_skip2 * x_next + c_out2 * F2
            d_next = (x_next - x0_pred2) / sigma_next
            x_next = x + (sigma_next - sigma_cur) * 0.5 * (d_cur + d_next)

        x = x_next - x_next.mean(dim=0, keepdim=True)

    return x


def save_xyz(N, coords, atomtypes, filename):
    """atomtypes: 0/1 encoding (0 = H, 1 = C), matching atom_type_dir."""
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    with open(filename, "w") as f:
        f.write(f"{N}\n")
        f.write("genAI structure\n")
        for i in range(2, N + 2):
            x, y, z = coords[i - 2]
            if atomtypes[i - 2].item() == 0:
                f.write(f"H \t{x}\t{y}\t{z}\n")
            elif atomtypes[i - 2].item() == 1:
                f.write(f"C \t{x}\t{y}\t{z}\n")
