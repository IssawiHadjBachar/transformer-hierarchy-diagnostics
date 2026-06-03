import torch

def extract_mlp_activations(model, dataloader, device):
    model.eval()
    all_activations = []
    with torch.no_grad():
        for x, _ in dataloader:
            x = x.to(device)
            _, cache = model.run_with_cache(x)
            mlp_acts = cache["blocks.0.mlp.hook_post"] 
            all_activations.append(mlp_acts.cpu())
    return torch.cat(all_activations, dim=0).view(-1, model.cfg.d_mlp)

def calculate_coactivation_coverage(activations_matrix, threshold_ratio=0.95):
    thresholds = activations_matrix.mean(dim=0, keepdim=True)
    binary_states = (activations_matrix > thresholds).float()
    epsilon = 1e-9
    co_occurrence = torch.matmul(binary_states.T, binary_states)
    firing_counts = binary_states.sum(dim=0, keepdim=True)
    conditional_matrix = co_occurrence / (firing_counts + epsilon)
    d_mlp = activations_matrix.shape[1]
    hierarchical_pairs = []
    for j in range(d_mlp):
        for i in range(d_mlp):
            if i != j and conditional_matrix[i, j] > threshold_ratio:
                hierarchical_pairs.append((i, j, conditional_matrix[i, j].item()))
    return hierarchical_pairs
