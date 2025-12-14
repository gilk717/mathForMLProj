import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_add_pool
from torch_geometric.data import Data, DataLoader
import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# ==========================================
# 1. CONFIGURATION
# ==========================================
NUM_NODES = 18
LATENT_DIM = 32
HIDDEN_DIM = 128
LR_VAE = 0.002
LR_PREDICTOR = 0.005
EPOCHS_VAE = 50
BATCH_SIZE = 512

# Search Hyperparameters
CEM_ITERATIONS = 60      # More generations for refinement
CEM_POPULATION = 500     # Candidates per generation
ELITE_FRAC = 0.1         # Top 10% survive
GRADIENT_STEPS = 20      # Initial optimization steps

NUM_EDGES_POSSIBLE = (NUM_NODES * (NUM_NODES - 1)) // 2
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running on: {device}")

def set_seed(seed=42):
    """
    Locks all sources of randomness for reproducible results.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    
    # Ensure deterministic behavior in CuDNN (Trade-off: might be slower)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random Seed Locked: {seed}")

# ==========================================
# 2. AGNOSTIC DATASET (Honest Training)
# ==========================================
def get_target_vector(G):
    """Converts graph adjacency to upper-triangular vector."""
    adj = torch.zeros((NUM_NODES, NUM_NODES))
    for u, v in G.edges():
        adj[u, v] = 1
        adj[v, u] = 1
    triu_indices = torch.triu_indices(NUM_NODES, NUM_NODES, offset=1)
    return adj[triu_indices[0], triu_indices[1]]

def generate_agnostic_dataset(num_samples=30000):
    """
    Generates standard mathematical graphs without hard-coding the solution.
    We need trees, clusters, and hubs to learn the latent space.
    """
    dataset = []
    print(f"Generating {num_samples} Agnostic Random Graphs...")
    
    for _ in range(num_samples):
        try:
            r = random.random()
            G = None
            
            # 1. Random Trees (30%) - Crucial for low matching
            if r < 0.30:
                G = nx.random_tree(NUM_NODES)
                
            # 2. Geometric Graphs (20%) - Spatial clusters
            elif r < 0.50:
                radius = random.uniform(0.2, 0.5)
                G = nx.random_geometric_graph(NUM_NODES, radius)
                
            # 3. Barabasi-Albert (20%) - Hubs
            elif r < 0.70:
                m = random.randint(1, 4)
                G = nx.barabasi_albert_graph(NUM_NODES, m)
                
            # 4. Watts-Strogatz (20%) - Small World
            elif r < 0.90:
                k = random.randint(2, 5)
                p = random.uniform(0.1, 0.5)
                G = nx.watts_strogatz_graph(NUM_NODES, k, p)
                
            # 5. Erdos-Renyi (10%) - Random
            else:
                p = random.uniform(0.1, 0.4)
                G = nx.erdos_renyi_graph(NUM_NODES, p)

            # Ensure connectivity for training data
            if not nx.is_connected(G):
                comps = list(nx.connected_components(G))
                for c in range(len(comps)-1):
                    G.add_edge(list(comps[c])[0], list(comps[c+1])[0])
            
            G = nx.convert_node_labels_to_integers(G)
            
            # Vectorize
            adj = nx.to_scipy_sparse_array(G).tocoo()
            row = torch.from_numpy(adj.row.astype(np.int64)).to(torch.long)
            col = torch.from_numpy(adj.col.astype(np.int64)).to(torch.long)
            edge_index = torch.stack([row, col], dim=0)
            x = torch.ones((NUM_NODES, 1), dtype=torch.float)
            y = get_target_vector(G)
            
            dataset.append(Data(x=x, edge_index=edge_index, y=y))
        except: continue
            
    return dataset

# ==========================================
# 3. ROBUST DECODER (Guaranteed Connectivity)
# ==========================================
def vector_to_graph_connected(edge_probs):
    """
    Constructs a graph from edge probabilities while GUARANTEEING connectivity.
    1. Treats probs as weights.
    2. Builds Maximum Spanning Tree (MST).
    3. Adds remaining edges if prob > 0.5.
    """
    G = nx.Graph()
    G.add_nodes_from(range(NUM_NODES))
    
    # 1. Prepare Weighted Edges
    triu_indices = torch.triu_indices(NUM_NODES, NUM_NODES, offset=1)
    probs_np = edge_probs.detach().cpu().numpy()
    
    weighted_edges = []
    for i, p in enumerate(probs_np):
        u = triu_indices[0][i].item()
        v = triu_indices[1][i].item()
        # NetworkX calculates Minimum Spanning Tree.
        # Use negative weight to get Maximum Spanning Tree.
        weighted_edges.append((u, v, -p))
        
    G.add_weighted_edges_from(weighted_edges)
    
    # 2. Get MST Backbone (Always Connected)
    mst = nx.minimum_spanning_tree(G)
    
    final_G = nx.Graph()
    final_G.add_nodes_from(range(NUM_NODES))
    
    # Add MST edges
    for u, v in mst.edges():
        final_G.add_edge(u, v)
        
    # 3. Add other strong edges
    for i, p in enumerate(probs_np):
        if p > 0.5:
            u = triu_indices[0][i].item()
            v = triu_indices[1][i].item()
            if not final_G.has_edge(u, v):
                final_G.add_edge(u, v)
                
    return final_G

def calculate_reward_pure(G):
    """
    Pure Reward: Lambda1 + Matching.
    No penalties needed because G is guaranteed connected.
    """
    try:
        matching = len(nx.max_weight_matching(G, maxcardinality=True))
        eigenvalues = nx.adjacency_spectrum(G)
        lambda_1 = max([val.real for val in eigenvalues])
        return lambda_1 + matching, lambda_1, matching
    except:
        return 100.0, 0, 0

# ==========================================
# 4. MODELS
# ==========================================
class GraphVGAE(nn.Module):
    def __init__(self, num_nodes, latent_dim, hidden_dim):
        super(GraphVGAE, self).__init__()
        
        # ENCODER: Added Batch Normalization to prevent explosion
        self.gin1 = GINConv(nn.Sequential(
            nn.Linear(1, hidden_dim), 
            nn.BatchNorm1d(hidden_dim), # <--- Added
            nn.ReLU(), 
            nn.Linear(hidden_dim, hidden_dim)
        ))
        
        self.gin2 = GINConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), 
            nn.BatchNorm1d(hidden_dim), # <--- Added
            nn.ReLU(), 
            nn.Linear(hidden_dim, hidden_dim)
        ))
        
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # DECODER
        self.decoder_mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), 
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), 
            nn.ReLU(),
            nn.Linear(hidden_dim, NUM_EDGES_POSSIBLE)
        )

    def encode(self, x, edge_index, batch):
        h = self.gin1(x, edge_index)
        h = F.relu(h)
        h = self.gin2(h, edge_index)
        h = F.relu(h)
        g_embed = global_add_pool(h, batch)
        
        mu = self.fc_mu(g_embed)
        logvar = self.fc_logvar(g_embed)
        
        # CRITICAL STABILITY FIX: Hard Clamp
        mu = torch.clamp(mu, min=-10, max=10)
        logvar = torch.clamp(logvar, min=-5, max=5)
        
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder_mlp(z)

    def forward(self, x, edge_index, batch):
        mu, logvar = self.encode(x, edge_index, batch)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

class ScorePredictor(nn.Module):
    """The Compass: Predicts Score from Z"""
    def __init__(self, latent_dim):
        super(ScorePredictor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )
    def forward(self, z): return self.net(z)

# ==========================================
# 5. TRAINING & SEARCH
# ==========================================
def train_vae(dataset):
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    model = GraphVGAE(NUM_NODES, LATENT_DIM, HIDDEN_DIM).to(device)
    
    # Lower LR for stability
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001) 
    
    print("\n--- Training VAE (Map Maker) ---")
    model.train()
    
    for epoch in range(EPOCHS_VAE):
        total_loss = 0
        valid_batches = 0
        
        for data in loader:
            data = data.to(device)
            optimizer.zero_grad()
            
            try:
                pred_logits, mu, logvar = model(data.x, data.edge_index, data.batch)
                targets = data.y.view(pred_logits.shape).to(device)
                
                # RECONSTRUCTION LOSS
                recon = F.binary_cross_entropy_with_logits(pred_logits, targets, reduction='sum')
                
                # KL DIVERGENCE (Analytic)
                kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                
                # Total Loss (Normalized by batch size)
                loss = (recon + 0.005 * kld) / data.num_graphs
                
                if torch.isnan(loss) or torch.isinf(loss):
                    print("Warning: NaN loss detected. Skipping batch.")
                    continue
                
                loss.backward()
                
                # CRITICAL: Gradient Clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                total_loss += loss.item()
                valid_batches += 1
                
            except RuntimeError as e:
                print(f"Runtime Error: {e}")
                continue
            
        avg_loss = total_loss / valid_batches if valid_batches > 0 else 0
        if (epoch+1) % 10 == 0: 
            print(f"Epoch {epoch+1}: Avg Loss {avg_loss:.2f}")
            
    return model

def solve_conjecture_guided(model):
    print("\n--- Starting Iterative Refinement Search ---")
    model.eval()
    predictor = ScorePredictor(LATENT_DIM).to(device)
    pred_optimizer = torch.optim.Adam(predictor.parameters(), lr=LR_PREDICTOR)
    mse_loss = nn.MSELoss()
    
    z_history = []
    score_history = []
    diversity_archive = {}
    
    # Initialize Population
    population = torch.randn(CEM_POPULATION, LATENT_DIM).to(device)
    global_best_score = float('inf')
    
    for iteration in range(CEM_ITERATIONS):
        # --- A. DECODE & EVALUATE ---
        with torch.no_grad():
            logits = model.decode(population)
            probs = torch.sigmoid(logits)
        
        scores_list = []
        real_values = []
        
        # CPU Evaluation Loop
        for idx in range(CEM_POPULATION):
            G = vector_to_graph_connected(probs[idx])
            score, l1, m = calculate_reward_pure(G)
            
            scores_list.append(score)
            real_values.append(score)
            
            # Archive Diversity
            if m not in diversity_archive or score < diversity_archive[m]['score']:
                diversity_archive[m] = {'score': score, 'l1': l1, 'm': m, 'graph': G}
            
            # Global Tracker
            if score < global_best_score:
                global_best_score = score
                print(f"Gen {iteration}: New Global Best! Score {score:.4f} (Match={m}, L1={l1:.2f})")

        # --- B. TRAIN COMPASS ---
        z_history.append(population.clone())
        # FIX: Ensure float32 for training
        score_history.append(torch.tensor(real_values).float().to(device).unsqueeze(1))
        
        if len(z_history) > 4: 
            z_history.pop(0); score_history.pop(0)
            
        train_z = torch.cat(z_history, dim=0)
        train_y = torch.cat(score_history, dim=0)
        
        predictor.train()
        for _ in range(40): 
            pred = predictor(train_z)
            loss = mse_loss(pred, train_y)
            pred_optimizer.zero_grad()
            loss.backward()
            pred_optimizer.step()

        # --- C. SELECT & REFINE (Evolution) ---
        scores_t = torch.tensor(scores_list).float().to(device)
        num_elites = int(CEM_POPULATION * ELITE_FRAC)
        _, top_indices = torch.topk(scores_t, num_elites, largest=False)
        
        # Clone elites for refinement
        elites = population[top_indices].clone().detach()
        elites.requires_grad_(True)
        
        # Optimize Elites using the Compass
        predictor.eval()
        z_optimizer = torch.optim.SGD([elites], lr=0.05)
        
        # Increase steps over time (Fine-tuning)
        steps = GRADIENT_STEPS + int(iteration / 2)
        for _ in range(steps):
            pred_score = predictor(elites).sum()
            z_optimizer.zero_grad()
            pred_score.backward()
            z_optimizer.step()
            
        # --- D. NEXT GENERATION ---
        next_gen_elites = elites.detach()
        
        # Mutation: Create noisy copies of top 5
        mutations = []
        for i in range(min(5, len(next_gen_elites))):
            copies = next_gen_elites[i].repeat(20, 1)
            noise = torch.randn_like(copies) * 0.1 # Small mutations
            mutations.append(copies + noise)
            
        if mutations:
            mutations = torch.cat(mutations, dim=0)
            
        # Fill rest with random
        remaining = CEM_POPULATION - len(next_gen_elites) - (len(mutations) if mutations is not None else 0)
        if remaining > 0:
            random_pop = torch.randn(remaining, LATENT_DIM).to(device)
            # Safe concat
            parts = [next_gen_elites]
            if mutations is not None: parts.append(mutations)
            parts.append(random_pop)
            population = torch.cat(parts, dim=0)
        else:
            # Fallback if elites filled everything
            population = torch.cat([next_gen_elites, mutations], dim=0)[:CEM_POPULATION]

    return diversity_archive

def plot_results(results):
    """Visualizes the best graphs found."""
    sorted_res = sorted(results.values(), key=lambda x: x['score'])
    top_3 = sorted_res[:3]
    
    plt.figure(figsize=(15, 5))
    for i, res in enumerate(top_3):
        G = res['graph']
        plt.subplot(1, 3, i+1)
        try: pos = nx.kamada_kawai_layout(G)
        except: pos = nx.spring_layout(G)
        nx.draw(G, pos, with_labels=True, node_color='#98FB98', node_size=400, edge_color='gray')
        plt.title(f"Score: {res['score']:.4f}\nMatch={res['m']}, L1={res['l1']:.2f}")
    
    plt.tight_layout()
    plt.savefig("honest_results.png")
    print("Results saved to 'honest_results.png'")
    plt.show()

# ==========================================
# 6. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    # 1. Generate Data
    set_seed(22)
    data = generate_agnostic_dataset(num_samples=100000)
    
    # 2. Train VAE
    vae_model = train_vae(data)
    
    # 3. Run Search
    best_results = solve_conjecture_guided(vae_model)
    
    # 4. Report
    print("\n=== FINAL HONEST RESULTS ===")
    bound = np.sqrt(NUM_NODES - 1) + 1
    print(f"Conjecture Bound: {bound:.4f}")
    
    for m in sorted(best_results.keys()):
        r = best_results[m]
        print(f"Matching {m}: Score {r['score']:.4f} (L1={r['l1']:.4f})")
        
    plot_results(best_results)