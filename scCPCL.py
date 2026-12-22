import opt
from encoder import *
import torch


class CMCCA(nn.Module):
    def __init__(self, dim, reduction=16, dropout=0.06, residual_scale=0.2, temperature=1.0, gate_bias=0.0):
        super(CMCCA, self).__init__()
        hidden = max(dim // reduction, 1)
        self.residual_scale = residual_scale
        self.temperature = temperature
        self.dropout = nn.Dropout(dropout)
        self.gate_bias = gate_bias

        self.channel_fc = nn.Sequential(
            nn.Linear(dim * 4, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Sigmoid(),
        )

        self.spatial_fc = nn.Sequential(
            nn.Linear(8, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def _compute_channel_gate(self, z1, z2):
        z1_mean = z1.mean(dim=0)
        z2_mean = z2.mean(0)
        z1_max = z1.max(dim=0).values
        z2_max = z2.max(dim=0).values
        stats = torch.cat([z1_mean, z2_mean, z1_max, z2_max], dim=0)
        gate = self.channel_fc(stats / self.temperature) + self.gate_bias
        return gate.unsqueeze(0).clamp(0.1, 0.9)

    def _compute_spatial_gate(self, z1, z2):
        z1_mean = z1.mean(dim=1, keepdim=True)
        z2_mean = z2.mean(dim=1, keepdim=True)
        z1_max = z1.max(dim=1, keepdim=True).values
        z2_max = z2.max(dim=1, keepdim=True).values
        z1_std = z1.std(dim=1, keepdim=True, unbiased=False)
        z2_std = z2.std(dim=1, keepdim=True, unbiased=False)
        cross_prod = (z1 * z2).mean(dim=1, keepdim=True)
        # cross_cos_sim = F.cosine_similarity(z1, z2, dim=1).unsqueeze(1)
        cross_dist = (z1 - z2).abs().mean(dim=1, keepdim=True)

        feat = torch.cat([
            z1_mean, z2_mean, z1_max, z2_max,
            z1_std, z2_std, cross_prod, cross_dist
        ], dim=1)
        gate = self.spatial_fc(self.dropout(feat)) + self.gate_bias
        return gate.clamp(0.2, 0.8)

    def forward(self, z1, z2):
        channel_gate = self._compute_channel_gate(z1, z2)
        spatial_gate = self._compute_spatial_gate(z1, z2)
        z_attended = z1 * channel_gate * spatial_gate
        z_out = z1 + self.residual_scale * (z_attended - z1)
        return z_out

class scCPCL(nn.Module):
    def __init__(self, gae1, gae2, n_node=None):
        super(scCPCL, self).__init__()

        self.gae1 = gae1  # GAE1
        self.gae2 = gae2  # GAE2

        self.cluster_centers1 = Parameter(torch.Tensor(opt.args.n_clusters, opt.args.n_z), requires_grad=True) 
        self.cluster_centers2 = Parameter(torch.Tensor(opt.args.n_clusters, opt.args.n_z), requires_grad=True)
        torch.nn.init.xavier_normal_(self.cluster_centers1.data)
        torch.nn.init.xavier_normal_(self.cluster_centers2.data)
        self.q_distribution1 = q_distribution(self.cluster_centers1)
        self.q_distribution2 = q_distribution(self.cluster_centers2)

        n_z = opt.args.n_z
        dim_z1 = gae1.encoder.out_dim if hasattr(gae1.encoder, 'out_dim') else n_z
        dim_z2 = gae2.encoder.out_dim if hasattr(gae2.encoder, 'out_dim') else n_z       

        self.cmcca_1 = CMCCA(dim=dim_z1, reduction=16, dropout=0.06, residual_scale=0.2, temperature=1.0, gate_bias=0.0)
        self.cmcca_2 = CMCCA(dim=dim_z2, reduction=16, dropout=0.06, residual_scale=0.2, temperature=1.0, gate_bias=0.0) 

        latent_dropout_p = getattr(opt.args, "latent_dropout", 0.15)
        self.latent_dropout = nn.Dropout(p=latent_dropout_p)

    
    def FIRND(self, adj, z_igae):
        z_i =  z_igae
        zl = torch.spmm(adj, z_i)
        z_tilde=zl

        return z_tilde
    
    def forward(self, x1, adj1, x2, adj2, pretrain=False):

        # node embedding encoded by IGAE
        z_igae1, a_igae1 = self.gae1.encoder(x1, adj1)
        z_igae2, a_igae2 = self.gae2.encoder(x2, adj2)

        z1 = self.FIRND(adj1, z_igae1)
        z2 = self.FIRND(adj2, z_igae2)

        z1_final = self.cmcca_1(z1, z2)
        z2_final = self.cmcca_2(z2, z1)
        
        z1_aug = self.latent_dropout (z1_final)
        z2_aug = self.latent_dropout (z2_final)

        cons = {"z1": z1_final,"z2": z2_final,"z1_aug": z1_aug,"z2_aug": z2_aug}

        # IGAE decoding
        z_hat1, z_adj_hat1 = self.gae1.decoder(z1, adj1)
        a_hat1 = a_igae1 + z_adj_hat1

        z_hat2, z_adj_hat2 = self.gae2.decoder(z2, adj2)
        a_hat2 = a_igae2 + z_adj_hat2

        if not pretrain:
            # the soft assignment distribution Q
            Q1 = self.q_distribution1(z1, z_igae1)
            Q2 = self.q_distribution2(z2, z_igae2)

        else:
            Q1, Q2 = None, None

        return  z_hat1, a_hat1,  z_hat2, a_hat2, Q1, Q2, z1, z2, cons
