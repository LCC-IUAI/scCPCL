import tqdm
from torch.optim import Adam
from time import time
import torch
from utils import *
from encoder import *
from scCPCL import scCPCL
from data_loader import load_data
from ops_loss import SupConLoss

def pecl_loss(cons, aug_ratio):
    z1 = cons["z1"]
    z2 = cons["z2"]
    z1_aug = cons["z1_aug"]
    z2_aug = cons["z2_aug"]

    loss_clean = FeCL_loss([z1, z2])

    loss_aug_1 = FeCL_loss([z1_aug, z2])
    loss_aug_2 = FeCL_loss([z1, z2_aug])

    loss_aug = 0.5 * (loss_aug_1 + loss_aug_2)

    total_loss = ((1.0 - aug_ratio) * loss_clean + aug_ratio * loss_aug)

    details = {"clean": loss_clean.detach(),"aug": loss_aug.detach(),"total": total_loss.detach(),}

    return total_loss, details


def pretrain_gae(model, x, adj):
    print("Pretraining GAE...")
    optimizer = Adam(model.parameters(), lr=opt.args.lr) 
    for epoch in tqdm.tqdm(range(opt.args.rec_epoch)): 
        z, a = model.encoder(x, adj)  
        z_hat, z_adj_hat = model.decoder(z, adj)  
        a_hat = a + z_adj_hat  
        loss_w = F.mse_loss(z_hat, torch.spmm(adj, x)) 
        loss_a = F.mse_loss(a_hat, adj.to_dense())
        loss = loss_w + opt.args.alpha1 * loss_a  

        optimizer.zero_grad()  
        loss.backward()  
        optimizer.step()  
        

def pre_train(model, X1, A1, X2, A2):  
    print("Pretraining fusion model...")
    optimizer = Adam(model.parameters(), lr=opt.args.lr)
    for epoch in tqdm.tqdm(range(opt.args.fus_epoch)):

        # input & output
        Z_hat1, A_hat1,  Z_hat2, A_hat2, _, _, _,_, cons = model(X1, A1, X2, A2, pretrain=True)
        L_PECL, pecl_detail = pecl_loss(cons, aug_ratio=opt.args.pecl_aug_ratio)   
        L_REC1 = reconstruction_loss(X1, A1,  Z_hat1, A_hat1)  
        L_REC2 = reconstruction_loss(X2, A2,  Z_hat2, A_hat2)  
        loss = L_REC1 + L_REC2 + L_PECL

        # optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    torch.save(model.state_dict(), './model_pretrained/{}_pretrain.pkl'.format(opt.args.name))


def train(model, X1, A1, X2, A2, y):
    if not opt.args.pretrain:
        # loading pretrained model
        model.load_state_dict(torch.load('./model_pretrained/{}_pretrain.pkl'.format(opt.args.name), map_location='cpu'))

        with torch.no_grad():  
             _, _, _, _, _, _, Z1, Z2, _ = model(X1, A1, X2, A2)
        
        _, _, _, _, centers1 = clustering(Z1, y)
        _, _, _, _, centers2 = clustering(Z2, y)

        # initialize cluster centers
        model.cluster_centers1.data = torch.tensor(centers1).to(opt.args.device)
        model.cluster_centers2.data = torch.tensor(centers2).to(opt.args.device)
    
    print("Training...")

    optimizer = Adam(model.parameters(), lr=(opt.args.lr))
    pbar = tqdm.tqdm(range(opt.args.epoch), ncols=200, leave=True, dynamic_ncols=True)
    for epoch in pbar:

        # input & output
        Z_hat1, A_hat1, Z_hat2, A_hat2, Q1, Q2, Z1, Z2, cons = model(X1, A1, X2, A2)

        L_PECL, pecl_detail = pecl_loss(cons, aug_ratio=opt.args.pecl_aug_ratio)
        L_REC1 = reconstruction_loss(X1, A1,  Z_hat1, A_hat1)
        L_REC2 = reconstruction_loss(X2, A2,  Z_hat2, A_hat2)
        if opt.args.second_view == 'ADTS':
            if epoch % 400 < 200:
                L_KL1 = distribution_loss(Q1, target_distribution(Q1[0].data))
                L_KL2 = distribution_loss(Q2, target_distribution(Q1[0].data))
            else:
                L_KL1 = distribution_loss(Q1, target_distribution(Q2[0].data))
                L_KL2 = distribution_loss(Q2, target_distribution(Q2[0].data))
        else:
            if epoch % 400 < 200:
                L_KL1 = distribution_loss(Q1, target_distribution(Q2[0].data))
                L_KL2 = distribution_loss(Q2, target_distribution(Q2[0].data))

            else:
                L_KL1 = distribution_loss(Q1, target_distribution(Q1[0].data))
                L_KL2 = distribution_loss(Q2, target_distribution(Q1[0].data))

        loss = L_REC1 + L_REC2 + L_PECL + opt.args.alpha2 * (L_KL1 + L_KL2)
 
        # optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # clustering & evaluation
        ari, nmi, ami, acc, y_pred = assignment((Q1[0]+Q2[0]), y)

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'PECL': f'{L_PECL.item():.4f}',
            'clean': f'{pecl_detail["clean"].item():.4f}',
            'aug': f'{pecl_detail["aug"].item():.4f}',
            'ARI': f'{ari:.4f}',
            'NMI': f'{nmi:.4f}',
            'AMI': f'{ami:.4f}',
            'ACC': f'{acc:.4f}',
        })

        if ari > opt.args.ari:
            opt.args.acc = acc
            opt.args.nmi = nmi
            opt.args.ari = ari
            opt.args.ami = ami
            best_epoch = epoch

    pbar.close()

    print("Best_epoch: {},".format(best_epoch),"ARI: {:.4f},".format(opt.args.ari), "NMI: {:.4f},".format(opt.args.nmi), 
            "AMI: {:.4f}".format(opt.args.ami), "ACC: {:.4f}".format(opt.args.acc))
    print("Final_epoch: {},".format(epoch),"ARI: {:.4f},".format(ari), "NMI: {:.4f},".format(nmi), 
            "AMI: {:.4f}".format(ami), "ACC: {:.4f}".format(acc))
    np.save('./output/{}/seed{}_label.npy'.format(opt.args.name, opt.args.seed), y_pred) 
    np.save('./output/{}/seed{}_z.npy'.format(opt.args.name, opt.args.seed), ((Z1 + Z2) /2).cpu().detach().numpy())  

if __name__ == '__main__':
    # setup
    print("setting:")

    setup_seed(opt.args.seed)

    opt.args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("------------------------------")
    print("dataset       : {}".format(opt.args.name))
    print("device        : {}".format(opt.args.device))
    print("random seed   : {}".format(opt.args.seed))
    print("alpha1 value   : {:.0e}".format(opt.args.alpha1))
    print("alpha2 value : {}".format(opt.args.alpha2))
    print("k value       : {}".format(opt.args.k))
    print("learning rate : {:.0e}".format(opt.args.lr))
    print("------------------------------")

    # load data
    Xr, y, Ar = load_data(opt.args.name, 'RNA', opt.args.method, opt.args.k, show_details=False)
    Xa, y, Aa = load_data(opt.args.name, opt.args.second_view, opt.args.method, opt.args.k, show_details=False)
    opt.args.n_clusters = int(max(y) - min(y) + 1)

    Xr = numpy_to_torch(Xr).to(opt.args.device)  
    Ar = numpy_to_torch(Ar, sparse=True).to(opt.args.device)

    Xa = numpy_to_torch(Xa).to(opt.args.device)
    Aa = numpy_to_torch(Aa, sparse=True).to(opt.args.device)

    opt.args.n_d1 = Xr.shape[1]
    opt.args.n_d2 = Xa.shape[1]

    if opt.args.pretrain: 
        opt.args.dropout = 0.4

    gae1 = IGAE(
        gae_n_enc_1=opt.args.gae_n_enc_1, gae_n_enc_2=opt.args.gae_n_enc_2, 
        gae_n_dec_1=opt.args.gae_n_dec_1, gae_n_dec_2=opt.args.gae_n_dec_2, 
        n_input=opt.args.n_d1, n_z=opt.args.n_z, dropout=opt.args.dropout).to(opt.args.device) 

    gae2 = IGAE(
        gae_n_enc_1=opt.args.gae_n_enc_1, gae_n_enc_2=opt.args.gae_n_enc_2,
        gae_n_dec_1=opt.args.gae_n_dec_1, gae_n_dec_2=opt.args.gae_n_dec_2,
        n_input=opt.args.n_d2, n_z=opt.args.n_z, dropout=opt.args.dropout).to(opt.args.device)

    if opt.args.pretrain: 
        t0 = time()

        pretrain_gae(gae1, Xr, Ar)  
        pretrain_gae(gae2, Xa, Aa)  

        model = scCPCL( gae1, gae2, n_node=Xr.shape[0]).to(opt.args.device)  

        pre_train(model, Xr, Ar, Xa, Aa)  
        t1 = time()
        print("Time_cost: {}".format(t1-t0))
    else:   
        t0 = time()
        model = scCPCL( gae1, gae2, n_node=Xr.shape[0]).to(opt.args.device)  

        train(model, Xr, Ar, Xa, Aa, y)  
        t1 = time()
        print("Time_cost: {}".format(t1-t0))
