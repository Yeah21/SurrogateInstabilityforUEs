import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from pyhessian import hessian  # pip install pyhessian
from models import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse

parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Training')
parser.add_argument('--lr', default=0.1, type=float, help='learning rate')
parser.add_argument('--model_type', default='ResNet18', type=str, choices=['ResNet18', 'GoogLeNet', 'VGG19', 'DenseNet121', 'MobileNetV2'], help='model type')
parser.add_argument('--resume', '-r', action='store_true',
                    help='resume from checkpoint')
args = parser.parse_args()

for arg in vars(args):
    print('%s: %s' % (arg, getattr(args, arg)))
# --------------------------------------------------
# 1. Load CIFAR-10
# --------------------------------------------------
transform = transforms.Compose([
    transforms.ToTensor()
])

trainset = torchvision.datasets.CIFAR10(
    root='/slurm/home/xxx/data', train=True, download=True, transform=transform
)

# --------------------------------------------------
# 2. Load your pretrained ResNet-18
#    You must load your own checkpoint here
# --------------------------------------------------

if args.model_type == 'ResNet18':
    model = ResNet18()
elif args.model_type == 'VGG19':
    model = VGG('VGG19')
elif args.model_type == 'GoogLeNet':
    model = GoogLeNet()
elif args.model_type == 'MobileNetV2':
    model = MobileNetV2()
elif args.model_type == 'DenseNet121':
    model = DenseNet121()
else:
    raise NotImplementedError
criterion = nn.CrossEntropyLoss()


# --------------------------------------------------
# 3. Function to compute Hessian w.r.t INPUT
# --------------------------------------------------
import torch
import numpy as np
from pyhessian.utils import (
    hessian_vector_product, group_product, normalization, orthnormal
)
# 如果你的 utils 名字/位置不同，按实际 import 修改

def input_lanczos_eigs(model, x, y, criterion, k=20, maxIter=100, tol=1e-4, device='cuda'):
    """
    Estimate top-k eigenvalues of the input Hessian H_x = d^2 loss / dx^2 for a single sample (x,y),
    using the PyHessian-style Lanczos that relies on the low-level hessian_vector_product utility.

    Returns:
      eigvals: numpy array of approximate Lanczos eigenvalues (sorted ascending)
      T_mat: tridiagonal matrix (numpy) from Lanczos (for debugging/inspection)
    """
    model.to(device).eval()
    x = x.to(device).detach().requires_grad_(True)
    y = y.to(device)

    # forward + first grad (gradsH should be list of grads matching params list)
    logits = model(x)
    loss = criterion(logits, y)

    # gradsH: list (matching 'params' below)
    grad_x = torch.autograd.grad(loss, x, create_graph=True)[0]  # shape same as x
    grad_norm = torch.linalg.vector_norm(grad_x.detach().reshape(-1))
    gradsH = [grad_x]  # make it a list to match pyhessian.utils signature
    params = [x]       # treat input as single "parameter"

    # Lanczos tridiagonalization (PyHessian-like)
    device = x.device
    v = [torch.randn_like(x).to(device)]
    v = normalization(v)  # normalize list-of-tensors vector

    v_list = []
    alpha_list = []
    beta_list = []

    prev_v = None
    for i in range(k):
        # orthonormalize against previous Lanczos vectors (if any)
        v = orthnormal(v, v_list) if len(v_list) > 0 else v
        v_list.append(v)

        # compute Hv using pyhessian low-level hvp utility
        Hv = hessian_vector_product(gradsH, params, v)  # returns list with one tensor

        # α = v^T (H v)
        alpha = group_product(Hv, v)  # scalar tensor
        alpha_list.append(alpha.cpu().item())

        # w = Hv - α v - β_{i-1} v_{i-1}
        if i == 0:
            w = [Hv_i - alpha * v_i for Hv_i, v_i in zip(Hv, v)]
        else:
            # beta_{i-1} is beta_list[-1]
            beta_prev = beta_list[-1]
            w = [
                Hv_i - alpha * v_i - beta_prev * prev_v_i
                for Hv_i, v_i, prev_v_i in zip(Hv, v, prev_v)
            ]

        # β_i = ||w||
        beta = torch.sqrt(group_product(w, w))
        beta_val = beta.cpu().item()
        beta_list.append(beta_val)

        # break if exact breakdown
        if beta_val == 0:
            break

        # prepare next v
        prev_v = v
        v = [wi / beta for wi in w]

    # construct tridiagonal T
    m = len(alpha_list)
    T = np.zeros((m, m), dtype=float)
    for i in range(m):
        T[i, i] = alpha_list[i]
        if i < m-1:
            T[i, i+1] = beta_list[i+1]  # note: in PyHessian indexing beta_list shifts by 1
            T[i+1, i] = beta_list[i+1]

    # eigenvalues of T approximate eigenvalues of H
    eigvals = np.linalg.eigvalsh(T)
    return grad_norm.item(), eigvals, T


lambda_max_epoch=[]
grad_norm_epoch=[]
for epoch in range(200):
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=1, shuffle=False)
    checkpoint = torch.load(f"experiment/{args.model_type}/checkpoint/ckpt-{epoch}.pth")
    # checkpoint = torch.load(f"experiment/{args.model_type}/checkpoint_adv/ckpt{epoch}-epsilon8.0-perturb_steps50-step_size0.4.pth")
    new_state_dict = {}
    for k,v in checkpoint['net'].items():
        new_state_dict[k[7:]] = v
    model.load_state_dict(new_state_dict)
    model.cuda()
    model.eval()
    print('train_acc: ', checkpoint['train_acc'])
    # --------------------------------------------------
    # 4. Loop over CIFAR-10 and estimate expectation
    # --------------------------------------------------
    num_samples = 200   # 为了加速，可改为 10000
    k = 20
    lambda_max_values = []
    grad_norm_values = []

    for i, (x, y) in enumerate(train_loader):
        if i >= num_samples:
            break
        grad_norm, val, _ = input_lanczos_eigs(model, x, y, criterion, k=k, device='cuda')
        max_val = np.max(abs(val))
        grad_norm_values.append(grad_norm)
        lambda_max_values.append(max_val)
        if i%10==0:
            print(f"Epoch {epoch} [{i}] grad_norm = {grad_norm:.4f} lambda_max = {max_val:.4f}")

    print("===============================================")
    mean_lambda_max = sum(lambda_max_values)/len(lambda_max_values)
    mean_grad_norm = sum(grad_norm_values)/len(grad_norm_values)
    print(f"Epoch {epoch} Estimated E[lambda_max] over {num_samples} samples = {mean_lambda_max:.4f}, grad_norm = {mean_grad_norm:.4f}")
    lambda_max_epoch.append(mean_lambda_max)
    grad_norm_epoch.append(mean_grad_norm)
    np.save(f"experiment/surrogate_model_analysis/{args.model_type}_lambda_max_epoch_k{k}_num{num_samples}.npy", np.array(lambda_max_epoch))
    np.save(f"experiment/surrogate_model_analysis/{args.model_type}_grad_norm_epoch_num{num_samples}.npy", np.array(grad_norm_epoch))


    plt.plot(lambda_max_epoch, label="lambda")
    plt.plot(grad_norm_epoch, label="grad")
    # plt.plot(grad_norm_epoch+lambda_max_epoch/2, label="total")
    plt.legend()
    # plt.show()
    plt.savefig(f"experiment/surrogate_model_analysis/{args.model_type}_lambda_max_epoch_k{k}_num{num_samples}.png")
    plt.close()

