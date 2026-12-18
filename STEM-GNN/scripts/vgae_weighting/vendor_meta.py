"""Metattack (Meta-Self) and its approximation (A-Meta-Self), adapted from DeepRobust 0.2.10.

Source: deeprobust/graph/global_attack/mettack.py, global_attack/base_attack.py, graph/defense/gcn.py and
graph/utils.py of the deeprobust==0.2.10 wheel (sha256 8902118c9c075638488fd57c3b43d82d1709bbb431b5bd828583cb26d6b42526),
MIT License, Copyright (c) 2019 DSE-MSU. Paper: Zugner and Gunnemann, "Adversarial Attacks on Graph Neural
Networks via Meta Learning", ICLR 2019.

Only the structure attack is kept. Changes from the source, none of which changes the mathematics:
  1. Products are evaluated as adj_norm @ (hidden @ w) instead of (adj_norm @ hidden) @ w (associativity).
  2. Symmetric normalisation scales rows and columns by a vector instead of multiplying by diag matrices.
  3. The log-likelihood degree constraint is not available (the study runs with ll_constraint=False, as in
     Pro-GNN's attack scripts), and features are dense tensors.
  4. Prints and progress bars are removed; every flip is recorded in order in `self.flips`.
`exact_order=True` restores the source's evaluation order and normalisation, for the equivalence selfcheck.
"""
import math
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.nn.parameter import Parameter


# ------------------------------------------------------------------ helpers (graph/utils.py)
def normalize_adj_tensor(adj, exact_order=False):
    """D^-1/2 (A + I) D^-1/2 for a dense adjacency tensor."""
    mx = adj + torch.eye(adj.shape[0], device=adj.device, dtype=adj.dtype)
    r_inv = mx.sum(1).pow(-0.5).flatten()
    r_inv[torch.isinf(r_inv)] = 0.0
    if exact_order:
        r_mat_inv = torch.diag(r_inv)
        return (r_mat_inv @ mx) @ r_mat_inv
    return r_inv.unsqueeze(1) * mx * r_inv.unsqueeze(0)


def unravel_index(index, shape):
    return torch.div(index, shape[1], rounding_mode="trunc"), index % shape[1]


def propagate(adj_norm, hidden, w, exact_order):
    return adj_norm @ hidden @ w if exact_order else adj_norm @ (hidden @ w)


# ------------------------------------------------------------------ surrogate (graph/defense/gcn.py)
class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, with_bias=True):
        super().__init__()
        self.weight = Parameter(torch.empty(in_features, out_features))
        self.bias = Parameter(torch.empty(out_features)) if with_bias else None
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x, adj):
        out = adj @ (x @ self.weight)
        return out + self.bias if self.bias is not None else out


class GCN(nn.Module):
    """Two-layer GCN; with_relu=False and with_bias=False give Metattack's linearised surrogate."""

    def __init__(self, nfeat, nhid, nclass, dropout=0.5, lr=0.01, weight_decay=5e-4, with_relu=True, with_bias=True):
        super().__init__()
        self.nfeat, self.hidden_sizes, self.nclass = nfeat, [nhid], nclass
        self.gc1, self.gc2 = GraphConvolution(nfeat, nhid, with_bias), GraphConvolution(nhid, nclass, with_bias)
        self.dropout, self.lr = dropout, lr
        self.weight_decay = weight_decay if with_relu else 0
        self.with_relu, self.with_bias = with_relu, with_bias
        self.output = None

    def forward(self, x, adj):
        x = self.gc1(x, adj)
        if self.with_relu:
            x = F.relu(x)
        x = F.dropout(x, self.dropout, training=self.training)
        return F.log_softmax(self.gc2(x, adj), dim=1)

    def fit(self, features, adj, labels, idx_train, idx_val, train_iters=200, patience=30, exact_order=False):
        """The source's _train_with_early_stopping (validation loss, patience)."""
        self.gc1.reset_parameters()
        self.gc2.reset_parameters()
        adj_norm = normalize_adj_tensor(adj, exact_order)
        opt = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best_loss, wait, weights = 100, patience, None
        for i in range(train_iters):
            self.train()
            opt.zero_grad()
            F.nll_loss(self.forward(features, adj_norm)[idx_train], labels[idx_train]).backward()
            opt.step()
            self.eval()
            output = self.forward(features, adj_norm)
            loss_val = F.nll_loss(output[idx_val], labels[idx_val])
            if best_loss > loss_val:
                best_loss, wait = loss_val, patience
                self.output, weights = output, deepcopy(self.state_dict())
            else:
                wait -= 1
            if i > patience and wait <= 0:
                break
        self.load_state_dict(weights)


# ------------------------------------------------------------------ attacks (global_attack/mettack.py)
class BaseMeta(nn.Module):
    def __init__(self, model, nnodes, lambda_, device, exact_order):
        super().__init__()
        self.surrogate, self.nnodes, self.lambda_, self.device = model, nnodes, lambda_, device
        self.exact_order = exact_order
        self.nclass, self.nfeat, self.hidden_sizes = model.nclass, model.nfeat, model.hidden_sizes
        self.with_relu = model.with_relu
        self.adj_changes = Parameter(torch.zeros(nnodes, nnodes, device=device))
        self.flips = []

    def get_modified_adj(self, ori_adj):
        changes = self.adj_changes - torch.diag(torch.diag(self.adj_changes, 0))
        changes = torch.clamp(changes + changes.t(), -1, 1)
        return changes + ori_adj

    def filter_potential_singletons(self, modified_adj):
        """Mask entries whose flip would leave a node of degree 1 without its only edge."""
        degree_one = modified_adj.sum(0) == 1
        l_and = degree_one.repeat(modified_adj.shape[0], 1).float() * modified_adj
        return 1 - (l_and + l_and.t())

    def self_training_label(self, labels, idx_train):
        labels_st = self.surrogate.output.argmax(1)
        labels_st[idx_train] = labels[idx_train]
        return labels_st

    def get_adj_score(self, adj_grad, modified_adj):
        score = adj_grad * (-2 * modified_adj + 1)
        score = score - score.min()
        score = score - torch.diag(torch.diag(score, 0))
        return score * self.filter_potential_singletons(modified_adj)

    def flip(self, score, modified_adj):
        row, col = unravel_index(torch.argmax(score), modified_adj.shape)
        sign = -2 * modified_adj[row][col] + 1
        self.adj_changes.data[row][col] += sign
        self.adj_changes.data[col][row] += sign
        self.flips.append((int(row), int(col), int(sign.item())))

    def attack_loss(self, output, labels, labels_st, idx_train, idx_unlabeled):
        loss_labeled = F.nll_loss(output[idx_train], labels[idx_train])
        loss_unlabeled = F.nll_loss(output[idx_unlabeled], labels_st[idx_unlabeled])
        if self.lambda_ == 1:
            return loss_labeled, loss_labeled
        if self.lambda_ == 0:
            return loss_labeled, loss_unlabeled
        return loss_labeled, self.lambda_ * loss_labeled + (1 - self.lambda_) * loss_unlabeled


class Metattack(BaseMeta):
    """Exact meta-gradients through train_iters steps of SGD with momentum on the linearised surrogate."""

    def __init__(self, model, nnodes, device="cpu", lambda_=0.0, train_iters=100, lr=0.1, momentum=0.9, exact_order=False):
        super().__init__(model, nnodes, lambda_, device, exact_order)
        self.momentum, self.lr, self.train_iters = momentum, lr, train_iters
        sizes = [self.nfeat] + self.hidden_sizes + [self.nclass]
        self.weights = [Parameter(torch.zeros(a, b, device=device)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.w_velocities = [torch.zeros(w.shape, device=device) for w in self.weights]
        self._initialize()

    def _initialize(self):
        for w, v in zip(self.weights, self.w_velocities):
            stdv = 1.0 / math.sqrt(w.size(1))
            w.data.uniform_(-stdv, stdv)
            v.data.fill_(0)

    def forward_logits(self, features, adj_norm):
        hidden = features
        for ix, w in enumerate(self.weights):
            hidden = propagate(adj_norm, hidden, w, self.exact_order)
            if self.with_relu and ix != len(self.weights) - 1:
                hidden = F.relu(hidden)
        return F.log_softmax(hidden, dim=1)

    def inner_train(self, features, adj_norm, idx_train, labels):
        self._initialize()
        for ix in range(len(self.weights)):
            self.weights[ix] = self.weights[ix].detach().requires_grad_(True)
            self.w_velocities[ix] = self.w_velocities[ix].detach().requires_grad_(True)
        for _ in range(self.train_iters):
            output = self.forward_logits(features, adj_norm)
            loss = F.nll_loss(output[idx_train], labels[idx_train])
            grads = torch.autograd.grad(loss, self.weights, create_graph=True)
            self.w_velocities = [self.momentum * v + g for v, g in zip(self.w_velocities, grads)]
            self.weights = [w - self.lr * v for w, v in zip(self.weights, self.w_velocities)]

    def attack(self, features, ori_adj, labels, idx_train, idx_unlabeled, n_perturbations):
        labels_st = self.self_training_label(labels, idx_train)
        for _ in range(n_perturbations):
            modified_adj = self.get_modified_adj(ori_adj)
            adj_norm = normalize_adj_tensor(modified_adj, self.exact_order)
            self.inner_train(features, adj_norm, idx_train, labels)
            output = self.forward_logits(features, adj_norm)
            _, loss = self.attack_loss(output, labels, labels_st, idx_train, idx_unlabeled)
            adj_grad = torch.autograd.grad(loss, self.adj_changes)[0]
            self.flip(self.get_adj_score(adj_grad, modified_adj), modified_adj)
        return self.get_modified_adj(ori_adj).detach()


class MetaApprox(BaseMeta):
    """Approximate meta-gradients: the attack gradient summed over the surrogate's Adam training steps."""

    def __init__(self, model, nnodes, device="cpu", lambda_=0.0, train_iters=100, lr=0.01, with_bias=False, exact_order=False):
        super().__init__(model, nnodes, lambda_, device, exact_order)
        self.lr, self.train_iters, self.with_bias = lr, train_iters, with_bias
        self.adj_grad_sum = torch.zeros(nnodes, nnodes, device=device)
        sizes = [self.nfeat] + self.hidden_sizes + [self.nclass]
        self.weights = [Parameter(torch.zeros(a, b, device=device)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.biases = [Parameter(torch.zeros(b, device=device)) for b in sizes[1:]]
        self._initialize()

    def _initialize(self):
        for w, b in zip(self.weights, self.biases):
            stdv = 1.0 / math.sqrt(w.size(1))
            w.data.uniform_(-stdv, stdv)
            b.data.uniform_(-stdv, stdv)
        self.optimizer = optim.Adam(self.weights + self.biases, lr=self.lr)

    def inner_train(self, features, modified_adj, idx_train, idx_unlabeled, labels, labels_st):
        adj_norm = normalize_adj_tensor(modified_adj, self.exact_order)
        with_bias = self.with_bias  # the attack's own flag (default False), as in the source
        for _ in range(self.train_iters):
            hidden = features
            for ix, w in enumerate(self.weights):
                hidden = propagate(adj_norm, hidden, w, self.exact_order) + (self.biases[ix] if with_bias else 0)
                if self.with_relu:  # the source applies the activation after every layer here
                    hidden = F.relu(hidden)
            output = F.log_softmax(hidden, dim=1)
            loss_labeled, loss = self.attack_loss(output, labels, labels_st, idx_train, idx_unlabeled)
            self.optimizer.zero_grad()
            loss_labeled.backward(retain_graph=True)
            self.adj_changes.grad.zero_()
            self.adj_grad_sum += torch.autograd.grad(loss, self.adj_changes, retain_graph=True)[0]
            self.optimizer.step()

    def attack(self, features, ori_adj, labels, idx_train, idx_unlabeled, n_perturbations):
        labels_st = self.self_training_label(labels, idx_train)
        for _ in range(n_perturbations):
            self._initialize()
            modified_adj = self.get_modified_adj(ori_adj)
            self.adj_grad_sum.data.fill_(0)
            self.inner_train(features, modified_adj, idx_train, idx_unlabeled, labels, labels_st)
            self.flip(self.get_adj_score(self.adj_grad_sum, modified_adj), modified_adj)
        return self.get_modified_adj(ori_adj).detach()
