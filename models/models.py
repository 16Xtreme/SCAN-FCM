"""
Authors: Wouter Van Gansbeke, Simon Vandenhende
Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveModel(nn.Module):
    def __init__(self, backbone, head='mlp', features_dim=128):
        super(ContrastiveModel, self).__init__()
        self.backbone = backbone['backbone']
        self.backbone_dim = backbone['dim']
        self.head = head
 
        if head == 'linear':
            self.contrastive_head = nn.Linear(self.backbone_dim, features_dim)

        elif head == 'mlp':
            self.contrastive_head = nn.Sequential(
                    nn.Linear(self.backbone_dim, self.backbone_dim),
                    nn.ReLU(), nn.Linear(self.backbone_dim, features_dim))
        
        else:
            raise ValueError('Invalid head {}'.format(head))

    def forward(self, x):
        features = self.contrastive_head(self.backbone(x))
        features = F.normalize(features, dim = 1)
        return features


class ClusteringModel(nn.Module):
    def __init__(self, backbone, nclusters, nheads=1, head_type='linear',
                 head_kwargs=None):
        super(ClusteringModel, self).__init__()
        self.backbone = backbone['backbone']
        self.backbone_dim = backbone['dim']
        self.nheads = nheads
        assert(isinstance(self.nheads, int))
        assert(self.nheads > 0)
        self.head_type = head_type
        head_kwargs = head_kwargs or {}
        if self.head_type == 'linear':
            self.cluster_head = nn.ModuleList(
                [nn.Linear(self.backbone_dim, nclusters) for _ in range(self.nheads)]
            )
        elif self.head_type == 'fcm':
            self.cluster_head = nn.ModuleList(
                [FCMHead(self.backbone_dim, nclusters, **head_kwargs) for _ in range(self.nheads)]
            )
        else:
            raise ValueError('Invalid head_type {}'.format(self.head_type))

    def forward(self, x, forward_pass='default'):
        if forward_pass == 'default':
            features = self.backbone(x)
            out = [cluster_head(features) for cluster_head in self.cluster_head]

        elif forward_pass == 'backbone':
            out = self.backbone(x)

        elif forward_pass == 'head':
            out = [cluster_head(x) for cluster_head in self.cluster_head]

        elif forward_pass == 'return_all':
            features = self.backbone(x)
            out = {'features': features, 'output': [cluster_head(features) for cluster_head in self.cluster_head]}
        
        else:
            raise ValueError('Invalid forward pass {}'.format(forward_pass))        

        return out


class FCMHead(nn.Module):
    def __init__(self, in_dim, nclusters, m=2.0, eps=1e-8, normalize=False):
        super(FCMHead, self).__init__()
        self.centers = nn.Parameter(torch.randn(nclusters, in_dim))
        self.m = float(m)
        self.eps = float(eps)
        self.normalize = bool(normalize)

    def forward(self, features):
        if self.normalize:
            features = F.normalize(features, dim=1)
            centers = F.normalize(self.centers, dim=1)
        else:
            centers = self.centers

        dist2 = torch.cdist(features, centers, p=2).pow(2).clamp_min(self.eps)
        inv_m = 1.0 / (self.m - 1.0)
        # FCM membership from pairwise distance ratios.
        ratio = (dist2.unsqueeze(2) / dist2.unsqueeze(1)).pow(inv_m)
        membership = 1.0 / ratio.sum(dim=2)
        membership = membership / membership.sum(dim=1, keepdim=True)
        logits = torch.log(membership.clamp_min(self.eps))
        return logits
