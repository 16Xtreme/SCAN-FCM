"""
Authors: Wouter Van Gansbeke, Simon Vandenhende
Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
EPS=1e-8


class MaskedCrossEntropyLoss(nn.Module):
    def __init__(self):
        super(MaskedCrossEntropyLoss, self).__init__()
        
    def forward(self, input, target, mask, weight, reduction='mean'):
        if not (mask != 0).any():
            raise ValueError('Mask in MaskedCrossEntropyLoss is all zeros.')
        target = torch.masked_select(target, mask)
        b, c = input.size()
        n = target.size(0)
        input = torch.masked_select(input, mask.view(b, 1)).view(n, c)
        return F.cross_entropy(input, target, weight = weight, reduction = reduction)


class MaskedSoftCrossEntropyLoss(nn.Module):
    def __init__(self):
        super(MaskedSoftCrossEntropyLoss, self).__init__()

    def forward(self, input_logits, target_prob, mask, weight=None, reduction='mean'):
        if not (mask != 0).any():
            raise ValueError('Mask in MaskedSoftCrossEntropyLoss is all zeros.')
        mask = mask.bool()
        target_prob = target_prob[mask]
        input_logits = input_logits[mask]
        log_prob = F.log_softmax(input_logits, dim=1)
        # Soft-label cross entropy on masked samples.
        loss = -(target_prob * log_prob).sum(dim=1)

        if weight is not None:
            sample_weight = (target_prob * weight.view(1, -1)).sum(dim=1)
            loss = loss * sample_weight

        if reduction == 'mean':
            return loss.mean()
        if reduction == 'sum':
            return loss.sum()
        return loss


class ConfidenceBasedCE(nn.Module):
    def __init__(self, threshold, apply_class_balancing, pseudo_label_type='hard',
                 keep_ratio=None):
        super(ConfidenceBasedCE, self).__init__()
        self.loss = MaskedCrossEntropyLoss()
        self.soft_loss = MaskedSoftCrossEntropyLoss()
        self.softmax = nn.Softmax(dim = 1)
        self.threshold = threshold    
        self.apply_class_balancing = apply_class_balancing
        self.pseudo_label_type = pseudo_label_type
        self.keep_ratio = keep_ratio

    def forward(self, anchors_weak, anchors_strong):
        """
        Loss function during self-labeling

        input: logits for original samples and for its strong augmentations 
        output: cross entropy 
        """
        # Retrieve target and mask based on weakly augmentated anchors
        weak_anchors_prob = self.softmax(anchors_weak)
        max_prob, target = torch.max(weak_anchors_prob, dim = 1)
        mask = max_prob > self.threshold
        if self.keep_ratio is not None:
            k = max(1, int(math.ceil(self.keep_ratio * max_prob.numel())))
            _, topk_idx = torch.topk(max_prob, k=k, largest=True, sorted=False)
            mask = torch.zeros_like(mask)
            mask[topk_idx] = True
        if not mask.any():
            idx = torch.argmax(max_prob)
            mask[idx] = True
        b, c = weak_anchors_prob.size()
        if self.pseudo_label_type == 'hard':
            target_masked = torch.masked_select(target, mask)
            n = target_masked.size(0)
        else:
            n = int(mask.sum().item())
        self.last_stats = {
            'mask_mean': mask.float().mean().item(),
            'max_prob_mean': max_prob.mean().item(),
            'max_prob_max': max_prob.max().item(),
            'keep_ratio': self.keep_ratio,
        }

        # Inputs are strongly augmented anchors
        input_ = anchors_strong

        # Class balancing weights
        if self.apply_class_balancing:
            weight = torch.ones(c).cuda()
            if self.pseudo_label_type == 'hard':
                idx, counts = torch.unique(target_masked, return_counts = True)
                freq = 1 / (counts.float() / n)
                weight[idx] = freq
            else:
                counts = weak_anchors_prob[mask].sum(dim=0)
                freq = 1 / (counts / counts.sum()).clamp_min(EPS)
                weight = freq

        else:
            weight = None
        
        # Loss
        if self.pseudo_label_type == 'hard':
            loss = self.loss(input_, target, mask, weight = weight, reduction='mean')
        elif self.pseudo_label_type == 'soft':
            loss = self.soft_loss(input_, weak_anchors_prob.detach(), mask,
                                  weight=weight, reduction='mean')
        else:
            raise ValueError('Invalid pseudo_label_type {}'.format(self.pseudo_label_type))
        
        return loss


def entropy(x, input_as_probabilities):
    """ 
    Helper function to compute the entropy over the batch 

    input: batch w/ shape [b, num_classes]
    output: entropy value [is ideally -log(num_classes)]
    """

    if input_as_probabilities:
        x_ =  torch.clamp(x, min = EPS)
        b =  x_ * torch.log(x_)
    else:
        b = F.softmax(x, dim = 1) * F.log_softmax(x, dim = 1)

    if len(b.size()) == 2: # Sample-wise entropy
        return -b.sum(dim = 1).mean()
    elif len(b.size()) == 1: # Distribution-wise entropy
        return - b.sum()
    else:
        raise ValueError('Input tensor is %d-Dimensional' %(len(b.size())))


class SCANLoss(nn.Module):
    def __init__(self, entropy_weight = 2.0):
        super(SCANLoss, self).__init__()
        self.softmax = nn.Softmax(dim = 1)
        self.bce = nn.BCELoss()
        self.entropy_weight = entropy_weight # Default = 2.0

    def forward(self, anchors, neighbors):
        """
        input:
            - anchors: logits for anchor images w/ shape [b, num_classes]
            - neighbors: logits for neighbor images w/ shape [b, num_classes]

        output:
            - Loss
        """
        # Softmax
        b, n = anchors.size()
        anchors_prob = self.softmax(anchors)
        positives_prob = self.softmax(neighbors)
       
        # Similarity in output space
        similarity = torch.bmm(anchors_prob.view(b, 1, n), positives_prob.view(b, n, 1)).squeeze()
        ones = torch.ones_like(similarity)
        consistency_loss = self.bce(similarity, ones)
        
        # Entropy loss
        entropy_loss = entropy(torch.mean(anchors_prob, 0), input_as_probabilities = True)

        # Total loss
        total_loss = consistency_loss - self.entropy_weight * entropy_loss
        
        return total_loss, consistency_loss, entropy_loss


class SimCLRLoss(nn.Module):
    # Based on the implementation of SupContrast
    def __init__(self, temperature):
        super(SimCLRLoss, self).__init__()
        self.temperature = temperature

    
    def forward(self, features):
        """
        input:
            - features: hidden feature representation of shape [b, 2, dim]

        output:
            - loss: loss computed according to SimCLR 
        """

        b, n, dim = features.size()
        assert(n == 2)
        mask = torch.eye(b, dtype=torch.float32).cuda()

        contrast_features = torch.cat(torch.unbind(features, dim=1), dim=0)
        anchor = features[:, 0]

        # Dot product
        dot_product = torch.matmul(anchor, contrast_features.T) / self.temperature
        
        # Log-sum trick for numerical stability
        logits_max, _ = torch.max(dot_product, dim=1, keepdim=True)
        logits = dot_product - logits_max.detach()

        mask = mask.repeat(1, 2)
        logits_mask = torch.scatter(torch.ones_like(mask), 1, torch.arange(b).view(-1, 1).cuda(), 0)
        mask = mask * logits_mask

        # Log-softmax
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
        
        # Mean log-likelihood for positive
        loss = - ((mask * log_prob).sum(1) / mask.sum(1)).mean()

        return loss
