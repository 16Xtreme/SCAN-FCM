"""
Authors: Wouter Van Gansbeke, Simon Vandenhende
Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)
"""
import argparse
import os
import torch
import torch.nn.functional as F

from utils.config import create_config
from utils.common_config import get_train_dataset, get_train_transformations,\
                                get_val_dataset, get_val_transformations,\
                                get_train_dataloader, get_val_dataloader,\
                                get_optimizer, get_model, adjust_learning_rate,\
                                get_criterion
from utils.ema import EMA
from utils.evaluate_utils import get_predictions, hungarian_evaluate
from utils.train_utils import selflabel_train
from termcolor import colored

# Parser
parser = argparse.ArgumentParser(description='Self-labeling')
parser.add_argument('--config_env',
                    help='Config file for the environment')
parser.add_argument('--config_exp',
                    help='Config file for the experiment')
args = parser.parse_args()

def init_fcm_centers_from_scan(model, train_loader, scan_ckpt_path, device,
                               head_idx=0, normalize_feats=True):
    if not scan_ckpt_path or not os.path.exists(scan_ckpt_path):
        raise ValueError('SCAN checkpoint not found: {}'.format(scan_ckpt_path))
    ckpt = torch.load(scan_ckpt_path, map_location='cpu')
    if isinstance(ckpt, dict) and 'model' in ckpt:
        state = ckpt['model']
    elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state = ckpt['state_dict']
    else:
        state = ckpt

    w_key = 'cluster_head.{}.weight'.format(head_idx)
    b_key = 'cluster_head.{}.bias'.format(head_idx)
    if w_key not in state:
        raise ValueError('SCAN checkpoint missing {}'.format(w_key))

    w = state[w_key]
    b = state[b_key] if b_key in state else None
    k, d = w.shape
    linear_head = torch.nn.Linear(d, k, bias=b is not None).to(device)
    linear_head.weight.data.copy_(w.to(device))
    if b is not None:
        linear_head.bias.data.copy_(b.to(device))

    sums = torch.zeros((k, d), device=device)
    counts = torch.zeros((k,), device=device)
    model.eval()
    with torch.no_grad():
        for batch in train_loader:
            images = batch['image'].to(device, non_blocking=True)
            feats = model(images, forward_pass='backbone')
            if normalize_feats:
                feats = F.normalize(feats, dim=1)
            logits = linear_head(feats)
            assign = torch.argmax(logits, dim=1)
            for cls in range(k):
                mask = assign == cls
                if mask.any():
                    sums[cls] += feats[mask].sum(dim=0)
                    counts[cls] += mask.sum()

    empty = counts == 0
    centers = torch.zeros((k, d), device=device)
    centers[~empty] = sums[~empty] / counts[~empty].unsqueeze(1)
    if empty.any():
        fallback = centers[~empty].mean(dim=0)
        centers[empty] = fallback

    fcm_head = model.cluster_head[head_idx]
    fcm_head.centers.data.copy_(centers)
    print('[Init] FCM centers initialized from SCAN head, empty_clusters={}'.format(int(empty.sum().item())))


def main():
    # Retrieve config file
    p = create_config(args.config_env, args.config_exp)
    print(colored(p, 'red'))

    # Get model
    print(colored('Retrieve model', 'blue'))
    init_from = p.get('selflabel_init', 'scan')
    pretrain_path = p['scan_model'] if init_from == 'scan' else p['pretext_model']
    model = get_model(p, pretrain_path)
    print(model)
    model = torch.nn.DataParallel(model)
    model = model.cuda()

    # Get criterion
    print(colored('Get loss', 'blue'))
    criterion = get_criterion(p)
    criterion.cuda()
    print(criterion)

    # CUDNN
    print(colored('Set CuDNN benchmark', 'blue')) 
    torch.backends.cudnn.benchmark = True

    # Dataset
    print(colored('Retrieve dataset', 'blue'))
    
    # Transforms 
    strong_transforms = get_train_transformations(p)
    val_transforms = get_val_transformations(p)
    train_dataset = get_train_dataset(p, {'standard': val_transforms, 'augment': strong_transforms},
                                        split='train', to_augmented_dataset=True) 
    train_dataloader = get_train_dataloader(p, train_dataset)
    val_dataset = get_val_dataset(p, val_transforms) 
    val_dataloader = get_val_dataloader(p, val_dataset)
    print(colored('Train samples %d - Val samples %d' %(len(train_dataset), len(val_dataset)), 'yellow'))

    # Optional FCM initialization from SCAN head
    if p.get('head_type', 'linear') == 'fcm':
        scan_ckpt_path = None
        for key in ('scan_checkpoint', 'scan_model', 'pretext_model'):
            cand = p.get(key, None)
            if cand and os.path.exists(cand):
                scan_ckpt_path = cand
                break
        normalize_feats = p.get('head_kwargs', {}).get('normalize', True)
        init_fcm_centers_from_scan(model.module, train_dataloader, scan_ckpt_path,
                                   device='cuda', head_idx=0, normalize_feats=normalize_feats)

    # Optimizer
    print(colored('Retrieve optimizer', 'blue'))
    optimizer = get_optimizer(p, model)
    print(optimizer)

    # Checkpoint
    if os.path.exists(p['selflabel_checkpoint']):
        print(colored('Restart from checkpoint {}'.format(p['selflabel_checkpoint']), 'blue'))
        checkpoint = torch.load(p['selflabel_checkpoint'], map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])        
        start_epoch = checkpoint['epoch']

    else:
        print(colored('No checkpoint file at {}'.format(p['selflabel_checkpoint']), 'blue'))
        start_epoch = 0

    # EMA
    if p['use_ema']:
        ema = EMA(model, alpha=p['ema_alpha'])
    else:
        ema = None

    # Threshold schedule (optional)
    threshold_schedule = p.get('threshold_schedule', {})
    schedule_enabled = bool(threshold_schedule.get('enabled', False))
    warmup_epochs = int(threshold_schedule.get('warmup_epochs', 0))
    schedule_start = float(threshold_schedule.get('start', p['confidence_threshold']))
    schedule_end = float(threshold_schedule.get('end', p['confidence_threshold']))
    # Keep-ratio schedule (optional)
    keep_ratio_schedule = p.get('keep_ratio_schedule', {})
    keep_ratio_enabled = bool(keep_ratio_schedule.get('enabled', False))
    keep_ratio_start_epoch = int(keep_ratio_schedule.get('start_epoch', 0))
    keep_ratio_mid_epoch = int(keep_ratio_schedule.get('mid_epoch', 0))
    keep_ratio_start = keep_ratio_schedule.get('start_ratio', None)
    keep_ratio_end = keep_ratio_schedule.get('end_ratio', None)
    # Refinement warmup (optional, defaults to enabled for stability).
    refinement_warmup = p.get('refinement_warmup', None)
    if refinement_warmup is None:
        refinement_warmup = {
            'enabled': True,
            'epochs': 20,
            'disable_keep_ratio': True,
            'disable_class_balancing': True,
        }
    warmup_enabled = bool(refinement_warmup.get('enabled', True))
    warmup_epochs = int(refinement_warmup.get('epochs', 20))
    warmup_disable_keep_ratio = bool(refinement_warmup.get('disable_keep_ratio', True))
    warmup_disable_class_balancing = bool(refinement_warmup.get('disable_class_balancing', True))
    base_apply_class_balancing = bool(p.get('criterion_kwargs', {}).get('apply_class_balancing', False))
    base_keep_ratio = getattr(criterion, 'keep_ratio', None)

    # Main loop
    print(colored('Starting main loop', 'blue'))
    best_acc = -1.0

    for epoch in range(start_epoch, p['epochs']):
        print(colored('Epoch %d/%d' %(epoch+1, p['epochs']), 'yellow'))
        print(colored('-'*10, 'yellow'))

        # Update threshold if scheduling is enabled.
        if schedule_enabled:
            if epoch < warmup_epochs:
                threshold = schedule_start
            else:
                denom = max(1, p['epochs'] - warmup_epochs - 1)
                progress = float(epoch - warmup_epochs) / float(denom)
                threshold = schedule_start + progress * (schedule_end - schedule_start)
            criterion.threshold = threshold
            print('Adjusted confidence threshold to {:.5f}'.format(threshold))
        # Refinement warmup to stabilize early training.
        if warmup_enabled and epoch < warmup_epochs:
            if warmup_disable_keep_ratio:
                criterion.keep_ratio = None
            if warmup_disable_class_balancing:
                criterion.apply_class_balancing = False
            print('Refinement warmup active: keep_ratio=None, class_balancing=False')
        else:
            # Update keep_ratio if scheduling is enabled; otherwise restore baseline.
            if keep_ratio_enabled:
                if epoch < keep_ratio_start_epoch:
                    criterion.keep_ratio = None
                elif epoch < keep_ratio_mid_epoch:
                    criterion.keep_ratio = keep_ratio_start
                else:
                    criterion.keep_ratio = keep_ratio_end
            elif warmup_disable_keep_ratio:
                criterion.keep_ratio = base_keep_ratio
            # Disable class balancing when top-p refinement is active.
            if criterion.keep_ratio is not None:
                criterion.apply_class_balancing = False
            else:
                criterion.apply_class_balancing = base_apply_class_balancing
            print('Refinement warmup ended: keep_ratio={}, class_balancing={}'.format(
                criterion.keep_ratio, criterion.apply_class_balancing))

        # Adjust lr
        lr = adjust_learning_rate(p, optimizer, epoch)
        print('Adjusted learning rate to {:.5f}'.format(lr))

        # Perform self-labeling 
        print('Train ...')
        selflabel_train(train_dataloader, model, criterion, optimizer, epoch, ema=ema)

        # Evaluate (To monitor progress - Not for validation)
        print('Evaluate ...')
        predictions = get_predictions(p, val_dataloader, model)
        clustering_stats = hungarian_evaluate(0, predictions, compute_confusion_matrix=False) 
        print(clustering_stats)
        if clustering_stats['ACC'] > best_acc:
            best_acc = clustering_stats['ACC']
            torch.save({'model': model.module.state_dict(), 'epoch': epoch + 1, 'acc': best_acc},
                       os.path.join(p['selflabel_dir'], 'best_checkpoint.pth.tar'))
            torch.save(model.module.state_dict(), os.path.join(p['selflabel_dir'], 'best_model.pth.tar'))

        # Checkpoint
        print('Checkpoint ...')
        torch.save({'optimizer': optimizer.state_dict(), 'model': model.state_dict(), 
                    'epoch': epoch + 1}, p['selflabel_checkpoint'])
        torch.save(model.module.state_dict(), p['selflabel_model'])

        print(f"epoch={epoch} threshold={criterion.threshold}")

    
    # Evaluate and save the final model
    print(colored('Evaluate model at the end', 'blue'))
    predictions = get_predictions(p, val_dataloader, model)
    clustering_stats = hungarian_evaluate(0, predictions, 
                                class_names=val_dataset.classes,
                                compute_confusion_matrix=True,
                                confusion_matrix_file=os.path.join(p['selflabel_dir'], 'confusion_matrix.png'))
    print(clustering_stats)
    torch.save(model.module.state_dict(), p['selflabel_model'])


if __name__ == "__main__":
    main()
