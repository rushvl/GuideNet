#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @Filename:    test.py
# @Project:     GuideNet
# @Author:      Antigravity
# @Time:        2026/05/27

import os
import torch
import yaml
from easydict import EasyDict as edict
import datasets

# Select CPU or GPU automatically
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def test():
    net.eval()
    print(f"Testing and saving prediction images on {device}...")
    for batch_idx, (rgb, lidar, _, idx, ori_size) in enumerate(testloader):
        rgb, lidar = rgb.to(device), lidar.to(device)
        with torch.no_grad():
            if config.tta:
                rgbf = torch.flip(rgb, [-1])
                lidarf = torch.flip(lidar, [-1])
                rgbs = torch.cat([rgb, rgbf], 0)
                lidars = torch.cat([lidar, lidarf], 0)
                depth_preds, = net(rgbs, lidars)
                depth_pred, depth_predf = depth_preds.split(depth_preds.shape[0] // 2)
                depth_predf = torch.flip(depth_predf, [-1])
                depth_pred = (depth_pred + depth_predf) / 2.
            else:
                depth_pred, = net(rgb, lidar)
            depth_pred[depth_pred < 0] = 0
            
        depth_pred = depth_pred.cpu().squeeze(1).numpy()
        idx_np = idx.cpu().squeeze(1).numpy()
        ori_size_np = ori_size.cpu().numpy()
        name = [testset.names[i] for i in idx_np]
        save_result(config, depth_pred, name, ori_size_np)
        
        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(testloader):
            print(f"Batch [{batch_idx+1}/{len(testloader)}] Processed")

def load_checkpoint(config, model, device):
    env_name = config.name + '_' + str(config.resume_seed)
    cp_path = os.path.join('checkpoints', env_name, 'result.pth')
    print(f"Loading checkpoint from: {cp_path}")
    
    state_dict = torch.load(cp_path, map_location=device)['net']
    
    # Check if the current model is wrapped in DataParallel
    is_dp = isinstance(model, torch.nn.DataParallel) or (hasattr(model, '__class__') and model.__class__.__name__ == 'DataParallelModel')
    
    # Re-map keys if there's a mismatch between DataParallel wrapping
    new_state_dict = {}
    for k, v in state_dict.items():
        has_module = k.startswith('module.')
        if is_dp and not has_module:
            new_state_dict['module.' + k] = v
        elif not is_dp and has_module:
            new_state_dict[k[7:]] = v  # Strip 'module.'
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict, strict=True)
    print("Checkpoint loaded successfully.")
    return model

if __name__ == '__main__':
    # You can choose between 'GNS.yaml' or 'GN.yaml'
    config_name = 'GNS.yaml'
    config_path = os.path.join('configs', config_name)
    
    with open(config_path, 'r') as file:
        config_data = yaml.load(file, Loader=yaml.FullLoader)
    config = edict(config_data)
    print(f"Using configuration: {config.name}")
    
    # Use GPU index from config if CUDA is available
    if device.type == 'cuda':
        os.environ["CUDA_VISIBLE_DEVICES"] = ','.join([str(gpu_id) for gpu_id in config.gpu_ids])
        
    from utils import *

    test_transform = init_aug(config.test_aug_configs)
    
    # Extract dataset parameter without modifying original config dict in-place
    data_config_copy = {k: v.copy() for k, v in config.data_config.items()}
    key, params = data_config_copy.popitem()
    dataset = getattr(datasets, key)
    
    # Test dataset does not have groundtruth depth
    testset = dataset(**params, mode='test', transform=test_transform, return_idx=True, return_size=True)
    testloader = torch.utils.data.DataLoader(testset, batch_size=config.batch_size, num_workers=0,
                                             shuffle=False, pin_memory=(device.type == 'cuda'))
    print(f"Loaded test dataset with {len(testset)} images.")
    
    net = init_net(config)
    net.to(device)
    
    # Wrap model if running on GPU
    if device.type == 'cuda':
        try:
            import encoding
            net = encoding.parallel.DataParallelModel(net)
        except ImportError:
            print("Notice: 'encoding' package not found, falling back to torch.nn.DataParallel.")
            net = torch.nn.DataParallel(net)
    else:
        print("Notice: Running on CPU, skipping DataParallel wrapping.")
        
    torch.backends.cudnn.benchmark = True
    
    # Load the pretrained weights
    net = load_checkpoint(config, net, device)
    
    test()
