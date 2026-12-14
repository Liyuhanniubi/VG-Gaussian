import torch
import torch.nn.functional as F


def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()


def tv_3d_loss(volume, reduction_value=None):
    dx = torch.abs(volume[1:, :, :] - volume[:-1, :, :]).sum()
    dy = torch.abs(volume[:, 1:, :] - volume[:, :-1, :]).sum()
    dz = torch.abs(volume[:, :, 1:] - volume[:, :, :-1]).sum()
    tv = dx + dy + dz
    if reduction_value is not None:
        tv = tv / reduction_value
    return tv
