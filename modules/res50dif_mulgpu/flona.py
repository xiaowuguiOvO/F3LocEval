import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as fn
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.models.resnet import resnet50
from typing import Optional
from modules.mono.depth_net import depth_feature_res

# +--------------------------------------------------------------------------------
# | New f3dif Model
# +--------------------------------------------------------------------------------

class f3dif(nn.Module):
    def __init__(self, noise_pred_net):
        super().__init__()
        self.vision_encoder = depth_feature_res()
        self.noise_pred_net = noise_pred_net

    def forward(self, func_name, **kwargs):
        if func_name == "vision_encoder":
            features, att = self.vision_encoder(kwargs["obs_img"], mask=kwargs.get("mask"))
            return features
        elif func_name == "noise_pred_net":
            output = self.noise_pred_net(sample=kwargs["sample"], timestep=kwargs["timestep"], global_cond=kwargs["global_cond"])
            return output
        else:
            raise NotImplementedError
# +--------------------------------------------------------------------------------
# | Original Flona Model
# +--------------------------------------------------------------------------------

class flona(nn.Module):
    def __init__(self, vision_encoder, noise_pred_net):
        super(flona, self).__init__()
        self.vision_encoder = vision_encoder
        self.noise_pred_net = noise_pred_net

    def forward(self, func_name, **kwargs):
        if func_name == "vision_encoder":
            output = self.vision_encoder(kwargs["obs_img"], kwargs["floorplan_img"])
        elif func_name == "noise_pred_net":
            output = self.noise_pred_net(sample=kwargs["sample"], timestep=kwargs["timestep"], global_cond=kwargs["global_cond"])
        else:
            raise NotImplementedError
        return output

