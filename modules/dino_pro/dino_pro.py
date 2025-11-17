import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as fn
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.models.resnet import resnet50
from typing import Optional
from model.mono.depth_net import depth_feature_res
from torchvision.transforms import Compose
import cv2
from collections import OrderedDict
from model.depth_anything_v2.dinov2 import DINOv2
from model.depth_anything_v2.util.blocks import FeatureFusionBlock, _make_scratch
from model.depth_anything_v2.util.transform import Resize, NormalizeImage, PrepareForNet

def _make_fusion_block(features, use_bn, size=None):
    return FeatureFusionBlock(
        features,
        nn.ReLU(False),
        deconv=False,
        bn=use_bn,
        expand=False,
        align_corners=True,
        size=size,
    )

class DinoPro(nn.Module):
    def __init__(self, noise_pred_net, encoder="vits"):
        super().__init__()

        self.params = torch.load('checkpoints/depth_anything_v2_vits.pth', map_location=torch.device('cuda'))
        self.pretrained = DINOv2(model_name=encoder)

        # 3. 分别抽取对应前缀的键值(only first three layers)
        pretrained_dict = OrderedDict()
        for k, v in self.params.items():
            if k.startswith('pretrained.'):
                if (k.startswith('pretrained.blocks.') and int(k[18]) >= 4) or \
                        k.startswith('pretrained.blocks.10') or k.startswith('pretrained.blocks.11'):
                    continue
                else:
                    pretrained_dict[k[11:]] = v

        # 4. 加载（严格模式，一旦漏 key 会提醒）
        self.pretrained.load_state_dict(pretrained_dict, strict=True)

        self.vision_encoder = depth_feature_res()
        self.noise_pred_net = noise_pred_net
        

    def forward(self, func_name, **kwargs):
        if func_name == "vision_encoder":
            x = kwargs["obs_img"]
            pretrain_features = self.pretrained.get_intermediate_layers(x, [1, 2, 3], return_class_token=True) ## vitb
            # [B, 384, 37, 50]  --> [B, 128, 30, 40]

            features = pretrain_features[2][0] # 第三层的patch tokens
            B, _, D = features.shape # B=26, D=384
            features = features.permute(0, 2, 1)
            features = features.view(B, D, 30, 40)
            features, att = self.vision_encoder(features, None)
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

