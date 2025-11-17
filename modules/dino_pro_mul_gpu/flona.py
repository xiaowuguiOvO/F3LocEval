import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as fn
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.models.resnet import resnet50
from typing import Optional
from modules.dino_pro_mul_gpu.depth_net import depth_feature_res, depth_net
from torchvision.transforms import Compose
import cv2
from collections import OrderedDict
from model.depth_anything_v2.dinov2 import DINOv2
from model.depth_anything_v2.util.blocks import FeatureFusionBlock, _make_scratch
from model.depth_anything_v2.util.transform import Resize, NormalizeImage, PrepareForNet

class DinoDif(nn.Module):
    def __init__(self, noise_pred_net, encoder="vits"):
        super().__init__()

        self.params = torch.load('checkpoints/depth_anything_v2_vits.pth', map_location=torch.device('cuda'))
        self.pretrained = DINOv2(model_name=encoder)

        # 3. 分别抽取对应前缀的键值(only first three layers)
        pretrained_dict = OrderedDict()
        for k, v in self.params.items():
            if k.startswith('pretrained.'):
                # if (k.startswith('pretrained.blocks.') and int(k[18]) >= 4) or \
                #         k.startswith('pretrained.blocks.10') or k.startswith('pretrained.blocks.11'):
                #     continue
                # else:
                pretrained_dict[k[11:]] = v

        # 4. 加载（严格模式，一旦漏 key 会提醒）
        self.pretrained.load_state_dict(pretrained_dict, strict=True)
        self.vision_encoder = depth_net(d_min=0.1, d_max=20.0, d_hyp=-0.2, D=128, dino_backbone=self.pretrained)
        
    def forward(self, func_name, **kwargs):
        if func_name == "vision_encoder":
            x = kwargs["obs_img"]
            d, att, prob = self.vision_encoder(x)
            return d, att, prob
