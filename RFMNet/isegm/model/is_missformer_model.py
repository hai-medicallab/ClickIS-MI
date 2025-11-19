import torch.nn as nn
import torch.nn.functional as F

from isegm.utils.serialization import serialize
from .is_model import ISModel
from isegm.model.modifiers import LRMult
from .modeling.MISSFormer import MISSFormer, PatchEmbed
from .modeling.segformers import OverlapPatchEmbeddings

class MISSFormerModel(ISModel):
    @serialize
    def __init__(
        self,  **kwargs):
        super().__init__(**kwargs)
        # self.patch_embed_coords = PatchEmbed(
        #     img_size=(224, 224),
        #     patch_size=(7, 7),
        #     in_chans=3 if self.with_prev_mask else 2,
        #     embed_dim=768,
        # )
        # self.patch_embed_coords = OverlapPatchEmbeddings(img_size=224, patch_size=7, stride=4, padding=1, in_ch=3, dim=768)
        self.backbone = MISSFormer()

    def backbone_forward(self, image, coord_features=None):
        # print('77', coord_features.shape)   # torch.Size([2, 3, 224, 224])
        # coord_features = self.patch_embed_coords(coord_features)


        # desired_size = (224, 224)
        # image = F.interpolate(image, size=desired_size, mode='bilinear', align_corners=False)
            # print('77', image.shape)
        # print('66', coord_features.shape)
        # if coord_features is not None:
        #     # coord_features = coord_features.repeat(1, 2, 1, 1)
        #     coord_features = F.interpolate(coord_features, size=image.size()[2:], mode='bilinear', align_corners=False)
        #     coord_features = coord_features[:, :3, :, :]
        backbone_features = self.backbone.forward(image, coord_features)
        return {'instances': backbone_features, 'instances_aux': None}

