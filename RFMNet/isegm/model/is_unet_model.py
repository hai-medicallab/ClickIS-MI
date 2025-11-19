from isegm.utils.serialization import serialize
from .is_model import ISModel
from .modeling.unetwork import UNet
import torch.nn.functional as F

class UnetModel(ISModel):
    @serialize
    def __init__(self, **kwargs):

        super().__init__(**kwargs)

        self.backbone = UNet()


    def backbone_forward(self, image, coord_features=None):
        backbone_features = self.backbone(image, coord_features)
        return {'instances': backbone_features, 'instances_aux': None}