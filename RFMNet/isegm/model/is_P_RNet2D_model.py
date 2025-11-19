from isegm.utils.serialization import serialize
from .is_model import ISModel
from .modeling.P_Net import P_RNet2D
import torch.nn.functional as F

class P_RNet2DModel(ISModel):
    @serialize
    def __init__(self, **kwargs):

        super().__init__(**kwargs)

        self.backbone = P_RNet2D()


    def backbone_forward(self, image, coord_features=None):
        backbone_features = self.backbone(image, coord_features)
        return {'instances': backbone_features, 'instances_aux': None}