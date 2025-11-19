from isegm.utils.serialization import serialize
from .is_model import ISModel
from .modeling.swinunet import SwinTransformerSys

class SwinformerModel(ISModel):
    @serialize
    def __init__(
        self,
        backbone_params={}, 
        # head_params={},
        **kwargs
        ):

        super().__init__(**kwargs)

        self.backbone = SwinTransformerSys(**backbone_params)
        # self.head = SegmentationHead(**head_params)

    def backbone_forward(self, image, coord_features=None):
        # print('1111', image.shape, coord_features.shape)
        backbone_features = self.backbone(image, coord_features)
        return {'instances': backbone_features, 'instances_aux': None}