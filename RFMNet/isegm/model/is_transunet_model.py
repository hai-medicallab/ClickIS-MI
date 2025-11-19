from isegm.utils.serialization import serialize
from .is_model import ISModel
from .modeling.transunet import TransUNet
import torch.nn.functional as F

class TransUnetModel(ISModel):
    @serialize
    def __init__(self, **kwargs):

        super().__init__(**kwargs)

        self.backbone = TransUNet()


    def backbone_forward(self, image, coord_features=None):
        # print('222', image.shape)


        # desired_size = (128, 128)
        #
        # image = F.interpolate(image, size=desired_size, mode='bilinear', align_corners=False)
        # desired_size = (128, 128)
        # # desired_size = (512, 512)
        # if image.size(-1) != desired_size[-1] or image.size(-2) != desired_size[-2]:
        #     pad_width = desired_size[-1] - image.size(-1)
        #     pad_height = desired_size[-2] - image.size(-2)
        #     left = pad_width // 2
        #     right = pad_width - left
        #     top = pad_height // 2
        #     bottom = pad_height - top
        #     padding = (left, right, top, bottom)  # 在每个维度上的填充值
        #     image = F.pad(image, padding, mode='constant', value=0)
        backbone_features = self.backbone(image, coord_features)
        return {'instances': backbone_features, 'instances_aux': None}