import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn as nn



class P_RNet2D(nn.Module):
    '''
       model
       trans from VGG-16
    '''

    def __init__(self, c_in=3, c_blk=64, n_classes=1):
        super().__init__()

        # Conv blocks (resolution preserving)
        self.block1 = nn.Sequential(
            nn.Conv2d(c_in, c_blk, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.BatchNorm2d(c_blk),
            nn.ReLU(),
            nn.Conv2d(c_blk, c_blk, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.BatchNorm2d(c_blk),
            nn.ReLU(),
        )
        # self.block1_downsample = nn.Sequential(
        #     nn.Conv3d(c_blk, c_blk // 4, kernel_size=(1, 1, 1), stride=1, padding=0, dilation=1),
        #     nn.ReLU(),
        # )

        self.block2 = nn.Sequential(
            nn.Conv2d(c_blk, c_blk, kernel_size=3, stride=1, padding=2, dilation=2),
            nn.BatchNorm2d(c_blk),
            nn.ReLU(),
            nn.Conv2d(c_blk, c_blk, kernel_size=3, stride=1, padding=2, dilation=2),
            nn.BatchNorm2d(c_blk),
            nn.ReLU(),
        )
        # self.block2_downsample = nn.Sequential(
        #     nn.Conv3d(c_blk, c_blk // 4, kernel_size=(1, 1, 1), stride=1, padding=0, dilation=1),
        #     nn.ReLU(),
        # )

        self.block3 = nn.Sequential(
            nn.Conv2d(c_blk, c_blk, kernel_size=3, stride=1, padding=4, dilation=4),
            nn.BatchNorm2d(c_blk),
            nn.ReLU(),
            nn.Conv2d(c_blk, c_blk, kernel_size=3, stride=1, padding=4, dilation=4),
            nn.BatchNorm2d(c_blk),
            nn.ReLU(),
            nn.Conv2d(c_blk, c_blk, kernel_size=3, stride=1, padding=4, dilation=4),
            nn.BatchNorm2d(c_blk),
            nn.ReLU(),
        )
        # self.block3_downsample = nn.Sequential(
        #     nn.Conv3d(c_blk, c_blk // 4, kernel_size=(1, 1, 1), stride=1, padding=0, dilation=1),
        #     nn.ReLU(),
        # )

        self.block4 = nn.Sequential(
            nn.Conv2d(c_blk, c_blk, kernel_size=3, stride=1, padding=8, dilation=8),
            nn.BatchNorm2d(c_blk),
            nn.ReLU(),
            nn.Conv2d(c_blk, c_blk, kernel_size=3, stride=1, padding=8, dilation=8),
            nn.BatchNorm2d(c_blk),
            nn.ReLU(),
            nn.Conv2d(c_blk, c_blk, kernel_size=3, stride=1, padding=8, dilation=8),
            nn.BatchNorm2d(c_blk),
            nn.ReLU(),
        )
        # self.block4_downsample = nn.Sequential(
        #     nn.Conv3d(c_blk, c_blk // 4, kernel_size=(1, 1, 1), stride=1, padding=0, dilation=1),
        #     nn.ReLU(),
        # )

        self.block5 = nn.Sequential(
            nn.Conv2d(c_blk, c_blk, kernel_size=3, stride=1, padding=16, dilation=16),
            nn.BatchNorm2d(c_blk),
            nn.ReLU(),
            nn.Conv2d(c_blk, c_blk, kernel_size=3, stride=1, padding=16, dilation=16),
            nn.BatchNorm2d(c_blk),
            nn.ReLU(),
            nn.Conv2d(c_blk, c_blk, kernel_size=3, stride=1, padding=16, dilation=16),
            nn.BatchNorm2d(c_blk),#对输入的四维数组进行批量标准化处理
            nn.ReLU(),
        )
        # self.block5_downsample = nn.Sequential(
        #     nn.Conv3d(c_blk, c_blk // 4, kernel_size=(1, 1, 1), stride=1, padding=0, dilation=1),
        #     nn.ReLU(),
        # )

        # Classifier block (resolution preserving)
        self.block6 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Conv2d(c_blk * 5, 2 * c_blk, kernel_size=1, stride=1, padding=0, dilation=1),
            # nn.BatchNorm2d(2*c_blk),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Conv2d(2 * c_blk, n_classes, kernel_size=1, stride=1, padding=0, dilation=1),
            # nn.BatchNorm2d(n_classes),
            # nn.ReLU()
        )


    def forward(self, inputs, additional_features=None):
        if additional_features is not None:
            inputs += additional_features
            out_blk1 = self.block1(inputs)
            out_blk2 = self.block2(out_blk1)
            out_blk3 = self.block3(out_blk2)
            out_blk4 = self.block4(out_blk3)
            out_blk5 = self.block5(out_blk4)

            out_blks = torch.cat([out_blk1,
                                  out_blk2,
                                  out_blk3,
                                  out_blk4,
                                  out_blk5], dim=1)

            out_logits = self.block6(out_blks)
            print('1', out_logits.shape)
            return out_logits
def count_parameters(model):
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return num_params

model = P_RNet2D()
num_params = count_parameters(model)
print("模型参数数量：", num_params)


