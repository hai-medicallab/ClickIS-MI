import os

import torch
import torchvision.transforms as transforms
from PIL import Image
import cv2
import numpy as np
from train import main
from medpy.metric.binary import dc, jc, precision, hd95, assd
from isegm.model.is_model import ISModel
from isegm.model.is_plainvit_model import PlainVitModel
from isegm.model.modeling.transformer_helper.cross_entropy_loss import CrossEntropyLoss
# 加载模型

model = PlainVitModel(use_disks=True,
        norm_radius=5,
        with_prev_mask=True,
        backbone_params=dict(
            img_size=(448, 448),
            patch_size=(16, 16),
            in_chans=3,
            embed_dim=768,
            depth=8,  # 12
            num_heads=4,  # 12
            mlp_ratio=4,
            qkv_bias=True,
        ),
        neck_params=dict(
            in_dim=768,
            out_dims=[128, 256, 512, 1024],
        ),
        head_params=dict(
            in_channels=[128, 256, 512, 1024],
            # in_channels=[128, 128, 128, 128],
            in_index=[0, 1, 2, 3],
            dropout_ratio=0.1,
            num_classes=1,
            loss_decode=CrossEntropyLoss(),
            align_corners=False,
            upsample='x1',
            channels={'x1': 256, 'x2': 128, 'x4': 64}['x1'],
        ),
        random_split=False,)

# 加载整个模型
checkpoint_path = "/home/zoujie/CFR-ICL-Interactive-Segmentation-main/experiments/prostate_plainvit_base448/220/checkpoints/029.pth"
checkpoint = torch.load(checkpoint_path)
model.load_state_dict(checkpoint['state_dict'])
model._config = checkpoint['config']

# 设置模型为评估模式
model.eval()



# 设置测试数据集路径
test_images_path = "/home/zoujie/CFR-ICL-Interactive-Segmentation-main/isegm_datasets/prostate/train/images"
test_masks_path = "/home/zoujie/CFR-ICL-Interactive-Segmentation-main/isegm_datasets/prostate/train/masks"

iou_scores = []
dice_scores = []
pixel_accs = []
assd_scores = []
hd95_scores = []

for image_name in os.listdir(test_images_path):
    # 读取测试图像和对应的真实标签
    image_path = os.path.join(test_images_path, image_name)
    mask_path = os.path.join(test_masks_path, image_name.replace(".bmp", ".bmp"))

    image = cv2.imread(str(image_path))
    # cv2.imshow("image", image)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # instances_mask = cv2.imread(str(mask_path))[:, :, 0].astype(np.int32)
    # #原来的读取rgb有可能有问题，因为我们的数据集是灰度格式的。

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    mask = mask[:, :, 0].astype(np.int32)
    # print('2222', instances_mask)

    mask[mask == 128] = 0
    mask[mask > 128] = 1


    # mask = np.array(mask)
    print(mask.shape)
    points = 0

    # 添加 batch 维度
    image = image.transpose(2, 0, 1)
    image = np.expand_dims(image, 0)
    print(image.shape)

    # 模型预测
    with torch.no_grad():
        output = model(image, points)

    predicted_mask = output.squeeze().numpy()
    predicted_mask = (predicted_mask > 0.5).astype(np.uint8)

    # 计算评价指标
    iou_score = jc(mask, predicted_mask)
    dice_score = dc(mask, predicted_mask)
    pixel_acc = precision(mask, predicted_mask)
    assd_score = assd(mask, predicted_mask)
    hd95_score = hd95(mask, predicted_mask)

    iou_scores.append(iou_score)
    dice_scores.append(dice_score)
    pixel_accs.append(pixel_acc)
    assd_scores.append(assd_score)
    hd95_scores.append(hd95_score)

    # 保存预测的mask
    predicted_mask_image = Image.fromarray(predicted_mask * 255)
    predicted_mask_image.save("predicted_masks/" + image_name.replace(".bmp", "_predicted.bmp"))

# 计算平均评价指标
mean_iou = np.mean(iou_scores)
mean_dice = np.mean(dice_scores)
mean_pixel_acc = np.mean(pixel_accs)
mean_assd = np.mean(assd_scores)
mean_hd95 = np.mean(hd95_scores)

# 打印并保存评价指标
print("Mean IOU:", mean_iou)
print("Mean DSC:", mean_dice)
print("Mean Pixel Accuracy:", mean_pixel_acc)
print("Mean ASSD:", mean_assd)
print("Mean HD95:", mean_hd95)

evaluation_results = {
    "Mean IOU": mean_iou,
    "Mean DSC": mean_dice,
    "Mean Pixel Accuracy": mean_pixel_acc,
    "Mean ASSD": mean_assd,
    "Mean HD95": mean_hd95
}

np.save("evaluation_results.npy", evaluation_results)
