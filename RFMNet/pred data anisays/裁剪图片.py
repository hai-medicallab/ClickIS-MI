from PIL import Image
import os

def crop_images(input_folder, output_folder):
    # 检查输出文件夹是否存在，如果不存在则创建
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 遍历输入文件夹中的所有文件
    for filename in os.listdir(input_folder):
        # 检查文件是否为图片
        if filename.endswith('.bmp') or filename.endswith('.jpg') or filename.endswith('.jpeg'):
            # 打开图片
            image_path = os.path.join(input_folder, filename)
            image = Image.open(image_path)

            # 裁剪图片
            cropped_image = image.crop((32, 32, 480, 480))  # 左上角坐标为(85, 85)，右下角坐标为(427, 427)
            resized_image = cropped_image.resize((448, 448))  # 调整大小为342*342

            # 保存裁剪后的图片
            output_path = os.path.join(output_folder, filename)
            resized_image.save(output_path)

            print(f'已保存裁剪后的图片：{output_path}')

    print('所有图片处理完成！')

# 使用示例
input_folder = '/home/zoujie/CFR-ICL-Interactive-Segmentation-main/isegm_datasets/prostate/val/images'  # 输入文件夹路径
output_folder = '/home/zoujie/CFR-ICL-Interactive-Segmentation-main/isegm_datasets/prostate/val/images'  # 输出文件夹路径

crop_images(input_folder, output_folder)