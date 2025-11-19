# import os
# import glob
# import shutil
#
# # 文件夹路径模式
# folder_pattern = '/home/zoujie/attunet/dataset/train/*'
#
# # 目标文件夹
# destination_folder = '/home/zoujie/attunet/dataset/T'
#
# # 循环遍历文件夹
# for folder in glob.glob(folder_pattern):
#     # 使用glob库匹配文件夹中的所有图片文件（假设是jpg格式）
#     image_files = glob.glob(os.path.join(folder, '*.bmp'))
#
#     # 遍历图片文件列表
#     for image_file in image_files:
#         # 获取文件名
#         file_name = os.path.basename(image_file)
#
#         # 构建目标文件路径
#         destination_path = os.path.join(destination_folder, file_name)
#
#         # 移动文件到目标文件夹
#         shutil.move(image_file, destination_path)
import cv2
import os


# def convert_to_gay_colorspace(file_path):
#     # 读取图片
#     image = cv2.imread(file_path)
#
#     # 转换为GAY颜色空间
#     gay_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#
#     # 将转换后的图片保存回原文件路径
#     cv2.imwrite(file_path, gay_image)
#
#     print(f"Converted {file_path}")
#
#
# # 设置文件夹路径
# folder_path = '/home/zoujie/CFR-ICL-Interactive-Segmentation-main/isegm_datasets/prostate3/val2/masks'
#
# # 遍历文件夹中的所有图片文件
# for filename in os.listdir(folder_path):
#     if filename.endswith('.bmp') or filename.endswith('.bmp'):
#         # 构建完整的文件路径
#         file_path = os.path.join(folder_path, filename)
#
#         # 调用函数进行转换并替换原图像
#         convert_to_gay_colorspace(file_path)


import os
import re

def rename_files(directory):
    # 获取目标文件夹中的所有文件名
    file_names = os.listdir(directory)

    # 遍历文件名
    for file_name in file_names:
        # 构建文件的完整路径
        file_path = os.path.join(directory, file_name)



        # 提取文件名中的数字部分
        match = re.search(r'\d+', file_name)
        if match:
            # 获取匹配到的数字部分
            number = match.group()

            # 构建新的文件名，保留文件后缀
            new_file_name = f'{number}.png'

            # 构建新的文件路径
            new_file_path = os.path.join(directory, new_file_name)

            # 重命名文件
            os.rename(file_path, new_file_path)

            print(f'已将文件 {file_path} 重命名为 {new_file_path}')

# 调用函数来重命名指定目录中的文件
directory = '/home/zoujie/CFR-ICL-Interactive-Segmentation-main/isegm_datasets/prostate/train/images'
rename_files(directory)