# import os
# import glob
# import shutil
#
# # 文件夹数量
# num_folders = 1000
#
# # 目标文件夹
# destination_folder = 'destination_folder'
#
# # 循环遍历文件夹
# for i in range(1, num_folders+1):
#     # 构建源文件夹路径
#     source_folder = f'folder{i}'
#
#     # 构建源文件夹路径模式
#     folder_path_pattern = os.path.join(source_folder, '**/*.jpg')
#
#     # 使用glob库匹配所有jpg文件
#     files = glob.glob(folder_path_pattern, recursive=True)
#
#     # 遍历文件列表
#     for file in files:
#         # 获取文件名
#         file_name = os.path.basename(file)
#
#         # 构建目标文件路径
#         destination_path = os.path.join(destination_folder, file_name)
#
#         # 移动文件到目标文件夹
#         shutil.move(file, destination_path)


###########################################################################################
import os
import SimpleITK as sitk
from PIL import Image
import numpy as np

def convert_raw_to_gray(folder_path):
    for filename in os.listdir(folder_path):
        if filename.endswith(".raw"):
            raw_file_path = os.path.join(folder_path, filename)
            mhd_file_path = os.path.join(folder_path, filename[:-4] + ".mhd")
            output_folder = os.path.join(folder_path, filename[:-4])

            # 创建保存文件的文件夹
            os.makedirs(output_folder, exist_ok=True)

            # 读取.mhd文件
            image = sitk.ReadImage(mhd_file_path)

            # 将图像数据转换为数组
            array = sitk.GetArrayFromImage(image)

            # 获取图像大小
            depth, height, width = array.shape

            # 保存每个深度层的灰度图像
            for d in range(depth):
                # 创建空白的灰度图像
                gray_image = Image.new("L", (width, height))

                # 填充灰度图像
                for y in range(height):
                    for x in range(width):
                        pixel_value = int(array[d, y, x])  # 灰度值，确保为整
                        min_value = np.min(array)
                        max_value = np.max(array)
                        mapped_value = np.clip((pixel_value - min_value) / (max_value - min_value) * 255, 0,
                                               255).astype(int)
                        gray_image.putpixel((x, y), int(mapped_value))

                  # 使用灰度值填充图像


                # 保存为.bmp文件
                bmp_file_path = os.path.join(output_folder, f"{filename[:-4]}_depth{d}.bmp")
                gray_image.save(bmp_file_path, 'BMP')

                print(f"转换并保存为 {bmp_file_path}")

# 指定文件夹路径
folder_path = "/Users/zoujie/Desktop/TestData"

# 调用函数进行转换
convert_raw_to_gray(folder_path)

