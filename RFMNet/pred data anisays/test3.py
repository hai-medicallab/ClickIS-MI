# import os
# import glob
# import shutil
#
# # 文件夹路径模式
# folder_pattern = '/Users/zoujie/Desktop/attunet/dataset/t/train/*'
#
# # 目标文件夹
# destination_folder = '/Users/zoujie/Desktop/attunet/dataset/T'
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
#################################################################################################


from PIL import Image
import os


def resize_images(folder_path, new_size):
    # 获取文件夹中的所有图片文件
    image_files = [f for f in os.listdir(folder_path) if
                   os.path.isfile(os.path.join(folder_path, f)) and f.endswith(('.bmp', '.png', 'jpeg'))]

    for image_file in image_files:
        image_path = os.path.join(folder_path, image_file)
        try:
            # 打开图片文件
            image = Image.open(image_path)

            # 调整图片尺寸
            resized_image = image.resize(new_size)

            # 保存修改后的图片
            resized_image.save(image_path)

            print(f"Resized {image_file} successfully.")
        except Exception as e:
            print(f"Error resizing {image_file}: {str(e)}")


# 获取用户输入的文件夹路径和新的尺寸
folder_path = input("请输入文件夹路径: ")
new_width = int(input("请输入新的宽度: "))
new_height = int(input("请输入新的高度: "))
new_size = (new_width, new_height)

# 调用函数进行尺寸调整
resize_images(folder_path, new_size)