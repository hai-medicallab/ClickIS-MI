from PIL import Image
import os

path = '/isegm_datasets/prostate-brain/val/masks'
# labelpath = '/Users/zoujie/Desktop/base64test/大脑病变/masks'
#创建用于存储图像和对应标签的目标文件夹
os.makedirs('masks', exist_ok=True)

#遍历images文件夹内的所有图片
for i, filename in enumerate(os.listdir(path)):
    # 获取对应标签的文件名
    # mask_filename = os.path.join(labelpath, filename)
    # print(filename[0])
    # 打开图像和对应标签
    if filename[0] != '.':
        img = Image.open(os.path.join(path, filename))
        # mask = Image.open(mask_filename)

        # 将原始图像和对应标签保存到output文件夹中
        if len(filename) == 11:
            paths = 'masks/'
            os.makedirs(paths, exist_ok=True)
            img.save(os.path.join(paths, f'{filename[0]}.bmp'))
        elif len(filename) == 12:
            paths = 'masks'
            os.makedirs(paths, exist_ok=True)
            img.save(os.path.join(paths, f'{filename[0:2]}.bmp'))
        elif len(filename) == 13:
            paths = 'masks/'
            os.makedirs(paths, exist_ok=True)
            img.save(os.path.join(paths, f'{filename[0:3]}.bmp'))
    #     else:
    #         paths = 'lung/' + str(filename[0:4])
    #         os.makedirs(paths, exist_ok=True)
    #         img.save(os.path.join(paths, f'{filename[0:4]}-.bmp'))
    # # mask.save(os.path.join(paths, f'{i}-label.bmp'))



#######################
# import os
#
# folder_path = "/Users/zoujie/Desktop/base64test/liver/val/images"  # 指定文件夹路径
# file_names = os.listdir(folder_path)  # 获取文件夹内所有文件名
#
# for i, file_name in enumerate(file_names):
#     ii, ext = os.path.splitext(file_name)  # 分离文件名和扩展名
#     ii = ii[0:3]
#     ext = '-image.bmp'
#     if ii[0:2] == '00':
#         new_name = f"{ii[2]}{ext}"  # 设置新的文件名
#         os.rename(os.path.join(folder_path, file_name), os.path.join(folder_path, new_name))  # 重命名文件
#     elif ii[0:2] != '00' and ii[0] == '0':
#           new_name = f"{ii[1:3]}{ext}"  # 设置新的文件名
#           os.rename(os.path.join(folder_path, file_name), os.path.join(folder_path, new_name))  # 重命名文件
    # else:
    #     new_name = f"{ii}{ext}"  # 设置新的文件名
    #     os.rename(os.path.join(folder_path, file_name), os.path.join(folder_path, new_name))  # 重命名文件
    # new_name = f"{ii+'-label'}{'.bmp'}"  # 设置新的文件名
    # os.rename(os.path.join(folder_path, file_name), os.path.join(folder_path, new_name))  # 重命名文件
    # if len(file_name) == 10:
    #     new_name = file_name[0] + '-' + file_name[1:6] + '.bmp'
    # elif len(file_name) == 11:
    #     new_name = file_name[0:2] + '-' + file_name[2:7] + '.bmp'
    # else:
    #     new_name = file_name[0:3] + '-' + file_name[3:8] + '.bmp'
    # os.rename(os.path.join(folder_path, file_name), os.path.join(folder_path, new_name))  # 重命名文件