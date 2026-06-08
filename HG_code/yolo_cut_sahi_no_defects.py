"""
大图切分2023.12.06
仅传入一张图切图，不包含读取图片和保存切分后的图
"""
import cv2
from typing import Dict, List, Optional, Sequence, Union
import os
from tqdm import tqdm

def slice_image(
    image,
    slice_height: int = None,
    slice_width: int = None,
    overlap_height_ratio: float = None,
    overlap_width_ratio: float = None,
):
    """
    将大图切分为小图
    Args:
        image (str or image): 需切片的图像，以cv2进行读取
        slice_height (int): Height of each slice. Default 512.
        slice_width (int): Width of each slice. Default 512.
        overlap_height_ratio (float): Fractional overlap in height of each
            slice (e.g. an overlap of 0.2 for a slice of size 100 yields an
            overlap of 20 pixels). Default 0.2.
        overlap_width_ratio (float): Fractional overlap in width of each
            slice (e.g. an overlap of 0.2 for a slice of size 100 yields an
            overlap of 20 pixels). Default 0.2.

    Returns:
        sliced_image_result: SliceImageResult:
                                sliced_image_list: list of SlicedImage
                                image_dir: str
                                    Directory of the sliced image exports.
                                original_image_size: list of int
                                    Size of the unsliced original image in [height, width]
    """

    image_width, image_height = image.shape[1], image.shape[0]

    slice_img = []
    starting_pixel_list = []
    y_max = y_min = 0

    y_overlap = int(overlap_height_ratio * slice_height)  # 重复高度
    x_overlap = int(overlap_width_ratio * slice_width)  # 重复宽度

    while y_max < image_height:
        x_min = x_max = 0
        y_max = y_min + slice_height
        while x_max < image_width:
            x_max = x_min + slice_width
            if y_max > image_height or x_max > image_width:
                xmax = min(image_width, x_max)
                ymax = min(image_height, y_max)
                xmin = max(0, xmax - slice_width)
                ymin = max(0, ymax - slice_height)
                # slice_bboxes.append([xmin, ymin, xmax, ymax])
                # image_pil_slice = image[ymin:ymax, xmin:xmax]
                slice_img.append(image[ymin:ymax, xmin:xmax])
                starting_pixel_list.append([xmin, ymin])
            else:
                # slice_bboxes.append([x_min, y_min, x_max, y_max])
                # image_pil_slice = image[ymin:ymax, xmin:xmax]
                slice_img.append(image[y_min:y_max, x_min:x_max])
                starting_pixel_list.append([x_min, y_min])
            x_min = x_max - x_overlap
        y_min = y_max - y_overlap

    return slice_img, starting_pixel_list


def find_image_files(root_dir):
    image_files = []
    image_extensions = [".bmp"] #[".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff"]
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if any(file.endswith(ext) for ext in image_extensions):
                image_files.append(os.path.join(root, file))
    return image_files


if __name__=='__main__':
    img_dir = r"G:\DefectDetection\Tianji\BD_data\20250326\ori_data\backgrounds\images" # 背景图片所在目录
    save_dir_root = r"G:\DefectDetection\Tianji\BD_data\20250326\train_data\backgrounds\images" # 保存路径root
    save_dir_name = 'BGI_1' # 保存文件夹名称

    save_dir = os.path.join(save_dir_root,save_dir_name)
    if not os.path.exists(save_dir): 
        print('路径不存在，已新建文件夹')
        os.makedirs(save_dir)
    else: 
        print('路径已存在，检查是否正确')
    print('start')
    image_files  = find_image_files(img_dir)
    n = 0
    for image_file in tqdm(image_files):
        name = os.path.basename(image_file)
        # print(name)
        img = cv2.imread(image_file)
        slice_img, starting_pixel_list = slice_image(
                    img,
                    slice_height=1280,
                    slice_width=1280,
                    overlap_height_ratio=0.1,
                    overlap_width_ratio=0.1)

        for s_img in slice_img:
            n += 1
            # output_path = os.path.join(save_dir, name+ '_'+str(n) + '_0.jpg')
            output_path = os.path.join(save_dir, 'img_'+str(n) + '_0.jpg')
            cv2.imwrite(output_path, s_img)


