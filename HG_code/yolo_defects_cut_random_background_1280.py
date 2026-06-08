import random
import cv2
import numpy as np
import os
import glob
from tqdm import tqdm
import copy
import shutil
import argparse
def convert(size, box):  
    x_center = (box[0]+box[2])/2.0
    y_center = (box[1]+box[3])/2.0
    x = x_center / size[0]
    y = y_center / size[1]
 
    w = (box[2] - box[0]) / size[0]
    h = (box[3] - box[1]) / size[1]
 
    return (x, y, w, h)

class RandomCropData():
    def __init__(self, size=(640, 640), max_tries=5000, min_crop_side_ratio=0.1, require_original_image=False, keep_ratio=True):
        self.size = size
        self.max_tries = max_tries
        self.min_crop_side_ratio = min_crop_side_ratio
        self.require_original_image = require_original_image
        self.keep_ratio = keep_ratio

    def get_data(self,im_p,label_p):
        image = cv2.imread(im_p)
        img_h, img_w = image.shape[:2]
        labels = []
        label_p = label_p.replace('images', 'labels')
        with open(label_p, 'r') as f:
            for line in f:
                class_id, x_center, y_center, width, height = map(float, line.strip().split())
                x_center = int(x_center * img_w)
                y_center = int(y_center * img_h)
                width = int(width * img_w)
                height = int(height * img_h)

                #计算目标框的左上角和右下角坐标
                x_min = x_center - width // 2
                y_min = y_center - height // 2
                x_max = x_center + width // 2
                y_max = y_center + height // 2
                labels.append([class_id, x_min, y_min, x_max, y_max])
        data = {'img':image, 'polys':labels}
        return data

    def crop_main(self, im_p, label_p):
        """
        裁剪图片
        """
        data = self.get_data(im_p, label_p)
        im = data['img']
        polys = data['polys']
        slice_img, starting_pixel_list = self.slice_image(im, polys, slice_height=1280, slice_width=1280, overlap_height_ratio=0.3, overlap_width_ratio=0.3)
        return slice_img, starting_pixel_list

    def process_image(self, img):
        """
        对图像和标签进行处理
        """
        target_size = (640, 640)

        # 调整图像大小
        processed_img = cv2.resize(img, target_size)


        return processed_img

    def slice_image(
            self, image,
            polys,
            slice_height: int = None,
            slice_width: int = None,
            overlap_height_ratio: float = None,
            overlap_width_ratio: float = None,
    ):
        """
        将大图切分为小图
        Args:
            image (str or image): 需切片的图像，以cv2进行读取
            polys: 需切片的图像，以cv2进行读取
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
                    sign = self.is_cutoff_poly(polys, xmin, ymin, xmax, ymax)
                    if not sign:
                        slice_img.append(image[ymin:ymax, xmin:xmax])
                        starting_pixel_list.append([xmin, ymin])
                else:
                    # slice_bboxes.append([x_min, y_min, x_max, y_max])
                    # image_pil_slice = image[ymin:ymax, xmin:xmax]
                    sign = self.is_cutoff_poly(polys, x_min, y_min, x_max, y_max)
                    if not sign:
                        slice_img.append(image[y_min:y_max, x_min:x_max])
                        starting_pixel_list.append([x_min, y_min])
                x_min = x_max - x_overlap
            y_min = y_max - y_overlap

        return slice_img, starting_pixel_list

    def is_cutoff_poly(self, polys_, x1, y1, x2, y2):
        polys = copy.deepcopy(polys_)
        for poly in polys:
            _, x3, y3, x4, y4 = poly
            # 判断两个矩形是否相交
            overlap = ((x3 > x1 and x3 < x2) and x4 > x2) or ((x4 > x1 and x3 < x2) and x3 < x1) or \
                      ((y3 > y1 and y3 < y2) and y4 > y2) or ((y4 > y1 and y3 < y2) and y3 < y1)

            containment = (x1 <= x3 and y1 <= y3 and x2 >= x4 and y2 >= y4)  # or (x1 >= x3 and y1 >= y3 and x2 <= x4 and y2 <= y4)
            if overlap or containment:
                return True
        return False
def split_train_val(data_folder, split_ratio):
    source_image = r'{}\images'.format(data_folder)

    train_directory = r'{}\train\images'.format(data_folder)
    val_directory = r'{}\val\images'.format(data_folder)

    if os.path.exists(train_directory):
        shutil.rmtree(train_directory)
    os.makedirs(train_directory, exist_ok=True)
    if os.path.exists(val_directory):
        shutil.rmtree(val_directory)
    os.makedirs(val_directory, exist_ok=True)

    # 获取源文件夹中的图像文件列表
    image_files = [filename for filename in os.listdir(source_image) if
                   filename.lower().endswith(('.jpg'))]

    # 随机打乱图像文件列表
    random.shuffle(image_files)

    # 计算切割点
    split_index = int(len(image_files) * split_ratio)

    # 将图像文件划分为训练集和测试集
    train_files = image_files[:split_index]
    test_files = image_files[split_index:]

    # 将文件复制到训练集和测试集文件夹
    for image_file in train_files:
        source_path = os.path.join(source_image, image_file)
        destination_path = os.path.join(train_directory, image_file)
        shutil.copy(source_path, destination_path)

    for image_file in test_files:
        source_path = os.path.join(source_image, image_file)
        destination_path = os.path.join(val_directory, image_file)
        shutil.copy(source_path, destination_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--source_data_folder', default=r"G:\DefectDetection\Tianji\BD_data\20250326\ori_data\defects",
                        type=str, help='source data folder')
    parser.add_argument('--save_data_folder', default=r"G:\DefectDetection\Tianji\BD_data\20250326\train_data\backgrounds\BGI_2",
                        type=str, help='save data folder')
    parser.add_argument('--expansion', default=".bmp",
                        type=str, help='save data folder')
    parser.add_argument('--split_ratio', default=1, type=float, help='source data folder')
    parser.add_argument('--crop_size', default=1280, type=int, help='crop image size')
    arg = parser.parse_args()


    input_path = arg.source_data_folder
    output_path = arg.save_data_folder

    RCD = RandomCropData(size=(arg.crop_size, arg.crop_size))

    imgdir_path = os.path.join(input_path, 'images')
    labeldir_path = os.path.join(input_path, 'labels')
    imgdir_out_path = os.path.join(output_path, 'images')
    os.makedirs(imgdir_out_path, exist_ok=True)


    image_glob = glob.glob(os.path.join(imgdir_path, "*" + arg.expansion))
    image_name_list = []
    image_name_list.extend(image_glob)
    for image_path in tqdm(image_name_list):
        name = os.path.basename(image_path)
        name = name.split(arg.expansion)[0]
        if not os.path.exists(os.path.join(imgdir_path, name + arg.expansion)):
            continue
        img_path = os.path.join(imgdir_path, name + arg.expansion)
        label_path = os.path.join(imgdir_path, name + '.txt')
        # print(img_path, label_path)
        slice_img, starting_pixel_list = RCD.crop_main(img_path, label_path)
        n = 0
        for s_img in slice_img:
            n += 1
            s_img = RCD.process_image(s_img)
            save_path = os.path.join(imgdir_out_path, name + '_' + str(n) + '.jpg')
            cv2.imwrite(save_path, s_img)

    split_train_val(output_path, arg.split_ratio)