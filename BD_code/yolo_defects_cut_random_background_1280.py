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
        h, w = im.shape[:2]
        res = self.crop_area([h, w], polys)
        data = []
        for i in res:
            x1, y1, x2, y2 = i[:4]
            cut_img = im[y1:y2, x1:x2]
            labels = i[4]
            processed_img, processed_labels = self.process_image_and_labels(cut_img, labels, self.size) # 将图片和标签从1280转换到640
            data.append([processed_img,processed_labels])
        return data

    def process_image_and_labels(self, img, labels, original_size):
        """
        对图像和标签进行处理
        """
        target_size = (640, 640)

        # 计算缩放比例
        scale_x = target_size[0] / original_size[1]
        scale_y = target_size[1] / original_size[0]

        # 调整图像大小
        processed_img = cv2.resize(img, target_size)

        # 调整标签坐标
        processed_labels = []
        for label in labels:
            class_id = label[0]
            lx1, ly1, lx2, ly2 = label[1:]
            lx1 = int(lx1 * scale_x)
            ly1 = int(ly1 * scale_y)
            lx2 = int(lx2 * scale_x)
            ly2 = int(ly2 * scale_y)
            processed_labels.append([class_id, lx1, ly1, lx2, ly2])

        return processed_img, processed_labels

    def crop_area(self,imshape, obj_polys):
        """
        输入:原图尺寸，对应的labels
        返回:list,裁剪坐标+标签坐标（list）
        """
        h, w = imshape[:2]
        res_ = []
        for points in obj_polys:
            _, ori_x1, ori_y1, ori_x2, ori_y2 = points
            box_h, box_w = ori_y2-ori_y1, ori_x2-ori_x1
            for i in range(self.max_tries):
                if box_h<=self.size[0] and box_w<=self.size[1]:
                    xstart = ori_x2 - self.size[0]
                    ystart = ori_y2 - self.size[1]
                    if xstart<0:xstart=0
                    if ystart<0:ystart=0
                    x1 = random.randint(xstart, ori_x1)
                    # print((ystart, ori_y1))
                    y1 = random.randint(ystart, ori_y1)
                    x2 = x1+self.size[0]
                    y2 = y1+self.size[1]
                    if x2 > w or y2 > h or x1 < 0 or y1 <0: continue
                    s, poly_add = self.is_cutoff_poly(obj_polys, x1, y1, x2, y2) # 原图的标签框和裁剪区域
                    if not s: continue
                    else:
                        res_.append([x1, y1, x2, y2, poly_add])
                        break
                else: break
        return res_

    def is_cutoff_poly(self, polys_, x1, y1, x2, y2):
        contain_poly = []
        polys = copy.deepcopy(polys_)
        for poly in polys:
            _, x3, y3, x4, y4 = poly
            #判断两个矩形是否相交
            overlap = ((x3>x1 and x3<x2) and x4 > x2) or ((x4>x1 and x3<x2) and x3 < x1) or \
                      ((y3>y1 and y3<y2) and y4 > y2) or ((y4>y1 and y3<y2) and y3 < y1)
            if overlap:
                return False, contain_poly
            #判断其中一个矩形是否包含另一个
            containment = (x1 <= x3 and y1 <= y3 and x2 >= x4 and y2 >= y4) # or (x1 >= x3 and y1 >= y3 and x2 <= x4 and y2 <= y4)
            if containment: # 把原图标签框转换到1280上
                poly[1]-=x1
                poly[2]-=y1
                poly[3]-=x1
                poly[4]-=y1
                contain_poly.append(poly)
        return True, contain_poly


def split_train_val(data_folder, split_ratio, data_type):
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


    if data_type == 'backgrounds':
        os.remove(source_image)
    elif data_type == 'defects':
        source_label = r"{}\labels".format(data_folder)
        train_labels_path = r'{}\train\labels'.format(data_folder)
        val_labels_path = r'{}\val\labels'.format(data_folder)
        # 创建训练集和测试集文件夹
        if os.path.exists(train_labels_path):
            shutil.rmtree(train_labels_path)
        os.makedirs(train_labels_path, exist_ok=True)
        if os.path.exists(val_labels_path):
            shutil.rmtree(val_labels_path)
        os.makedirs(val_labels_path, exist_ok=True)


        # 将文件复制到训练集和测试集文件夹
        for image_file in train_files:
            source_l = os.path.join(source_label, image_file.replace('.jpg', '.txt'))
            de_l = os.path.join(train_labels_path, image_file.replace('.jpg', '.txt'))
            shutil.copy(source_l, de_l)

        for image_file in test_files:
            source_l = os.path.join(source_label, image_file.replace('.jpg', '.txt'))
            de_l = os.path.join(val_labels_path, image_file.replace('.jpg', '.txt'))
            shutil.copy(source_l, de_l)
        shutil.rmtree(source_image)
        shutil.rmtree(source_label)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--source_data_folder', default=r"G:\DefectDetection\Tianji\BD_data\20250326\ori_data\defects",
                        type=str, help='source data folder')
    parser.add_argument('--save_data_folder', default=r"G:\DefectDetection\Tianji\BD_data\20250326\train_data\defects",
                        type=str, help='save data folder')
    parser.add_argument('--expansion', default=".bmp",
                        type=str, help='save data folder')
    parser.add_argument('--split_ratio', default=1, type=float, help='source data folder')
    parser.add_argument('--data_type', default="defects", type=str, help='defects or backgrounds')
    parser.add_argument('--crop_size', default=1280, type=int, help='crop image size')
    arg = parser.parse_args()

    data_type = arg.data_type

    input_path = arg.source_data_folder
    output_path = arg.save_data_folder

    RCD = RandomCropData(size=(arg.crop_size, arg.crop_size))

    imgdir_path = os.path.join(input_path, 'images')
    labeldir_path = os.path.join(input_path, 'labels')
    imgdir_out_path = os.path.join(output_path, 'images')
    os.makedirs(imgdir_out_path, exist_ok=True)

    if data_type == 'defects':
        labeldir_out_path = os.path.join(output_path, 'labels')
        os.makedirs(labeldir_out_path, exist_ok=True)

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
        datas = RCD.crop_main(img_path, label_path)
        num = 0
        if len(datas) != 0:
            for data in datas:
                cut_img, labels = data[:]
                save_path = os.path.join(imgdir_out_path, name + '_' + str(num) + '.jpg')
                cv2.imwrite(save_path, cut_img)
                cut_h, cut_w = cut_img.shape[:2]

                #生成相应标注文件
                if data_type == 'defects':
                    ana_txt_name = name + '_' + str(num) + ".txt"  # 对应的txt名字，与jpg一致
                    f_txt = open(os.path.join(labeldir_out_path, ana_txt_name), 'w')
                    for label in labels:
                        box = convert((640, 640), label[1:5])
                        f_txt.write("%s %s %s %s %s\n" % (int(label[0]), box[0], box[1], box[2], box[3]))
                    f_txt.close()
                num += 1

    split_train_val(output_path, arg.split_ratio, data_type)