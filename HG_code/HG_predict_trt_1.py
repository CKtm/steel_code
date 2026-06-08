"""
切图后预测，自写，需保证输入图像正确，传递参数正确，并没有把各情况设置错误返回
"""

import argparse
import glob
import os
import sys
# 获取脚本 B 和 C 所在的文件夹路径
subfolder_path = os.path.join(os.path.dirname(__file__), 'utils')
# 将该路径添加到 sys.path 中
sys.path.append(subfolder_path)

from utils.NMS import non_max_suppression_v8_all
from tqdm import tqdm
from utils.plots import plot_one_box
from utils.pre_process import *
from utils.infer import Detection as trt_Detection
import pycuda

# 传入参数
parser = argparse.ArgumentParser()

parser.add_argument('--img_files', default=r"E:\wx_work\HG\datasets\pull_data\2026_3_30\img_output\images",
                    type=str, help='images data dir')
parser.add_argument('--out_files', default=r"E:\wx_work\HG\datasets\pull_data\2026_3_30\img_output_HG",
                    type=str, help='output save dir')
parser.add_argument('--model_path',
                    default= r"E:\wx_work\HG\code\HG_code\Tianji_models\HG_v8_260317.trt",
                    type=str, help='weight')
parser.add_argument('--device', default=0, type=int, help="which device to choise")
# 小缺陷
parser.add_argument('--cut_conf', default=0.3, type=float, help='images data dir')
parser.add_argument('--cut_iou', default=0.5, type=float, help='output save dir')
# 大缺陷
parser.add_argument('--ori_conf', default=0.2, type=float, help='images data dir')
parser.add_argument('--ori_iou', default=0.3, type=float, help='output save dir')
parser.add_argument('--whole', default=False, type=bool, help='whole img det')
arg = parser.parse_args()

# 缺陷类别
class_name = ['area', "linear"]
# class_name = ['area', "linear","linear_s"]


def convert(size, box):
    x_center = (box[0] + box[2]) / 2.0
    y_center = (box[1] + box[3]) / 2.0
    x = x_center / size[0]
    y = y_center / size[1]

    w = (box[2] - box[0]) / size[0]
    h = (box[3] - box[1]) / size[1]

    return (x, y, w, h)

def batch_split(lst, batch_size):
    """
    Split a list into batches of specified size.

    Args:
    - lst: The list to split.
    - batch_size: The size of each batch.

    Returns:
    A list of batches.
    """
    return [lst[i:i+batch_size] for i in range(0, len(lst), batch_size)]

def get_image_files(directory):
    image_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp')):
                image_files.append(os.path.join(root, file))
    return image_files

def main(img, model):
    # 切片
    slice_height = 1280
    slice_width = 1280

    slice_imgs, starting_pixel_list = slice_image(
        img,
        slice_height=slice_height,
        slice_width=slice_width,
        overlap_height_ratio=0.25,
        overlap_width_ratio=0.25)

    batch = 1
    batches = batch_split(slice_imgs, batch)
    tensor_list = []
    for slice_img in batches:
    # 切片打包
        slice_img_np = np.array(slice_img)
        slice_preds, slice_input, engine, context = model.main(slice_img_np)
        for i in range(len(slice_preds)):
            slice_preds[i][:4] = scale_boxes(slice_input.shape[2:], slice_preds[i][:4], slice_img_np.shape[1:3]).round()  # 坐标还原
        tensor_list.extend(slice_preds)

    # 切片坐标还原
    for coordinate, offset in zip(tensor_list, starting_pixel_list):
        if len(coordinate) > 0:  # 确保坐标不为空
            # print(1)
            coordinate[:, [0, 2]] += offset[0]
            coordinate[:, [1, 3]] += offset[1]

    if arg.whole:
        # 整图推理预测
        # 整图需要resize，加维度，前处理
        ori_img, scale, dw = letterbox(img, new_shape=[640, 640], scaleFill=True)
        ori_img_np = ori_img[np.newaxis, :, :]

        img_preds, img_input, engine, context = model.main(ori_img_np)

        img_preds[0][:4] = scale_boxes(img_input.shape[2:], img_preds[0][:4], img.shape).round()  # 坐标还原
    else: img_preds=[]

    # 整图推理结果与切片推理结果汇总
    # result_list = tensor_list.extend(img_preds)
    if len(img_preds)!=0:
        result_list = tensor_list + img_preds
    else: result_list = tensor_list

    if len(result_list)!=0:
        result_preds_list = torch.cat(result_list, dim=0)
        result_preds_list = result_preds_list.unsqueeze(0)
        # 所有结果二次NMS
        iou_threshold = 0.1
        results = non_max_suppression_v8_all(result_preds_list, iou_threshold, nc=3)
    else:
        results = [[]]

    return results, engine, context

def find_image_files(root_dir):
    image_files = []
    image_extensions = [".jpg"] #[".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff"]
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if any(file.endswith(ext) for ext in image_extensions):
                image_files.append(os.path.join(root, file))
    return image_files

def check_file_extension(file_path):
    _, file_extension = os.path.splitext(file_path)
    return file_extension

if __name__ == '__main__':
    try:
        # class_name = ['area', "linear", "linear_s"]
        class_name = ['area', "linear"]
        # 模型加载
        extension = check_file_extension(arg.model_path)
        model = trt_Detection(arg.model_path, cls_num=len(class_name))

        img_files = arg.img_files
        out_files = arg.out_files

        output_file = os.path.join(out_files, 'show_box')
        os.makedirs(output_file, exist_ok=True)

        label_out_folder = os.path.join(out_files, 'labels')
        os.makedirs(label_out_folder, exist_ok=True)

        # 创建标签类别文档
        f_txt = open(os.path.join(label_out_folder, 'classes.txt'), 'w')
        for s in class_name:
            f_txt.write("%s\n" % s)

        # folder_fileList = os.listdir(img_files)
        folder_fileList = [file for file in os.listdir(img_files) if file.endswith(".jpg")]
        # folder_fileList = [file for file in os.listdir(img_files) if file.endswith(".bmp") and file != "defect3D.jpg"]

        for file in tqdm(folder_fileList, desc="Sub Progress", leave=False):
            # name = file.replace(".bmp", ".txt")
            name = file.replace(".jpg", ".txt")
            # 读取图片
            image_path = os.path.join(img_files, file)
            output_path = os.path.join(output_file, file)
            # print(image_path)
            img = cv2.imread(image_path)
            img0 = img.copy()
            with torch.no_grad():
                results, engine, context = main(img, model)
            # 判断是否有检测到缺陷，若无则后续不执行
            if len(results[0]) >= 1:
                # 获得图像的宽高，便于将坐标转换为yolo格式
                h, w = img.shape[:2]
                # 创建标签文档
                f_txt = open(os.path.join(label_out_folder, name), 'w')
                for l in results[0]:
                    xyxy = l[:4]
                    label = class_name[int(l[-1].item())] + "_" + str(round(l[-2].item(), 2))

                    width = xyxy[2] - xyxy[0]
                    height = xyxy[3] - xyxy[1]
                    area = width * height
                    aspect_ratio = width / height # 宽：高
                    if area>1400 and aspect_ratio>0.2: # 大面积
                        color = [0, 225, 0]
                    else: color = [0, 0, 225]

                    plot_one_box(xyxy, img0, color=color, line_thickness=2, label=label)
                    # plot_one_box(xyxy, img0, color=[0, 0, 225], line_thickness=2)

                    # 保存标注，为了便于修改标注信息，故不保存相应的conf
                    box = convert((w, h), xyxy.cpu().detach().numpy())
                    f_txt.write("%s %s %s %s %s\n" % (int(l[-1].item()), box[0], box[1], box[2], box[3]))

                # 保存带有标注框和置信度的检测结果图像
                output_path = os.path.join(output_file, file)

                cv2.imwrite(output_path, img0)
    except Exception as e:
        print(f"An error occurred: {e}")

    finally:
        if 'context' in locals():
            del context
        if 'engine' in locals():
            del engine

            # 手动弹出上下文
        current_context = pycuda.driver.Context.get_current()
        if current_context:
            current_context.pop()
