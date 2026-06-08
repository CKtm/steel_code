import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
sys.path.append(os.path.join(parent_dir, 'ultralytics'))
from ultralytics import YOLO
import onnx
import torch
import subprocess
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

model_name = 'HG_v8_250326'
pt_p = os.path.join("G:/DefectDetection/Tianji/algorithm/algorithm/ultralytics/HG_code/Tianji_models", model_name, "weights/best.pt")
# model = YOLO(pt_p)  # load a custom trained
# # # Export the model
# model.export(format='onnx', opset=12, imgsz=640, dynamic=True, simplify=True)
# # model.export(format='engine', opset=12, imgsz=640, dynamic=False, simplify=True )
#
#
# # path1 = "/data_abin/Runs/HG/v9/HG_v9_240509_ND240425-08RGBI3/weights/best_converted.onnx"
# # path2 = "/data_abin/Runs/HG/v9/HG_v9_240509_ND240425-08RGBI3/weights/best_converted_.onnx"
# # onnx.utils.extract_model(path1,path2, ['images'], ['output0'])
#
# onnx_model = onnx.load(os.path.join("G:/DefectDetection/Tianji/algorithm/algorithm/ultralytics/HG_code/Tianji_models", model_name, "weights/best.onnx"))
#
# for input in onnx_model.graph.input:
#     for node in onnx_model.graph.node:
#         for i, name in enumerate(node.input):
#             if name == input.name:
#                 node.input[i] = "Input"
#     print("input:", input.name)
#     input.name = "Input"
#
# for output in onnx_model.graph.output:
#     for node in onnx_model.graph.node:
#         for i, name in enumerate(node.output):
#             if name == output.name:
#                 node.output[i] = "Output"
#     print("output:", output.name)
#     output.name = "Output"
#
# onnx.save(onnx_model, os.path.join("G:/DefectDetection/Tianji/algorithm/algorithm/ultralytics/HG_code/Tianji_models", model_name, "weights", model_name + ".onnx"))



# # 定义命令和参数
command = [
    "trtexec",
    "--onnx=G:/DefectDetection/Tianji/algorithm/algorithm/ultralytics/HG_code/Tianji_models/" + model_name + '/weights/' + model_name + '.onnx',
    "--saveEngine=G:/DefectDetection/Tianji/algorithm/algorithm/ultralytics/HG_code/Tianji_models/" + model_name + '/weights/' + model_name + '.engine',
    # os.path.join("G:/DefectDetection/Tianji/algorithm/algorithm/ultralytics/HG_code/Tianji_models", model_name, 'weights', model_name + '.onnx'),
    # os.path.join("G:/DefectDetection/Tianji/algorithm/algorithm/ultralytics/HG_code/Tianji_models", model_name, 'weights', model_name + '.engine'),
    "--fp16",
    "--minShapes=Input:1x3x640x640",
    "--optShapes=Input:20x3x640x640",
    "--maxShapes=Input:20x3x640x640",
    "--memPoolSize=workspace:4096MiB"
]

# 使用 subprocess 运行命令
result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

# 获取命令的输出和错误信息
stdout = result.stdout.decode('utf-8')
stderr = result.stderr.decode('utf-8')

if result.returncode == 0:
    print("命令成功执行")
else:
    print("命令执行失败")
    print("错误输出:\n", stderr)
