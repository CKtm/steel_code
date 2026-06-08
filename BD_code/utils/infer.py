#!/usr/bin/env python3
# coding:utf-8
import torch, cv2
import numpy as np
from engine import *
import time
from utils.pre_process import *
from copy import deepcopy
import pycuda.driver as cuda
from sahi_prediction_self import non_max_suppression_v8


class Detection():
    def __init__(self, weights, cls_num=2) -> None:
        super(Detection,self).__init__()
        self.cn = cls_num
        cuda.init()
        device = cuda.Device(0)
        self.ctx = device.make_context()	# 避免多进程使用时报错
        self.weights = weights
        self.trt_engine = None
        if not self.trt_engine:
            print("Loading cached TensorRT engine from {}".format(self.weights))
            self.trt_engine = load_engine(self.weights)
        self.inputs, self.outputs, self.bindings, self.stream = \
            allocate_buffers(self.trt_engine)
        self.context = self.trt_engine.create_execution_context()

    def preprocess1(self,im0):
        # stride = int(32)  # model stride
        # img = letterbox(im0, 640, auto=False)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, to 3x416x416
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img)#.to(device)
        img = img.float()  # uint8 to fp16/32
        img /= 255.0  # 0 - 255 to 0.0 - 1.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)
        return img


    def preprocess(self,img):  # img0原始图像，img预处理后图像
        img = img[:, :, :, ::-1].transpose(0, 3, 1, 2)  # 将图像的RGB维度颠倒并进行通道交换
        img = np.ascontiguousarray(img)  # 将一个内存不连续存储的数组转换为内存连续存储的数组，使得运行速度更快
        img = torch.from_numpy(img)#.to(device)
        img = img.float()
        img /= 255.0

        # 使用torchvision.transforms进行图像缩放
        transform = transforms.Compose([
            transforms.Resize((640, 640))  # 调整图像大小为640x640
        ])

        # 注意：transforms需要在PIL Image或torch张量上操作，
        # 因此我们需要对每张图像单独处理。
        img = torch.stack([transform(i) for i in img])
        return img


    def infer(self,im):
        # batch_size = im.shape[0]
        # self.context.set_tensor_shape("Input", (batch_size, *self.trt_engine.get_tensor_shape("Input")[1:]))
        np.copyto(self.inputs[0].host, im.ravel())
        self.ctx.push()
        pred = do_inference(self.context, bindings=self.bindings, inputs=self.inputs,
                            outputs=self.outputs, stream=self.stream)
        self.ctx.pop()

        A = np.any(np.array(pred))

        if A:
            preds = torch.Tensor(np.array(pred).reshape(1, 4+self.cn, 8400))	# 根据onnx模型输出尺寸更改
            preds = non_max_suppression_v8(preds, 0.5, 0.5)
        else: preds = [[[]]]
        return preds[0]

    def main(self, image):
        img = self.preprocess(image)
        results = self.infer(img)
        return results, img, self.trt_engine, self.context

