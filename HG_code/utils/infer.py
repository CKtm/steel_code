#!/usr/bin/env python3
# coding:utf-8
import torch, cv2
import numpy as np

from NMS import non_max_suppression_v8
from engine import *
import time
from pre_process import *
from copy import deepcopy
import pycuda.driver as cuda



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
        # self.inputs, self.outputs, self.bindings, self.stream = \
        #     allocate_buffers(self.trt_engine)
        self.context = self.trt_engine.create_execution_context()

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
        self.inputs = []
        batch_size = im.shape[0]

        inputs, outputs, bindings, stream, self.context = allocate_buffers(self.trt_engine, self.context, batch_size)

        np.copyto(inputs[0].host, im.ravel())
        self.ctx.push()
        pred = do_inference(self.context, bindings=bindings, inputs=inputs,
                            outputs=outputs, stream=stream)
        self.ctx.pop()

        A = np.any(np.array(pred))

        if A:
            preds = torch.Tensor(np.array(pred).reshape(batch_size, 4+self.cn, 8400))	# 根据onnx模型输出尺寸更改
            preds = non_max_suppression_v8(preds, 0.5, 0.5)
        else: preds = [[[]]]
        return preds

    def main(self, image):
        img = self.preprocess(image)
        results = self.infer(img)
        return results, img, self.trt_engine, self.context

