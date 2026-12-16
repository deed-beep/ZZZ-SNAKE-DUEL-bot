"""Run the exported recognizer on one calibrated board image."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from data import (COLS, HEIGHT, NATIVE_HEIGHT, NATIVE_WIDTH, ROOT, ROWS, WIDTH, cpu_session, prepare_rgb)

DELIVERY = ROOT / '交付'
MODEL = DELIVERY / 'grid18_gpu.torchscript.pt'


def as_rgb(image, rect=None):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('需要 uint8 三通道 BGR 图片。')
    if rect is not None:
        x,y,w,h = rect
        H,W = image.shape[:2]
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x+w > W or y+h > H:
            raise ValueError('棋盘裁剪矩形超出图片。')
        image = image[y:y+h,x:x+w]
    if image.shape[:2] == (NATIVE_HEIGHT,NATIVE_WIDTH):
        return prepare_rgb(image)
    if rect is None and image.shape[:2] not in ((800,928),(HEIGHT,WIDTH)):
        raise ValueError('请传入完整棋盘裁图，或用 --rect x y w h 指定棋盘边界。')
    if image.shape[:2] != (HEIGHT,WIDTH):
        image = cv2.resize(image,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)


class GridRecognizer:
    def __init__(self, model_path=MODEL, device='cuda'):
        self.device = torch.device(device)
        if self.device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA 不可用。')
        with open(model_path,'rb') as weights:
            self.model = torch.jit.load(weights,map_location=self.device).eval()

    @torch.inference_mode()
    def logits_rgb_batch(self, images):
        if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (HEIGHT, WIDTH, 3):
            raise ValueError(f'需要一批 {WIDTH}×{HEIGHT} 的 RGB uint8 棋盘输入。')
        tensor = torch.from_numpy(np.require(images, requirements=('C', 'W'))).to(self.device)
        with torch.autocast(device_type=self.device.type,dtype=torch.float16,enabled=self.device.type=='cuda'):
            result = self.model(tensor)
        if result.shape != (len(images), 18, ROWS, COLS):
            raise ValueError(f'模型返回的棋盘形状无效：{tuple(result.shape)}')
        return result

    def logits_rgb(self, rgb):
        return self.logits_rgb_batch(rgb[None])[0]

    def predict_bgr(self, image, rect=None):
        return self.logits_rgb(as_rgb(image,rect)).argmax(0).to(torch.uint8).cpu().numpy()


