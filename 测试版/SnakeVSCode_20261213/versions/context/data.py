from pathlib import Path
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parent
ROWS, COLS, CELL = 25, 29, 16
HEIGHT, WIDTH = ROWS * CELL, COLS * CELL
NATIVE_WIDTH, NATIVE_HEIGHT = 1264, 1100

def cpu_session():
    from recognition_cpu import CoreSession
    return CoreSession()

def prepare_rgb(bgr):
    if bgr.dtype != np.uint8 or bgr.shape != (NATIVE_HEIGHT, NATIVE_WIDTH, 3):
        raise ValueError('需要原始的 1264×1100 棋盘裁图，格式为 uint8 BGR。')
    scaled = cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB)


