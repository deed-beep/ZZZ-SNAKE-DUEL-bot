"""One-step board sampling. Source pixels are valid until the next grab only."""
import numpy as np
import cv2
def sample_board(raw):
    if raw is None or raw.dtype!=np.uint8 or raw.ndim!=3 or raw.shape[2] not in (3,4):
        raise ValueError('需要同一抓屏时刻的 BGR 或 BGRA 棋盘。')
    # Conversion before resizing also strips the padding byte in strided MSS crops.
    if raw.shape[-1]==4:
        raw=cv2.cvtColor(raw,cv2.COLOR_BGRA2BGR)
    elif not raw.flags.c_contiguous:
        raw=np.ascontiguousarray(raw)
    small=cv2.resize(raw,(464,400),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small,cv2.COLOR_BGR2RGB)
def from_camera(cam):
    raw=cam.source_pixels
    if raw is None or cam.frame_time is None or cam.last_box is None:
        raise RuntimeError('本帧没有可供 CNN 使用的原始棋盘。')
    l,t,r,b=cam.last_box
    if raw.shape[:2]!=(b-t,r-l):
        raise RuntimeError('原始棋盘与窗口裁剪范围不一致。')
    return sample_board(raw)
