"""/Top_image 編碼與發布（spec §5.2）。

- LeRobot 影格為 RGB/uint8/HxWxC numpy；壓 JPEG 前轉 BGR 避免色彩反相。
- 支援 compressed(JPEG) 與 raw(rgb8) 兩種輸出。
"""

from __future__ import annotations

import cv2
import numpy as np
from sensor_msgs.msg import CompressedImage, Image


def _to_hwc_uint8_rgb(frame) -> np.ndarray | None:
    """容錯轉成 HxWxC / uint8 / RGB。"""
    if frame is None:
        return None
    if hasattr(frame, "cpu"):       # torch tensor
        frame = frame.cpu().numpy()
    frame = np.asarray(frame)
    # (C,H,W) -> (H,W,C)
    if frame.ndim == 3 and frame.shape[0] == 3:
        frame = np.transpose(frame, (1, 2, 0))
    # float [0,1] -> uint8
    if frame.dtype != np.uint8:
        if frame.max() <= 1.0:
            frame = (frame * 255.0)
        frame = frame.astype(np.uint8)
    return frame


class TopImagePublisher:
    def __init__(self, publisher, msg_type: str, frame_id: str, jpeg_quality: int, clock):
        self._pub = publisher
        self._msg_type = msg_type           # "compressed" | "raw"
        self._frame_id = frame_id
        self._jpeg_quality = int(jpeg_quality)
        self._clock = clock

    def publish(self, frame) -> bool:
        """編碼並發布一張俯視影像。回傳是否成功。"""
        rgb = _to_hwc_uint8_rgb(frame)
        if rgb is None:
            return False

        stamp = self._clock.now().to_msg()
        if self._msg_type == "raw":
            msg = Image()
            msg.header.stamp = stamp
            msg.header.frame_id = self._frame_id
            msg.height, msg.width = rgb.shape[0], rgb.shape[1]
            msg.encoding = "rgb8"
            msg.is_bigendian = 0
            msg.step = rgb.shape[1] * 3
            msg.data = np.ascontiguousarray(rgb).tobytes()
            self._pub.publish(msg)
            return True

        # compressed JPEG（先轉 BGR）
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality])
        if not ok:
            return False
        msg = CompressedImage()
        msg.header.stamp = stamp
        msg.header.frame_id = self._frame_id
        msg.format = "jpeg"
        msg.data = buf.tobytes()
        self._pub.publish(msg)
        return True
