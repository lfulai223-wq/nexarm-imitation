"""不靠码（2026-12-01）的单元测试：缓存的对齐、没有码时找药盒、背景特征匹配的相机移动检测。不碰真机、不开相机。

    $V -m unittest discover -s agent -p 'test_*.py' -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import vision


def textured_scene(seed: int = 0) -> np.ndarray:
    """1920×1080 的"背景"：随机块状纹理（像桌面、底座、墙上的细节），起点区之外也有足够多的角点。"""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (135, 240, 3), dtype=np.uint8)
    img = cv2.resize(small, (1920, 1080), interpolation=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(img, (3, 3), 0)


class CameraShiftTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ref = textured_scene()
        self.A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    def shifted(self, dx_small: float = 0.0, rot_deg: float = 0.0) -> np.ndarray:
        M = cv2.getRotationMatrix2D((960, 540), rot_deg, 1.0)
        M[0, 2] += dx_small * 1920 / vision.W
        return cv2.warpAffine(self.ref, M, (1920, 1080), borderMode=cv2.BORDER_REFLECT)

    def test_same_view_is_ok(self) -> None:
        r = vision.camera_shift(self.ref, self.A, ref=self.ref)
        self.assertEqual(r["status"], "ok", r)
        self.assertLess(r["shift_px"], 0.5)

    def test_translation_beyond_threshold_alarms(self) -> None:
        r = vision.camera_shift(self.shifted(dx_small=8), self.A, ref=self.ref)
        self.assertEqual(r["status"], "moved", r)
        self.assertAlmostEqual(r["shift_px"], 8, delta=1.0)

    def test_small_translation_is_ok_and_measured(self) -> None:
        r = vision.camera_shift(self.shifted(dx_small=2), self.A, ref=self.ref)
        self.assertEqual(r["status"], "ok", r)
        self.assertAlmostEqual(r["shift_px"], 2, delta=0.7)

    def test_rotation_beyond_threshold_alarms(self) -> None:
        r = vision.camera_shift(self.shifted(rot_deg=1.5), self.A, ref=self.ref)
        self.assertEqual(r["status"], "moved", r)

    def test_blank_view_cannot_be_verified(self) -> None:
        blank = np.full((1080, 1920, 3), 128, np.uint8)
        self.assertEqual(vision.camera_shift(blank, self.A, ref=self.ref)["status"], "unverified")

    def test_no_reference_file(self) -> None:
        with patch.object(vision, "STAND_REF", Path(tempfile.mkdtemp()) / "none.jpg"):
            self.assertEqual(vision.camera_shift(self.ref, self.A)["status"], "no_reference")


class MarkerlessBoxTest(unittest.TestCase):
    def test_cache_roundtrip(self) -> None:
        tmp = Path(tempfile.mkdtemp()) / "cam.json"
        A = np.array([[1.0047, 0.0193, -4.667], [-0.0165, 1.0015, 5.868]])
        with patch.object(vision, "CAMERA_CACHE", tmp):
            self.assertIsNone(vision.cached_affine())
            vision.save_camera_cache(A, [3, 0, 2])
            np.testing.assert_allclose(vision.cached_affine(), A, atol=1e-5)

    def test_box_on_old_marker_spot_is_found_without_markers(self) -> None:
        # 桌面是饱和的橙色；药盒（白色）正好放在原来 1 号码的位置上。不靠码时不能再按码的位置挖白纸
        frame = np.zeros((vision.H, vision.W, 3), np.uint8)
        frame[:] = (40, 120, 230)  # BGR 橙色桌面
        cx, cy = vision.REF[1]
        cv2.rectangle(frame, (int(cx - 40), int(cy - 12)), (int(cx + 40), int(cy + 12)), (235, 235, 235), -1)
        cv2.rectangle(frame, (int(cx - 32), int(cy - 7)), (int(cx + 32), int(cy + 7)), (200, 90, 30), -1)  # 蓝色印刷
        b = vision.find_box(frame, A=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
        self.assertIsNotNone(b)
        self.assertAlmostEqual(float(b["center"][0]), cx, delta=3)

    def test_white_distractor_larger_than_box_is_ignored(self) -> None:
        # 12-01：一个比药盒大的白色塑料袋放在起点区，原来"挑最大的发白块"会挑中它
        frame = np.zeros((vision.H, vision.W, 3), np.uint8)
        frame[:] = (40, 120, 230)
        I = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        cv2.rectangle(frame, (250, 280), (360, 315), (240, 240, 240), -1)        # 白色干扰物，大
        cv2.rectangle(frame, (300, 170), (380, 196), (235, 235, 235), -1)        # 药盒白边
        cv2.rectangle(frame, (308, 175), (372, 191), (200, 90, 30), -1)          # 药盒的蓝色印刷（BGR）
        b = vision.find_box(frame, A=I)
        self.assertIsNotNone(b)
        self.assertAlmostEqual(float(b["center"][1]), 183, delta=4)

    def test_white_only_blob_is_not_a_box(self) -> None:
        frame = np.zeros((vision.H, vision.W, 3), np.uint8)
        frame[:] = (40, 120, 230)
        cv2.rectangle(frame, (300, 170), (380, 196), (235, 235, 235), -1)
        self.assertIsNone(vision.find_box(frame, A=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])))


if __name__ == "__main__":
    unittest.main()
