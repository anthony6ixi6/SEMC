import os
import argparse
from pathlib import Path
import numpy as np
import cv2
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as Rot


class Transform:
    def __init__(self, translation: np.ndarray, rotation: Rot):
        if translation.ndim > 1:
            self._translation = translation.flatten()
        else:
            self._translation = translation
        assert self._translation.size == 3
        self._rotation = rotation

    @staticmethod
    def from_transform_matrix(transform_matrix: np.ndarray):
        translation = transform_matrix[:3, 3]
        rotation = Rot.from_matrix(transform_matrix[:3, :3])
        return Transform(translation, rotation)

    @staticmethod
    def from_rotation(rotation: Rot):
        return Transform(np.zeros(3), rotation)

    def R_matrix(self):
        return self._rotation.as_matrix()

    def R(self):
        return self._rotation

    def t(self):
        return self._translation

    def T_matrix(self) -> np.ndarray:
        return self._T_matrix_from_tR(self._translation, self._rotation.as_matrix())

    def q(self):
        # returns (x, y, z, w)
        return self._rotation.as_quat()

    def euler(self):
        return self._rotation.as_euler('xyz', degrees=True)

    def __matmul__(self, other):
        # a (self), b (other)
        # returns a @ b
        rotation = self._rotation * other._rotation
        translation = self._rotation.apply(other._translation) + self._translation
        return Transform(translation, rotation)

    def inverse(self):
        # 计算逆变换
        rotation = self._rotation.inv()
        translation = - rotation.apply(self._translation)
        return Transform(translation, rotation)

    @staticmethod
    def _T_matrix_from_tR(t, R):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        return T


def process_sequence(seqpath):
    """处理单个序列目录"""
    seqpath = Path(seqpath)
    if not seqpath.is_dir():
        print(f"警告: 目录 {seqpath} 不存在，已跳过")
        return

    print(f'开始处理: {seqpath}')

    # 检查校准文件
    confpath = seqpath / 'calibration' / 'cam_to_cam.yaml'
    if not confpath.exists():
        print(f"警告: 校准文件 {confpath} 不存在，已跳过该序列")
        return
    conf = OmegaConf.load(confpath)

    # 定义输入输出目录
    images_left_dir = seqpath / 'images' / 'left'
    outdir = images_left_dir / 'ev_inf'
    os.makedirs(outdir, exist_ok=True)

    image_in_dir = images_left_dir / 'rectified'
    if not image_in_dir.is_dir():
        print(f"警告: 图像目录 {image_in_dir} 不存在，已跳过该序列")
        return

    # 读取相机参数并计算映射
    K_r0 = np.eye(3)
    K_r0[[0, 1, 0, 1], [0, 1, 2, 2]] = conf['intrinsics']['camRect0']['camera_matrix']
    K_r1 = np.eye(3)
    K_r1[[0, 1, 0, 1], [0, 1, 2, 2]] = conf['intrinsics']['camRect1']['camera_matrix']

    R_r0_0 = Rot.from_matrix(np.array(conf['extrinsics']['R_rect0']))
    R_r1_1 = Rot.from_matrix(np.array(conf['extrinsics']['R_rect1']))

    T_r0_0 = Transform.from_rotation(R_r0_0)
    T_r1_1 = Transform.from_rotation(R_r1_1)
    T_1_0 = Transform.from_transform_matrix(np.array(conf['extrinsics']['T_10']))

    T_r1_r0 = T_r1_1 @ T_1_0 @ T_r0_0.inverse()
    R_r1_r0_matrix = T_r1_r0.R().as_matrix()
    P_r1_r0 = K_r1 @ R_r1_r0_matrix @ np.linalg.inv(K_r0)

    # 准备坐标映射
    ht = 480
    wd = 640
    coords = np.stack(np.meshgrid(np.arange(wd), np.arange(ht)), axis=-1)
    coords_hom = np.concatenate((coords, np.ones((ht, wd, 1))), axis=-1)
    mapping = (P_r1_r0 @ coords_hom[..., None]).squeeze()
    mapping = (mapping / mapping[..., -1][..., None])[..., :2]
    mapping = mapping.astype('float32')

    # 处理目录中的所有PNG图像
    image_files = list(image_in_dir.glob('*.png'))
    if not image_files:
        print(f"警告: 目录 {image_in_dir} 中没有找到PNG图像")
        return

    for entry in image_files:
        image_out_file = outdir / entry.name
        if image_out_file.exists():
            continue  # 跳过已处理的文件

        image_in = cv2.imread(str(entry))
        if image_in is None:
            print(f"警告: 无法读取图像 {entry}，已跳过")
            continue

        # 应用映射
        image_out = cv2.remap(image_in, mapping, None, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(image_out_file), image_out)

    print(f'完成处理: {seqpath}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--basepath', type=str,
                        default='/home/user/lzx/Dataset/DSEC-NIGHT',
                        help='基础数据集目录')
    parser.add_argument('--sequence', type=str,
                        default='zurich_city_09',
                        help='序列前缀')
    parser.add_argument('--suffixes', type=str,
                        default='e',
                        help='序列后缀，用逗号分隔')

    args = parser.parse_args()

    # 解析后缀列表
    suffixes = args.suffixes.split(',')

    # 批量处理所有序列
    for suffix in suffixes:
        seq_dir = os.path.join(args.basepath, f"{args.sequence}_{suffix}")
        process_sequence(seq_dir)

    print("所有序列处理完成!")
