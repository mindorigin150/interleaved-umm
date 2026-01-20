import os
import numpy as np
import imageio
import torch

from matplotlib import cm
import torch.nn.functional as F
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont


def read_video_from_path(path):
    """
    从指定路径读取视频文件并转换为numpy数组

    Args:
        path: 视频文件路径

    Returns:
        np.ndarray: 形状为 (T, H, W, C) 的视频帧数组，T为帧数
        如果读取失败则返回None
    """
    try:
        reader = imageio.get_reader(path)
    except Exception as e:
        print("Error opening video file: ", e)
        return None
    frames = []
    for i, im in enumerate(reader):
        frames.append(np.array(im))
    return np.stack(frames)


def draw_circle(rgb, coord, radius, color=(255, 0, 0), visible=True, color_alpha=None):
    """
    在图像上绘制圆形标记点

    Args:
        rgb: PIL Image对象，要绘制的图像
        coord: tuple (x, y)，圆心坐标
        radius: int，圆的半径
        color: tuple (R, G, B)，圆的颜色，默认为红色
        visible: bool，是否可见。True时绘制实心圆，False时绘制空心圆
        color_alpha: int，透明度值(0-255)，None时使用255(完全不透明)

    Returns:
        PIL Image: 绘制后的图像
    """
    # 创建绘图对象
    draw = ImageDraw.Draw(rgb)
    # 计算圆的边界框
    left_up_point = (coord[0] - radius, coord[1] - radius)
    right_down_point = (coord[0] + radius, coord[1] + radius)
    # 添加透明度通道到颜色
    color = tuple(list(color) + [color_alpha if color_alpha is not None else 255])

    # 绘制椭圆(圆形)
    # visible为True时填充圆形，False时只绘制轮廓(空心圆)
    draw.ellipse(
        [left_up_point, right_down_point],
        fill=tuple(color) if visible else None,
        outline=tuple(color),
    )
    return rgb


def draw_circle_with_text(rgb, coord, radius, text=None, color=(255, 0, 0), font_size=20):
    """
    在图像上绘制原型标记点及文字标签
    """
    draw = ImageDraw.Draw(rgb)
    # 绘制圆形
    left_up_point = (coord[0] - radius, coord[1] - radius)
    right_down_point = (coord[0] + radius, coord[1] + radius)
    
    draw.ellipse(
        [left_up_point, right_down_point],
        fill=color,
        width=2
    )
    
    # 绘制文字
    if text:
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        font = ImageFont.truetype(font_path, font_size)
        text_pos = (coord[0] + radius + 4, coord[1] - radius - font_size // 2)
        draw.text(text_pos, str(text), fill=color, font=font)
    
    return rgb
    


def draw_line(rgb, coord_y, coord_x, color, linewidth):
    """
    在图像上绘制直线，用于连接轨迹点

    Args:
        rgb: PIL Image对象，要绘制的图像
        coord_y: tuple (x1, y1)，起点坐标
        coord_x: tuple (x2, y2)，终点坐标
        color: tuple (R, G, B)，线条颜色
        linewidth: int，线条宽度

    Returns:
        PIL Image: 绘制后的图像
    """
    draw = ImageDraw.Draw(rgb)
    draw.line(
        (coord_y[0], coord_y[1], coord_x[0], coord_x[1]),
        fill=tuple(color),
        width=linewidth,
    )
    return rgb


def add_weighted(rgb, alpha, original, beta, gamma):
    """
    图像加权混合，用于实现轨迹淡出效果

    公式: result = rgb * alpha + original * beta + gamma
    类似于OpenCV的cv2.addWeighted函数

    Args:
        rgb: np.ndarray，当前图像
        alpha: float，当前图像的权重
        original: np.ndarray，原始图像
        beta: float，原始图像的权重
        gamma: float，添加到结果的标量值

    Returns:
        np.ndarray: uint8类型的混合后图像
    """
    return (rgb * alpha + original * beta + gamma).astype("uint8")


class Visualizer:
    """
    视频轨迹可视化器类

    用于在视频帧上绘制点轨迹，支持多种颜色模式和可视化选项
    """
    def __init__(
        self,
        save_dir: str = "./results",  # 保存结果视频的目录
        grayscale: bool = False,  # 是否将视频转换为灰度图
        pad_value: int = 0,  # 视频边缘填充的像素数
        fps: int = 10,  # 输出视频的帧率
        mode: str = "rainbow",  # 颜色模式: 'rainbow'(彩虹色), 'cool'(冷色调), 'optical_flow'(光流颜色)
        linewidth: int = 2,  # 绘制线条和点的宽度
        show_first_frame: int = 10,  # 在视频开始时重复显示第一帧的次数
        tracks_leave_trace: int = 0,  # 轨迹保留的历史长度，0表示不显示轨迹线，-1表示无限长
        show_invisible: bool = False,  # 是否显示不可见的点(用空心圆表示)
    ):
        self.mode = mode
        self.save_dir = save_dir
        # 根据模式选择颜色映射
        if mode == "rainbow":
            self.color_map = cm.get_cmap("gist_rainbow")  # 彩虹色谱
        elif mode == "cool":
            self.color_map = cm.get_cmap(mode)  # 冷色调色谱
        self.show_first_frame = show_first_frame
        self.grayscale = grayscale
        self.tracks_leave_trace = tracks_leave_trace
        self.pad_value = pad_value
        self.linewidth = linewidth
        self.fps = fps
        self.show_invisible = show_invisible

    def visualize(
        self,
        video: torch.Tensor,  # (B,T,C,H,W) - 输入视频张量
        tracks: torch.Tensor,  # (B,T,N,2) - 轨迹坐标，N为点数
        visibility: torch.Tensor = None,  # (B, T, N) - 可见性标志，bool或float类型
        gt_tracks: torch.Tensor = None,  # (B,T,N,2) - 真实轨迹(ground truth)，用于对比
        segm_mask: torch.Tensor = None,  # (B,1,H,W) - 分割掩码，用于区分前景/背景
        filename: str = "video",  # 保存的文件名
        writer=None,  # tensorboard的SummaryWriter对象，用于训练时可视化
        step: int = 0,  # 训练步数，用于tensorboard记录
        query_frame=0,  # 查询帧索引，用于确定颜色映射的参考帧
        save_video: bool = True,  # 是否保存视频到文件
        compensate_for_camera_motion: bool = False,  # 是否补偿相机运动
        opacity: float = 1.0,  # 点的不透明度(0-1)
    ):
        """
        主可视化函数：在视频上绘制轨迹并保存

        Args:
            video: 输入视频张量，形状 (B,T,C,H,W)
            tracks: 轨迹坐标，形状 (B,T,N,2)，其中N是跟踪点数量
            visibility: 可见性标志，形状 (B,T,N)
            gt_tracks: 真实轨迹标注，用于对比
            segm_mask: 分割掩码，用于区分前景和背景点
            filename: 输出文件名
            writer: tensorboard writer
            step: 训练步数
            query_frame: 查询帧索引
            save_video: 是否保存视频
            compensate_for_camera_motion: 是否补偿相机运动
            opacity: 点的不透明度

        Returns:
            torch.Tensor: 可视化后的视频张量
        """
        # 如果需要补偿相机运动，必须提供分割掩码
        if compensate_for_camera_motion:
            assert segm_mask is not None
        # 根据查询帧的轨迹坐标提取分割掩码
        if segm_mask is not None:
            coords = tracks[0, query_frame].round().long()
            segm_mask = segm_mask[0, query_frame][coords[:, 1], coords[:, 0]].long()

        # 对视频进行边缘填充，填充值为255(白色)
        video = F.pad(
            video,
            (self.pad_value, self.pad_value, self.pad_value, self.pad_value),
            "constant",
            255,
        )
        # 计算透明度的alpha值(0-255)
        color_alpha = int(opacity * 255)
        # 轨迹坐标也需要相应偏移
        tracks = tracks + self.pad_value

        # 如果需要灰度图，转换视频并复制到3个通道
        if self.grayscale:
            transform = transforms.Grayscale()
            video = transform(video)
            video = video.repeat(1, 1, 3, 1, 1)

        # 在视频上绘制轨迹
        res_video = self.draw_tracks_on_video(
            video=video,
            tracks=tracks,
            visibility=visibility,
            segm_mask=segm_mask,
            gt_tracks=gt_tracks,
            query_frame=query_frame,
            compensate_for_camera_motion=compensate_for_camera_motion,
            color_alpha=color_alpha,
        )
        # 保存视频
        if save_video:
            self.save_video(res_video, filename=filename, writer=writer, step=step)
        return res_video

    def save_video(self, video, filename, writer=None, step=0):
        """
        保存可视化后的视频

        Args:
            video: torch.Tensor，视频张量
            filename: str，文件名(不含扩展名)
            writer: tensorboard SummaryWriter对象，如果提供则写入tensorboard
            step: int，训练步数
        """
        if writer is not None:
            # 写入tensorboard
            writer.add_video(
                filename,
                video.to(torch.uint8),
                global_step=step,
                fps=self.fps,
            )
        else:
            # 保存为本地视频文件
            os.makedirs(self.save_dir, exist_ok=True)
            # 将视频张量转换为帧列表
            wide_list = list(video.unbind(1))
            wide_list = [wide[0].permute(1, 2, 0).cpu().numpy() for wide in wide_list]

            # 准备视频文件路径
            save_path = os.path.join(self.save_dir, f"{filename}.mp4")

            # 创建视频写入器
            video_writer = imageio.get_writer(save_path, fps=self.fps)

            # 写入帧到视频文件(跳过前2帧和最后1帧)
            for frame in wide_list[2:-1]:
                video_writer.append_data(frame)

            video_writer.close()

            print(f"Video saved to {save_path}")

    def draw_tracks_on_video(
        self,
        video: torch.Tensor,
        tracks: torch.Tensor,
        visibility: torch.Tensor = None,
        segm_mask: torch.Tensor = None,
        gt_tracks=None,
        query_frame=0,
        compensate_for_camera_motion=False,
        color_alpha: int = 255,
    ):
        """
        在视频帧上绘制轨迹的核心函数

        Args:
            video: 视频张量 (B, T, C, H, W)
            tracks: 轨迹坐标 (B, T, N, 2)
            visibility: 可见性标志 (B, T, N)
            segm_mask: 分割掩码
            gt_tracks: 真实轨迹
            query_frame: 查询帧索引
            compensate_for_camera_motion: 是否补偿相机运动
            color_alpha: 颜色透明度

        Returns:
            torch.Tensor: 绘制后的视频张量
        """
        B, T, C, H, W = video.shape
        _, _, N, D = tracks.shape

        assert D == 2  # 确保轨迹是2D坐标
        assert C == 3  # 确保是RGB图像
        # 转换为numpy数组便于处理
        video = video[0].permute(0, 2, 3, 1).byte().detach().cpu().numpy()  # S, H, W, C
        tracks = tracks[0].long().detach().cpu().numpy()  # S, N, 2
        if gt_tracks is not None:
            gt_tracks = gt_tracks[0].detach().cpu().numpy()

        res_video = []

        # 复制输入视频帧
        for rgb in video:
            res_video.append(rgb.copy())
        # 初始化颜色数组 (T, N, 3)
        vector_colors = np.zeros((T, N, 3))

        # 根据模式设置颜色
        if self.mode == "optical_flow":
            # 光流模式：根据运动向量着色
            import flow_vis
            vector_colors = flow_vis.flow_to_color(tracks - tracks[query_frame][None])
        elif segm_mask is None:
            # 没有分割掩码的情况
            if self.mode == "rainbow":
                # 彩虹模式：根据查询帧中点的y坐标分配颜色
                y_min, y_max = (
                    tracks[query_frame, :, 1].min(),
                    tracks[query_frame, :, 1].max(),
                )
                norm = plt.Normalize(y_min, y_max)  # 归一化到[0,1]
                for n in range(N):
                    # 支持每个点有不同的查询帧
                    if isinstance(query_frame, torch.Tensor):
                        query_frame_ = query_frame[n]
                    else:
                        query_frame_ = query_frame
                    # 根据y坐标映射到彩虹色谱
                    color = self.color_map(norm(tracks[query_frame_, n, 1]))
                    color = np.array(color[:3])[None] * 255
                    vector_colors[:, n] = np.repeat(color, T, axis=0)
            else:
                # cool模式：颜色随时间变化
                for t in range(T):
                    color = np.array(self.color_map(t / T)[:3])[None] * 255
                    vector_colors[t] = np.repeat(color, N, axis=0)
        else:
            # 有分割掩码的情况：区分前景和背景
            if self.mode == "rainbow":
                # 背景点设为白色
                vector_colors[:, segm_mask <= 0, :] = 255

                # 前景点使用彩虹色
                y_min, y_max = (
                    tracks[0, segm_mask > 0, 1].min(),
                    tracks[0, segm_mask > 0, 1].max(),
                )
                norm = plt.Normalize(y_min, y_max)
                for n in range(N):
                    if segm_mask[n] > 0:
                        color = self.color_map(norm(tracks[0, n, 1]))
                        color = np.array(color[:3])[None] * 255
                        vector_colors[:, n] = np.repeat(color, T, axis=0)

            else:
                # 根据分割类别着色
                segm_mask = segm_mask.cpu()
                color = np.zeros((segm_mask.shape[0], 3), dtype=np.float32)
                color[segm_mask > 0] = np.array(self.color_map(1.0)[:3]) * 255.0
                color[segm_mask <= 0] = np.array(self.color_map(0.0)[:3]) * 255.0
                vector_colors = np.repeat(color[None], T, axis=0)

        # 绘制轨迹线
        if self.tracks_leave_trace != 0:
            # 从查询帧之后开始绘制轨迹
            for t in range(query_frame + 1, T):
                # 确定轨迹的起始帧
                # tracks_leave_trace >= 0: 只保留最近N帧的轨迹
                # tracks_leave_trace == -1: 保留所有历史轨迹
                first_ind = (
                    max(0, t - self.tracks_leave_trace)
                    if self.tracks_leave_trace >= 0
                    else 0
                )
                # 获取当前时间窗口的轨迹和颜色
                curr_tracks = tracks[first_ind : t + 1]
                curr_colors = vector_colors[first_ind : t + 1]

                # 如果需要补偿相机运动
                if compensate_for_camera_motion:
                    # 计算背景点的平均位移作为相机运动
                    diff = (
                        tracks[first_ind : t + 1, segm_mask <= 0]
                        - tracks[t : t + 1, segm_mask <= 0]
                    ).mean(1)[:, None]

                    # 从轨迹中减去相机运动，只保留前景点
                    curr_tracks = curr_tracks - diff
                    curr_tracks = curr_tracks[:, segm_mask > 0]
                    curr_colors = curr_colors[:, segm_mask > 0]

                # 绘制预测轨迹
                res_video[t] = self._draw_pred_tracks(
                    res_video[t],
                    curr_tracks,
                    curr_colors,
                )

                # 如果有真实轨迹，也绘制出来
                if gt_tracks is not None:
                    res_video[t] = self._draw_gt_tracks(
                        res_video[t], gt_tracks[first_ind : t + 1]
                    )

        # 绘制跟踪点
        for t in range(T):
            img = Image.fromarray(np.uint8(res_video[t]))
            for i in range(N):
                coord = (tracks[t, i, 0], tracks[t, i, 1])
                visibile = visibility[t, i]

                # 如果设置不显示不可见点，且当前点不可见，则跳过
                if not self.show_invisible and not visibile:
                    continue

                # 只绘制非零坐标的点
                if coord[0] != 0 and coord[1] != 0:
                    # 如果不需要补偿相机运动，或者是前景点，则绘制
                    if not compensate_for_camera_motion or (
                        compensate_for_camera_motion and segm_mask[i] > 0
                    ):
                        img = draw_circle(
                            img,
                            coord=coord,
                            radius=int(self.linewidth * 2),  # 点的半径是线宽的2倍
                            color=vector_colors[t, i].astype(int),
                            visible=visibile,  # 可见点绘制实心圆，不可见点绘制空心圆
                            color_alpha=color_alpha,
                        )
            res_video[t] = np.array(img)

        # 构建最终的RGB序列
        if self.show_first_frame > 0:
            # 在视频开始时重复显示第一帧
            res_video = [res_video[0]] * self.show_first_frame + res_video[1:]
        # 转换回torch张量格式 (1, T, C, H, W)
        return torch.from_numpy(np.stack(res_video)).permute(0, 3, 1, 2)[None].byte()

    def _draw_pred_tracks(
        self,
        rgb: np.ndarray,  # H x W x 3
        tracks: np.ndarray,  # T x N x 2
        vector_colors: np.ndarray,
        alpha: float = 0.5,
    ):
        """
        绘制预测轨迹线

        Args:
            rgb: 当前帧图像 (H, W, 3)
            tracks: 轨迹坐标 (T, N, 2)，T为时间窗口长度
            vector_colors: 轨迹颜色 (T, N, 3)
            alpha: 透明度参数(未使用，保留用于兼容性)

        Returns:
            np.ndarray: 绘制后的图像
        """
        T, N, _ = tracks.shape
        rgb = Image.fromarray(np.uint8(rgb))
        # 遍历时间窗口，连接相邻帧的点
        for s in range(T - 1):
            vector_color = vector_colors[s]
            original = rgb.copy()
            # alpha随时间增加，使较早的轨迹更透明(淡出效果)
            alpha = (s / T) ** 2
            for i in range(N):
                # 获取相邻两帧的坐标
                coord_y = (int(tracks[s, i, 0]), int(tracks[s, i, 1]))
                coord_x = (int(tracks[s + 1, i, 0]), int(tracks[s + 1, i, 1]))
                # 只绘制非零坐标的线
                if coord_y[0] != 0 and coord_y[1] != 0:
                    rgb = draw_line(
                        rgb,
                        coord_y,
                        coord_x,
                        vector_color[i].astype(int),
                        self.linewidth,
                    )
            # 如果设置了轨迹保留长度，应用淡出效果
            if self.tracks_leave_trace > 0:
                rgb = Image.fromarray(
                    np.uint8(
                        add_weighted(
                            np.array(rgb), alpha, np.array(original), 1 - alpha, 0
                        )
                    )
                )
        rgb = np.array(rgb)
        return rgb

    def _draw_gt_tracks(
        self,
        rgb: np.ndarray,  # H x W x 3,
        gt_tracks: np.ndarray,  # T x 2
    ):
        """
        绘制真实轨迹(ground truth)，用红色十字标记

        Args:
            rgb: 当前帧图像 (H, W, 3)
            gt_tracks: 真实轨迹坐标 (T, N, 2)

        Returns:
            np.ndarray: 绘制后的图像
        """
        T, N, _ = gt_tracks.shape
        color = np.array((211, 0, 0))  # 红色
        rgb = Image.fromarray(np.uint8(rgb))
        for t in range(T):
            for i in range(N):
                gt_tracks = gt_tracks[t][i]
                # 绘制红色十字标记
                if gt_tracks[0] > 0 and gt_tracks[1] > 0:
                    length = self.linewidth * 3  # 十字的长度
                    # 绘制第一条对角线 (\)
                    coord_y = (int(gt_tracks[0]) + length, int(gt_tracks[1]) + length)
                    coord_x = (int(gt_tracks[0]) - length, int(gt_tracks[1]) - length)
                    rgb = draw_line(
                        rgb,
                        coord_y,
                        coord_x,
                        color,
                        self.linewidth,
                    )
                    # 绘制第二条对角线 (/)
                    coord_y = (int(gt_tracks[0]) - length, int(gt_tracks[1]) + length)
                    coord_x = (int(gt_tracks[0]) + length, int(gt_tracks[1]) - length)
                    rgb = draw_line(
                        rgb,
                        coord_y,
                        coord_x,
                        color,
                        self.linewidth,
                    )
        rgb = np.array(rgb)
        return rgb
