
import os
import traceback

import torch

from PySide6.QtCore import QThread, Signal, Qt, QPointF
from PySide6.QtGui import QPixmap, QPainter, QPen, QColor, QFont
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFrame,
    QLabel,
    QPushButton,
    QFileDialog,
    QProgressBar,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
)

SCENE_CONFIG = [
    ("street", "街道", "client_0"),
    ("park", "公园", "client_1"),
    ("zebra_crossing", "斑马线", "client_2"),
    ("road", "道路", "client_3"),
]

BATCH_SIZE = 8
MASK_RATIO = 0.5
RANDOM_SEED = 2026


# ==========================================================
# 1. 四客户端联合推理后台线程
# ==========================================================

class FederatedInferenceWorker(QThread):

    progress_changed = Signal(int)
    status_changed = Signal(str)
    inference_succeeded = Signal(object)
    inference_failed = Signal(str)

    def __init__(self, video_path):
        super().__init__()
        self.video_path = video_path

    def run(self):
        try:
            self.status_changed.emit("正在加载四个联邦客户端模型……")
            self.progress_changed.emit(3)

            from federated.model_loader import load_federated_models
            from federated.video_preprocessor import VideoPreprocessor

            # 自动选择 CUDA 或 CPU
            clients, metadata = load_federated_models()

            device = torch.device(metadata["device"])

            self.status_changed.emit(
                f"四个客户端模型加载完成，当前设备：{device}"
            )
            self.progress_changed.emit(10)

            # 检查客户端映射
            for scene_key, scene_name, client_id in SCENE_CONFIG:
                if client_id not in clients:
                    raise RuntimeError(
                        f"模型加载结果中缺少客户端：{client_id}"
                    )

            # 初始化预处理器
            preprocessor = VideoPreprocessor(
                input_size=metadata["input_size"]
            )

            batches = preprocessor.iter_batches(
                self.video_path,
                batch_size=BATCH_SIZE,
            )

            # 每个场景保存一条完整视频的异常分数序列
            scene_scores = {
                scene_key: []
                for scene_key, _, _ in SCENE_CONFIG
            }

            total_frames = 0
            batch_count = 0

            try:
                with torch.inference_mode():

                    for samples, gradients, targets in batches:

                        batch_count += 1

                        samples = samples.to(
                            device=device,
                            dtype=torch.float32,
                        )

                        gradients = gradients.to(
                            device=device,
                            dtype=torch.float32,
                        )

                        targets = targets.to(
                            device=device,
                            dtype=torch.float32,
                        )

                        current_batch_size = int(samples.shape[0])

                        # 同一个视频批次依次输入四个客户端
                        for scene_key, scene_name, client_id in SCENE_CONFIG:

                            client = clients[client_id]

                            client.model.eval()
                            client.scene_encoder.eval()

                            # 每个客户端使用相同随机种子，
                            # 尽量保证随机掩码条件一致
                            seed = RANDOM_SEED + batch_count

                            torch.manual_seed(seed)

                            if device.type == "cuda":
                                torch.cuda.manual_seed_all(seed)

                            scene_embed = client.scene_encoder(samples)

                            result = client.model(
                                samples,
                                targets=targets,
                                grad_mask=gradients.clone(),
                                mask_ratio=MASK_RATIO,
                                scene_embed=scene_embed,
                            )

                            if not isinstance(result, (tuple, list)):
                                raise RuntimeError(
                                    f"{client_id} 返回了非预期的模型结果"
                                )

                            if len(result) != 4:
                                raise RuntimeError(
                                    f"{client_id} 预期返回4个结果，"
                                    f"实际返回{len(result)}个"
                                )

                            loss, prediction, mask, scores = result

                            if not torch.isfinite(scores).all().item():
                                raise RuntimeError(
                                    f"{scene_name} 的异常分数出现 NaN 或 Inf"
                                )

                            # 与现有 video_inference.py 一致：
                            # 将模型输出展平为逐帧异常分数
                            batch_scores = (
                                scores.detach()
                                .cpu()
                                .reshape(-1)
                                .tolist()
                            )

                            if len(batch_scores) != current_batch_size:
                                raise RuntimeError(
                                    f"{client_id} 输出分数数量与当前批次帧数不一致："
                                    f"{len(batch_scores)} != {current_batch_size}"
                                )

                            scene_scores[scene_key].extend(
                                float(value) for value in batch_scores
                            )

                        total_frames += current_batch_size

                        # 使用视频容器报告的帧数估算进度
                        reported_frames = int(
                            preprocessor.metadata.get(
                                "reported_frame_count", 0
                            )
                        )

                        if reported_frames > 0:
                            ratio = min(
                                total_frames / reported_frames,
                                1.0,
                            )
                            progress = 10 + int(ratio * 85)
                        else:
                            # 无法获得总帧数时，进度保持在处理中区间
                            progress = min(
                                10 + batch_count,
                                90,
                            )

                        self.progress_changed.emit(progress)

                        self.status_changed.emit(
                            f"正在执行四客户端推理："
                            f"已处理 {total_frames} 帧"
                        )

            finally:
                batches.close()

            if total_frames == 0:
                raise RuntimeError("视频没有产生有效的推理帧。")

            # 计算每个场景的平均原始异常分数
            summary = {}

            for scene_key, scene_name, client_id in SCENE_CONFIG:

                values = scene_scores[scene_key]

                if len(values) != total_frames:
                    raise RuntimeError(
                        f"{scene_name} 分数数量不正确："
                        f"{len(values)} != {total_frames}"
                    )

                mean_score = sum(values) / len(values)

                summary[scene_key] = {
                    "scene_name": scene_name,
                    "client_id": client_id,
                    "scores": values,
                    "mean_score": mean_score,
                    "frame_count": len(values),
                }

            output = {
                "video_path": self.video_path,
                "device": str(device),
                "total_frames": total_frames,
                "batch_count": batch_count,
                "summary": summary,
            }

            self.progress_changed.emit(100)
            self.status_changed.emit("四个场景的异常检测已完成。")
            self.inference_succeeded.emit(output)

        except Exception:
            self.inference_failed.emit(traceback.format_exc())


# ==========================================================
# 2. 四场景异常分数曲线绘制组件
# ==========================================================

class MultiSceneCurveWidget(QWidget):

    COLORS = [
        QColor("#3182CE"),
        QColor("#38A169"),
        QColor("#D69E2E"),
        QColor("#805AD5"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)

        self.scene_scores = {}

        self.setMinimumHeight(430)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

    def set_scores(self, scene_scores):
        self.scene_scores = scene_scores
        self.update()

    def clear(self):
        self.scene_scores = {}
        self.update()

    def paintEvent(self, event):

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        painter.fillRect(
            self.rect(),
            QColor("#F8F9FB"),
        )

        if not self.scene_scores:

            painter.setPen(QColor("#929EAA"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "等待四个场景的异常分数曲线",
            )

            painter.end()
            return

        margin = 22
        gap = 18

        plot_width = (
            self.width() - margin * 2 - gap
        ) / 2

        plot_height = (
            self.height() - margin * 2 - gap
        ) / 2

        for index, (scene_key, scene_name, client_id) in enumerate(
            SCENE_CONFIG
        ):

            values = self.scene_scores.get(scene_key, [])

            row = index // 2
            col = index % 2

            x = margin + col * (plot_width + gap)
            y = margin + row * (plot_height + gap)

            self._draw_single_plot(
                painter,
                x,
                y,
                plot_width,
                plot_height,
                scene_name,
                values,
                self.COLORS[index],
            )

        painter.end()

    def _draw_single_plot(
        self,
        painter,
        x,
        y,
        width,
        height,
        title,
        values,
        color,
    ):

        rect = self.rect().__class__(
            int(x),
            int(y),
            int(width),
            int(height),
        )

        painter.setPen(QPen(QColor("#E1E6EC"), 1))
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawRoundedRect(rect, 7, 7)

        painter.setPen(QColor("#344256"))
        painter.setFont(QFont("Microsoft YaHei", 10, QFont.Weight.Bold))

        painter.drawText(
            int(x + 14),
            int(y + 24),
            f"{title} 异常分数",
        )

        if not values:
            painter.setPen(QColor("#929EAA"))
            painter.drawText(
                rect,
                Qt.AlignmentFlag.AlignCenter,
                "暂无数据",
            )
            return

        left = x + 45
        right = x + width - 16
        top = y + 42
        bottom = y + height - 30

        min_value = min(values)
        max_value = max(values)

        value_range = max_value - min_value

        if value_range == 0:
            value_range = max(abs(max_value) * 0.1, 1e-6)

        # 坐标轴
        painter.setPen(QPen(QColor("#D8DEE6"), 1))

        for i in range(4):

            grid_y = top + (bottom - top) * i / 3

            painter.drawLine(
                QPointF(left, grid_y),
                QPointF(right, grid_y),
            )

        painter.drawLine(
            QPointF(left, top),
            QPointF(left, bottom),
        )

        painter.drawLine(
            QPointF(left, bottom),
            QPointF(right, bottom),
        )

        # Y轴数值
        painter.setFont(QFont("Arial", 8))
        painter.setPen(QColor("#84909D"))

        painter.drawText(
            int(x + 4),
            int(top + 4),
            f"{max_value:.3g}",
        )

        painter.drawText(
            int(x + 4),
            int(bottom),
            f"{min_value:.3g}",
        )

        # 曲线
        points = []

        count = len(values)

        for i, value in enumerate(values):

            if count == 1:
                ratio = 0.5
            else:
                ratio = i / (count - 1)

            px = left + ratio * (right - left)

            py = bottom - (
                (value - min_value) / value_range
            ) * (bottom - top)

            points.append(QPointF(px, py))

        painter.setPen(
            QPen(
                color,
                1.6,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )

        for i in range(1, len(points)):
            painter.drawLine(points[i - 1], points[i])

        # 横轴标签
        painter.setPen(QColor("#84909D"))

        painter.drawText(
            int(left),
            int(y + height - 8),
            "第 1 帧",
        )

        painter.drawText(
            int(right - 55),
            int(y + height - 8),
            f"第 {count} 帧",
        )


# ==========================================================
# 3. 联邦学习 VAD 独立页面
# ==========================================================

class FederatedPage(QWidget):

    def __init__(self):
        super().__init__()

        self.selected_video_path = None
        self.worker = None
        self.curve_widget = None

        self.score_labels = {}
        self.frame_labels = {}

        self.init_ui()

    def get_project_root(self):

        return os.path.dirname(
            os.path.dirname(
                os.path.abspath(__file__)
            )
        )

    def init_ui(self):

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()

        main = QVBoxLayout(content)
        main.setContentsMargins(22, 18, 22, 20)
        main.setSpacing(13)

        # 页面标题
        title = QLabel("联邦学习视频异常检测")

        title.setObjectName("pageTitle")

        description = QLabel(
            "将同一段视频输入四个个性化客户端模型，"
            "分别计算不同场景下的异常分数。"
        )

        description.setObjectName("pageDescription")

        main.addWidget(title)
        main.addWidget(description)

        # ==================================================
        # 视频上传区域（放在场景图片上方）
        # ==================================================

        upload_card = QFrame()
        upload_card.setObjectName("card")

        upload_layout = QHBoxLayout(upload_card)
        upload_layout.setContentsMargins(15, 10, 15, 10)

        self.video_label = QLabel("尚未选择视频")
        self.video_label.setObjectName("videoPathLabel")
        self.video_label.setWordWrap(True)

        self.select_button = QPushButton("选择视频并开始检测")
        self.select_button.setObjectName("primaryButton")
        self.select_button.setFixedSize(175, 38)
        self.select_button.clicked.connect(self.select_video)

        upload_layout.addWidget(self.video_label, 1)
        upload_layout.addWidget(self.select_button)

        main.addWidget(upload_card)


        # ==================================================
        # 场景图片（放在视频上传区域下方）
        # ==================================================

        image_card = QFrame()
        image_card.setObjectName("card")

        image_layout = QVBoxLayout(image_card)
        image_layout.setContentsMargins(15, 10, 15, 10)

        image_title = QLabel("联邦学习场景示意图")
        image_title.setObjectName("sectionTitle")

        image_layout.addWidget(image_title)

        self.scene_image_label = QLabel()
        self.scene_image_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self.scene_image_label.setMinimumHeight(240)
        self.scene_image_label.setMaximumHeight(280)

        image_path = os.path.join(
            self.get_project_root(),
            "federated",
            "picture.png",
        )

        pixmap = QPixmap(image_path)

        if not pixmap.isNull():
            self.scene_image_label.setPixmap(
                pixmap.scaled(
                    1000,
                    260,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        else:
            self.scene_image_label.setText(
                f"未找到场景图片：{image_path}"
            )
            self.scene_image_label.setStyleSheet(
                "color:#929EAA;"
            )

        image_layout.addWidget(self.scene_image_label)

        main.addWidget(image_card)

        # 进度区域
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(12)
        self.progress_bar.hide()

        self.status_label = QLabel("等待上传视频")
        self.status_label.setObjectName("statusText")

        main.addWidget(self.progress_bar)
        main.addWidget(self.status_label)

        # 四场景分数卡片
        score_title = QLabel("四个场景的异常分数")
        score_title.setObjectName("sectionTitle")

        main.addWidget(score_title)

        score_grid = QGridLayout()
        score_grid.setSpacing(12)

        for index, (scene_key, scene_name, client_id) in enumerate(
            SCENE_CONFIG
        ):

            card = QFrame()
            card.setObjectName("card")

            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(13, 12, 13, 12)
            card_layout.setSpacing(6)

            name_label = QLabel(scene_name)
            name_label.setStyleSheet(
                "font-size:15px;"
                "font-weight:bold;"
                "color:#344256;"
            )

            score_label = QLabel("—")
            score_label.setStyleSheet(
                "font-size:24px;"
                "font-weight:bold;"
                "color:#27864C;"
            )

            client_label = QLabel(client_id)
            client_label.setStyleSheet(
                "font-size:11px;"
                "color:#84909D;"
            )

            frame_label = QLabel("等待检测")
            frame_label.setStyleSheet(
                "font-size:11px;"
                "color:#84909D;"
            )

            card_layout.addWidget(name_label)
            card_layout.addWidget(score_label)
            card_layout.addWidget(client_label)
            card_layout.addWidget(frame_label)

            score_grid.addWidget(
                card,
                0,
                index,
            )

            self.score_labels[scene_key] = score_label
            self.frame_labels[scene_key] = frame_label

        main.addLayout(score_grid)

        # 曲线区域
        chart_card = QFrame()
        chart_card.setObjectName("card")

        chart_layout = QVBoxLayout(chart_card)
        chart_layout.setContentsMargins(14, 12, 14, 12)

        chart_title = QLabel("四个场景的逐帧异常分数曲线")
        chart_title.setObjectName("sectionTitle")

        chart_layout.addWidget(chart_title)

        self.curve_widget = MultiSceneCurveWidget()
        chart_layout.addWidget(self.curve_widget)

        main.addWidget(chart_card)

        main.addStretch()

        scroll.setWidget(content)
        outer_layout.addWidget(scroll)

    # ======================================================
    # 4. 上传视频
    # ======================================================

    def select_video(self):

        if self.worker is not None and self.worker.isRunning():
            return

        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择用于联邦学习异常检测的视频",
            "",
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.m4v);;所有文件 (*.*)",
        )

        if not path:
            return

        self.selected_video_path = os.path.abspath(path)

        self.video_label.setText(
            os.path.basename(path)
        )

        self.clear_results()

        self.select_button.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_bar.show()

        self.status_label.setText(
            "正在启动四客户端推理……"
        )

        self.worker = FederatedInferenceWorker(
            self.selected_video_path
        )

        self.worker.progress_changed.connect(
            self.progress_bar.setValue
        )

        self.worker.status_changed.connect(
            self.status_label.setText
        )

        self.worker.inference_succeeded.connect(
            self.on_inference_succeeded
        )

        self.worker.inference_failed.connect(
            self.on_inference_failed
        )

        self.worker.start()

    # ======================================================
    # 5. 清空旧结果
    # ======================================================

    def clear_results(self):

        for scene_key, _, _ in SCENE_CONFIG:

            self.score_labels[scene_key].setText("—")
            self.frame_labels[scene_key].setText("等待检测")

        self.curve_widget.clear()

    # ======================================================
    # 6. 推理成功
    # ======================================================

    def on_inference_succeeded(self, result):

        summary = result["summary"]

        curve_data = {}

        for scene_key, scene_name, client_id in SCENE_CONFIG:

            scene_result = summary[scene_key]

            mean_score = scene_result["mean_score"]
            frame_count = scene_result["frame_count"]

            self.score_labels[scene_key].setText(
                f"{mean_score:.6f}"
            )

            self.frame_labels[scene_key].setText(
                f"逐帧分数：{frame_count} 帧"
            )

            curve_data[scene_key] = scene_result["scores"]

        self.curve_widget.set_scores(curve_data)

        self.progress_bar.setValue(100)
        self.progress_bar.hide()

        self.select_button.setEnabled(True)

        self.status_label.setText(
            f"检测完成 | 设备：{result['device']} | "
            f"总帧数：{result['total_frames']} | "
            f"批次数：{result['batch_count']}"
        )

    # ======================================================
    # 7. 推理失败
    # ======================================================

    def on_inference_failed(self, error_message):

        self.progress_bar.hide()
        self.select_button.setEnabled(True)

        self.status_label.setText(
            "联邦学习异常检测失败，请检查错误信息。"
        )

        QMessageBox.critical(
            self,
            "联邦学习推理失败",
            "四客户端推理执行失败：\n\n"
            + error_message[-5000:],
        )

    # ======================================================
    # 8. 窗口关闭保护
    # ======================================================

    def closeEvent(self, event):

        if self.worker is not None and self.worker.isRunning():

            QMessageBox.information(
                self,
                "正在执行推理",
                "四客户端推理尚未完成，请等待任务结束。",
            )

            event.ignore()
            return

        event.accept()
