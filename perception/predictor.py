# CARLA NOA 行为预测集成模块
# 在 radar_fusion 输出和 planner 调用之间插入
# 对每个跟踪目标预测意图 (keep_lane / decelerate / accelerate / lc_left / lc_right)

import math
import numpy as np
import torch
import os
import time
import json
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)

# 模型路径 (相对于 carla_noa 根目录)
_DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    'weights', 'behavior_mlp.pt')
_DEFAULT_STATS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    'weights', 'behavior_stats.json')

LABEL_NAMES = ['keep_lane', 'decelerate', 'accelerate', 'lc_left', 'lc_right']
N_CLASSES = 5
HISTORY_LEN = 20       # 滑动窗口帧数 (2s @ 10Hz, 或 1s @ 20Hz)
MIN_HISTORY = 5        # 最少需要多少帧才开始预测


class BehaviorPredictor:
    """
    行为预测器

    用法:
        predictor = BehaviorPredictor(config)

        # 每帧调用
        predictor.update(fused_detections, ego_state, carla_map, ego_transform)

        # 之后 fused_detections 中每个目标会多出两个字段:
        #   predicted_intent: str, 概率最高的意图
        #   predicted_intent_probs: dict, 5 类概率
    """

    def __init__(self, config=None):
        config = config or {}
        model_path = config.get('model_path', _DEFAULT_MODEL_PATH)
        stats_path = config.get('stats_path', _DEFAULT_STATS_PATH)
        
        # Ensure paths are absolute so it works regardless of CWD
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if not os.path.isabs(model_path):
            model_path = os.path.join(base_dir, model_path)
        if not os.path.isabs(stats_path):
            stats_path = os.path.join(base_dir, stats_path)
        self.device = torch.device(config.get('device', 'cpu'))
        self.enabled = config.get('enabled', True)
        self.min_confidence = config.get('min_confidence', 0.6)

        # 加载模型
        self.model = None
        if self.enabled and os.path.exists(model_path):
            # 延迟导入, 避免无 torch 环境崩溃
            from model.train import BehaviorMLP
            self.model = BehaviorMLP(input_dim=45, n_classes=N_CLASSES).to(self.device)
            state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            logger.info(f'BehaviorPredictor: loaded model from {model_path}')
        else:
            logger.warning(f'BehaviorPredictor: model not found at {model_path}, disabled')
            self.enabled = False

        # 加载统计信息
        self.feature_names = []
        if os.path.exists(stats_path):
            with open(stats_path, 'r') as f:
                stats = json.load(f)
            self.feature_names = stats.get('feature_names', [])

        # 每个 track_id 的历史缓冲区
        self._history = defaultdict(list)  # id -> list of (frame_features)
        self._last_cleanup = 0

    def update(self, fused_detections, ego_state, carla_map=None, ego_transform=None):
        """
        对 fused_detections 中的每个目标进行行为预测

        参数:
            fused_detections: list[dict], radar_fusion 输出
            ego_state: dict, 自车状态 {speed, v_x, v_y, yaw, x, y}
            carla_map: CARLA map 对象 (可选, 用于车道信息)
            ego_transform: CARLA Transform (可选)
        """
        if not self.enabled or self.model is None:
            return

        now = time.time()
        # 每 30 秒清理一次不活跃的 track
        if now - self._last_cleanup > 30:
            self._cleanup_stale_tracks()
            self._last_cleanup = now

        ego_speed = ego_state.get('speed', 0.0)
        ego_x = ego_state.get('x', 0.0)
        ego_y = ego_state.get('y', 0.0)

        for det in fused_detections:
            track_id = det.get('id', -1)
            if track_id < 0:
                continue

            # 提取当前帧特征
            feat = self._extract_frame_features(det, ego_state, carla_map)
            if feat is None:
                det['predicted_intent'] = 'unknown'
                det['predicted_intent_probs'] = {}
                continue

            # 加入历史缓冲
            hist = self._history[track_id]
            hist.append(feat)
            # 限制历史长度
            if len(hist) > HISTORY_LEN * 2:
                self._history[track_id] = hist[-HISTORY_LEN:]
                hist = self._history[track_id]

            # 历史不足, 不预测
            if len(hist) < MIN_HISTORY:
                det['predicted_intent'] = 'unknown'
                det['predicted_intent_probs'] = {}
                continue

            # 构建 45 维特征向量
            feature_vec = self._build_feature_vector(hist, det, ego_speed)

            # 推理
            with torch.no_grad():
                x = torch.FloatTensor(feature_vec).unsqueeze(0).to(self.device)
                logits = self.model(x)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

            # 写入检测结果
            pred_class = int(np.argmax(probs))
            pred_prob = float(probs[pred_class])

            if pred_prob >= self.min_confidence:
                det['predicted_intent'] = LABEL_NAMES[pred_class]
            else:
                det['predicted_intent'] = 'uncertain'

            det['predicted_intent_probs'] = {
                LABEL_NAMES[i]: float(probs[i]) for i in range(N_CLASSES)
            }

    def _extract_frame_features(self, det, ego_state, carla_map):
        """
        从单个检测提取 10 个原始特征
        返回: numpy array (10,) 或 None
        """
        try:
            # 基础信息
            dx = det.get('x', 0.0) - ego_state.get('x', 0.0)
            dy = det.get('y', 0.0) - ego_state.get('y', 0.0)
            dist = det.get('distance', 0.0)
            vx = det.get('vx', 0.0)
            vy = det.get('vy', 0.0)
            ego_speed = ego_state.get('speed', 0.0)
            ego_yaw = ego_state.get('yaw', 0.0)
            speed = float(math.sqrt((ego_speed * math.cos(ego_yaw) + vx)**2 +
                                    (ego_speed * math.sin(ego_yaw) + vy)**2))

            # 横向偏移 (简化: 用 Cartesian 偏移近似)
            cos_y = math.cos(ego_yaw)
            sin_y = math.sin(ego_yaw)
            # 旋转到 ego 坐标系
            lat = -dx * sin_y + dy * cos_y  # 横向偏移 (左正)
            lon = dx * cos_y + dy * sin_y   # 纵向偏移

            # 纵向速度 (沿 ego 方向)
            ego_vx = ego_speed * math.cos(ego_yaw)
            ego_vy = ego_speed * math.sin(ego_yaw)
            abs_vx = ego_vx + vx
            abs_vy = ego_vy + vy
            # 纵向分量
            forward_x = math.cos(ego_yaw)
            forward_y = math.sin(ego_yaw)
            v_lon = abs_vx * forward_x + abs_vy * forward_y
            # 横向分量
            v_lat = -abs_vx * forward_y + abs_vy * forward_x

            # 10 个原始特征 (对齐 NGSIM 训练时的顺序)
            features = np.array([
                lat,            # 0: lat_offset (横向偏移)
                0.0,            # 1: lc_progress (占位)
                v_lon,          # 2: vel (纵向速度)
                0.0,            # 3: acc (需要帧间差分, 后面填)
                v_lat,          # 4: lat_vel (横向速度)
                dist,           # 5: gap_lead (距离, 作为 gap 近似)
                dist / max(speed, 0.5),  # 6: thw 近似
                speed - ego_state.get('speed', 0.0),  # 7: rel_vel 近似
                0.0,            # 8: lat_acc (需要帧间差分)
                0.5,            # 9: lane_pos (归一化车道位置, 默认中间)
            ], dtype=np.float32)

            return features

        except Exception as e:
            logger.debug(f'Feature extraction failed: {e}')
            return None

    def _build_feature_vector(self, history, current_det, ego_speed):
        """
        从历史序列构建 45 维特征向量
        history: list of (10,) arrays
        current_det: 当前检测 dict
        返回: numpy array (45,)
        """
        hist = np.array(history[-HISTORY_LEN:])  # (T, 10)
        T = len(hist)

        # 用帧间差分填充 acc 和 lat_acc
        if T >= 2:
            # acc = 纵向速度差分
            dt = 0.05  # CARLA 20Hz
            hist[-T+1:, 3] = np.diff(hist[:, 2]) / dt
            # lat_acc = 横向速度差分
            hist[-T+1:, 8] = np.diff(hist[:, 4]) / dt

        # 40 维滑动窗口统计
        stats = np.zeros(40, dtype=np.float32)
        for f in range(10):
            col = hist[:, f]
            stats[f*4 + 0] = np.mean(col)
            stats[f*4 + 1] = np.std(col) if T > 1 else 0.0
            # slope: (末 - 首) / T
            stats[f*4 + 2] = (col[-1] - col[0]) / max(T, 1)
            # delta: 末 - 首
            stats[f*4 + 3] = col[-1] - col[0]

        # 5 维上下文
        dist = current_det.get('distance', 999.0)
        vx = current_det.get('vx', 0.0)
        vy = current_det.get('vy', 0.0)
        speed = float(math.sqrt(vx**2 + vy**2)) if (vx or vy) else 0.0

        context = np.array([
            speed,          # ctx_speed
            dist,           # ctx_gap
            dist / max(speed, 0.5),  # ctx_thw
            0.5,            # ctx_lane (默认)
            1.0,            # ctx_has_lead (假设有前车)
        ], dtype=np.float32)

        # 合并: 40 + 5 = 45
        vec = np.concatenate([stats, context])
        vec = np.nan_to_num(vec, nan=0.0, posinf=100.0, neginf=-100.0)
        return vec

    def _cleanup_stale_tracks(self):
        """清理长时间未更新的 track"""
        current_ids = set()
        # 简单策略: 保留最近的 MAX_TRACKS 个 track
        MAX_TRACKS = 100
        if len(self._history) > MAX_TRACKS:
            # 按 track_id 排序, 保留最大的 (最近创建的)
            sorted_ids = sorted(self._history.keys())
            to_remove = sorted_ids[:len(sorted_ids) - MAX_TRACKS]
            for tid in to_remove:
                del self._history[tid]

    def get_prediction_summary(self, fused_detections):
        """获取当前帧所有预测的摘要 (用于 HUD 显示)"""
        summary = []
        for det in fused_detections:
            intent = det.get('predicted_intent', 'unknown')
            if intent != 'unknown':
                probs = det.get('predicted_intent_probs', {})
                dist = det.get('distance', 0)
                summary.append({
                    'id': det.get('id', -1),
                    'intent': intent,
                    'confidence': max(probs.values()) if probs else 0,
                    'distance': dist,
                })
        return summary
