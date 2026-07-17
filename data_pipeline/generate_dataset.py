# Step 2: 特征提取 + 标签生成
# 优化版: pandas rolling + numpy 向量化, 避免逐帧 Python 循环

import numpy as np
import pandas as pd
import os
import time

INPUT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(INPUT_DIR, 'ngsim_trajectories.csv')
OUTPUT_FILE = os.path.join(INPUT_DIR, 'dataset.csv')

WINDOW_S = 2.0
HORIZON_S = 5.0
STRIDE = 5
FS = 10.0
WINDOW = int(WINDOW_S * FS)    # 20
HORIZON = int(HORIZON_S * FS)  # 50
SPEED_THR = 1.5  # m/s (降低阈值, 捕获更多减速/加速样本)


def compute_lead_and_features(df):
    """向量化计算前车信息 + 全部特征 + 标签"""

    # ── 前车信息 ──
    print('    前车信息 ...')
    df = df.sort_values(['location', 'frame_id', 'lane_id', 'y_m'])
    grp = ['location', 'frame_id', 'lane_id']
    df['lead_dist'] = (df.groupby(grp)['y_m'].shift(-1) - df['y_m']).fillna(999.0)
    df['lead_vy'] = df.groupby(grp)['vy_ms'].shift(-1).fillna(df['vy_ms'])
    df['lead_rel_vel'] = df['vy_ms'] - df['lead_vy']
    df['has_lead'] = (df['lead_dist'] < 500.0).astype(np.float32)
    df['thw'] = np.where(
        df['lead_dist'] < 500.0,
        df['lead_dist'] / df['speed_ms'].clip(lower=0.5),
        999.0
    )

    # ── 车道中心 (全局中位数) ──
    lane_centers = df.groupby('lane_id')['x_m'].median().to_dict()
    lc_map = pd.Series(lane_centers)
    df['lat_offset'] = df['x_m'] - df['lane_id'].map(lc_map).fillna(df['x_m'])
    df['lane_pos'] = df['lane_id'] / 7.0

    # ── 10 个原始特征列 ──
    raw_cols = [
        'lat_offset',    # 0: 横向偏移
        'lat_offset',    # 1: lane_change_progress (占位, 后面覆盖)
        'vy_ms',         # 2: 纵向速度
        'ay_ms2',        # 3: 纵向加速度
        'lat_vel_ms',    # 4: 横向速度
        'lead_dist',     # 5: 前车距离
        'thw',           # 6: 时间间距
        'lead_rel_vel',  # 7: 相对速度
        'lat_acc_ms2',   # 8: 横向加速度
        'lane_pos',      # 9: 车道位置
    ]

    # ── 滑动窗口统计 (per vehicle, 用 pandas rolling) ──
    print('    滑动窗口统计 ...')
    stat_dfs = []
    vehicles = df.groupby(['location', 'vehicle_id'])
    n_veh = len(vehicles)

    for idx, ((loc, vid), g) in enumerate(vehicles):
        g = g.sort_values('frame_id')
        n = len(g)
        if n < 60:
            continue

        # 构建该车的原始特征 DataFrame
        raw_df = pd.DataFrame(index=g.index)
        raw_df['f0'] = g['lat_offset'].values
        raw_df['f1'] = 0.0  # lane_change_progress, 后面单独处理
        raw_df['f2'] = g['vy_ms'].values
        raw_df['f3'] = g['ay_ms2'].values
        raw_df['f4'] = g['lat_vel_ms'].values
        raw_df['f5'] = g['lead_dist'].values
        raw_df['f6'] = g['thw'].values
        raw_df['f7'] = g['lead_rel_vel'].values
        raw_df['f8'] = g['lat_acc_ms2'].values
        raw_df['f9'] = g['lane_pos'].values

        # 用 pandas rolling 计算 mean 和 std (极快)
        roll = raw_df.rolling(window=WINDOW, min_periods=3)
        r_mean = roll.mean()
        r_std = roll.std().fillna(0)

        # delta = current - value WINDOW frames ago
        r_delta = raw_df - raw_df.shift(WINDOW - 1)
        r_delta = r_delta.fillna(0)

        # slope 近似: delta / window_length
        r_slope = r_delta / WINDOW

        # 合并 4 个统计量
        stats = pd.DataFrame(index=g.index)
        for fi in range(10):
            col = f'f{fi}'
            stats[f's{fi}_mean'] = r_mean[col]
            stats[f's{fi}_std'] = r_std[col]
            stats[f's{fi}_slope'] = r_slope[col]
            stats[f's{fi}_delta'] = r_delta[col]

        # 上下文特征
        stats['ctx_speed'] = g['speed_ms'].values
        stats['ctx_gap'] = g['lead_dist'].values
        stats['ctx_thw'] = g['thw'].values
        stats['ctx_lane'] = g['lane_pos'].values
        stats['ctx_has_lead'] = g['has_lead'].values

        # 标签: 基于未来 3 秒行为 (向量化)
        speed_arr = g['speed_ms'].values
        lane_arr = g['lane_id'].values

        future_speed = np.full(n, np.nan)
        future_lane = np.full(n, np.nan)
        # shift(-HORIZON): 取未来第 HORIZON 帧的值
        fp = g['speed_ms'].values
        fl = g['lane_id'].values
        if n > HORIZON:
            future_speed[:n-HORIZON] = fp[HORIZON:]
            future_lane[:n-HORIZON] = fl[HORIZON:]

        # 向量化标签生成
        label = np.full(n, -1, dtype=np.int32)
        mask = ~np.isnan(future_speed)
        cl = lane_arr[mask]
        f_l = future_lane[mask]
        sc = future_speed[mask] - speed_arr[mask]

        lbl = np.where(f_l < cl, 3,
              np.where(f_l > cl, 4,
              np.where(sc < -SPEED_THR, 1,
              np.where(sc > SPEED_THR, 2, 0))))
        label[mask] = lbl

        stats['label'] = label

        # 采样
        stats = stats.iloc[::STRIDE]
        stats = stats[stats['label'] >= 0]
        stat_dfs.append(stats)

        if (idx + 1) % 500 == 0:
            print(f'      {idx+1}/{n_veh} 辆车, 累计 {sum(len(d) for d in stat_dfs):,} 样本')

    return pd.concat(stat_dfs, ignore_index=True)


def main():
    t0 = time.time()

    print('  加载轨迹数据 ...')
    df = pd.read_csv(INPUT_FILE)
    print(f'  总行数: {len(df):,}')

    print('  提取特征 + 生成标签 ...')
    result = compute_lead_and_features(df)

    # 构建列名
    raw_names = [
        'lat_offset', 'lc_progress', 'vel', 'acc',
        'lat_vel', 'gap_lead', 'thw', 'rel_vel',
        'lat_acc', 'lane_pos'
    ]
    stat_names = ['mean', 'std', 'slope', 'delta']
    feat_cols = []
    for rn in raw_names:
        for sn in stat_names:
            feat_cols.append(f'{rn}_{sn}')
    feat_cols.extend(['ctx_speed', 'ctx_gap', 'ctx_thw', 'ctx_lane', 'ctx_has_lead'])
    feat_cols.append('label')

    result.columns = feat_cols
    result.to_csv(OUTPUT_FILE, index=False)
    elapsed = time.time() - t0

    print(f'\n  输出: {OUTPUT_FILE}')
    print(f'  总样本: {len(result):,}')
    print(f'  特征维度: {len(feat_cols) - 1}')
    print(f'  耗时: {elapsed:.1f}s')

    label_names = {0: 'keep_lane', 1: 'decelerate', 2: 'accelerate',
                   3: 'lc_left', 4: 'lc_right'}
    print(f'\n  标签分布:')
    for lbl, cnt in result['label'].value_counts().sort_index().items():
        print(f'    {label_names.get(lbl, "?"):12s}: {cnt:>10,} ({100*cnt/len(result):.1f}%)')


if __name__ == '__main__':
    main()
