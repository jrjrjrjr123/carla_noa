# Step 1: 从 NGSIM .mat 文件提取干净的运动学轨迹 CSV
# 优化版: 全 numpy 向量化, 避免逐帧 Python 循环

import scipy.io
import numpy as np
import pandas as pd
import os
import time

MAT_DIR = r'D:\Carla_project\NGSIM数据集\trajectory'
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'ngsim_trajectories.csv')
FT2M = 0.3048
DT = 0.1


def process_all():
    t0 = time.time()
    mat_files = ['TrainSet.mat', 'ValSet.mat', 'TestSet.mat']
    all_dfs = []

    for fname in mat_files:
        fpath = os.path.join(MAT_DIR, fname)
        if not os.path.exists(fpath):
            continue
        print(f'  处理 {fname} ...')
        t1 = time.time()

        mat = scipy.io.loadmat(fpath)
        tracks = mat['tracks']
        traj = mat['traj']

        # 向量化构建 class_lookup: (loc, vid) -> v_class
        locs = traj[:, 0].astype(np.int32)
        vids = traj[:, 1].astype(np.int32)
        fids = traj[:, 2].astype(np.int32)
        lanes = traj[:, 5].astype(np.int32)
        classes = traj[:, 6].astype(np.int32)

        # class lookup: 用 pandas 去重
        cls_df = pd.DataFrame({'loc': locs, 'vid': vids, 'cls': classes})
        cls_df = cls_df.drop_duplicates(subset=['loc', 'vid'])
        cls_map = dict(zip(cls_df['loc'] * 10000 + cls_df['vid'], cls_df['cls']))

        # lane lookup: 用 pandas 去重
        lane_df = pd.DataFrame({'loc': locs, 'vid': vids, 'fid': fids, 'lane': lanes})
        lane_df = lane_df.drop_duplicates(subset=['loc', 'vid', 'fid'])

        n_locs, n_vehicles = tracks.shape

        for loc_idx in range(n_locs):
            loc = loc_idx + 1
            # 过滤该 location 的 lane 数据
            loc_mask = lane_df['loc'] == loc

            for vid_idx in range(n_vehicles):
                vid = vid_idx + 1

                if cls_map.get(loc * 10000 + vid, -1) != 1:
                    continue

                t = tracks[loc_idx, vid_idx]
                if not isinstance(t, np.ndarray) or t.size == 0:
                    continue

                frames = t[0, :].astype(np.int32)
                n = len(frames)
                if n < 30:
                    continue

                x_m = t[1, :] * FT2M
                y_m = t[2, :] * FT2M

                # 向量化运动学
                vx = np.gradient(x_m, DT)
                vy = np.gradient(y_m, DT)
                ax = np.gradient(vx, DT)
                ay = np.gradient(vy, DT)
                speed = np.hypot(vx, vy)
                acc = np.hypot(ax, ay)
                jerk = np.gradient(ay, DT)

                # lane_id 查找: 用 merge 代替逐帧 dict lookup
                frame_df = pd.DataFrame({
                    'vid_col': np.full(n, vid, dtype=np.int32),
                    'fid': frames,
                    'x_m': np.round(x_m, 4),
                    'y_m': np.round(y_m, 4),
                    'vx_ms': np.round(vx, 4),
                    'vy_ms': np.round(vy, 4),
                    'ax_ms2': np.round(ax, 4),
                    'ay_ms2': np.round(ay, 4),
                    'speed_ms': np.round(speed, 4),
                    'acc_ms2': np.round(acc, 4),
                    'lat_vel_ms': np.round(vx, 4),
                    'lat_acc_ms2': np.round(ax, 4),
                    'jerk_ms3': np.round(jerk, 4),
                })

                # 只取该 (loc, vid) 的 lane 数据做 merge
                vid_lane = lane_df[(lane_df['loc'] == loc) & (lane_df['vid'] == vid)]
                if len(vid_lane) == 0:
                    continue

                merged = frame_df.merge(
                    vid_lane[['fid', 'lane']], left_on='fid', right_on='fid', how='left'
                )
                merged['location'] = loc
                merged['vehicle_id'] = vid

                # 过滤
                merged = merged[
                    (merged['speed_ms'] >= 0) &
                    (merged['lane'] > 0) &
                    (merged['x_m'] >= -1.6) & (merged['x_m'] <= 30.5)
                ]

                if len(merged) > 0:
                    all_dfs.append(merged[[
                        'location', 'vehicle_id', 'fid',
                        'x_m', 'y_m', 'vx_ms', 'vy_ms',
                        'ax_ms2', 'ay_ms2', 'speed_ms', 'acc_ms2',
                        'lat_vel_ms', 'lat_acc_ms2', 'jerk_ms3', 'lane'
                    ]])

        print(f'    耗时: {time.time()-t1:.1f}s')

    columns = [
        'location', 'vehicle_id', 'frame_id',
        'x_m', 'y_m', 'vx_ms', 'vy_ms', 'ax_ms2', 'ay_ms2',
        'speed_ms', 'acc_ms2', 'lat_vel_ms', 'lat_acc_ms2', 'jerk_ms3',
        'lane_id'
    ]

    print(f'\n  合并 {len(all_dfs)} 个 DataFrame ...')
    df = pd.concat(all_dfs, ignore_index=True)
    df.columns = columns

    df.to_csv(OUTPUT_FILE, index=False)
    elapsed = time.time() - t0

    print(f'\n  输出: {OUTPUT_FILE}')
    print(f'  总行数: {len(df):,}')
    print(f'  车辆数: {df["vehicle_id"].nunique():,}')
    print(f'  耗时: {elapsed:.1f}s')
    print(f'\n  车道分布:')
    for lane, cnt in df['lane_id'].value_counts().sort_index().items():
        print(f'    Lane {lane}: {cnt:>10,} ({100*cnt/len(df):.1f}%)')
    print(f'\n  速度 (m/s): min={df["speed_ms"].min():.2f}, '
          f'mean={df["speed_ms"].mean():.2f}, max={df["speed_ms"].max():.2f}')


if __name__ == '__main__':
    process_all()
