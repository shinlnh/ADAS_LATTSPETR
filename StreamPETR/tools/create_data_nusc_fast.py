"""
Fast nuScenes data preprocessor — uses multiprocessing to saturate all CPU cores.
Drop-in replacement for create_data_nusc.py.
"""
import argparse
import os
import pickle
from os import path as osp
from functools import partial
from multiprocessing import Pool, cpu_count

import numpy as np
import mmengine
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion

from data_converter.nuscenes_converter import (
    get_available_scenes,
    obtain_sensor2top,
    NuScenesDataset,
)

CAMERA_TYPES = [
    'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT',
]


def _process_single_sample(args):
    """Process one sample — designed to run in a worker process."""
    (sample, root_path, version, max_sweeps, test, train_tokens, val_tokens) = args

    nusc = _process_single_sample.nusc
    if nusc is None:
        return None

    lidar_token = sample['data']['LIDAR_TOP']
    sd_rec = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    cs_record = nusc.get('calibrated_sensor', sd_rec['calibrated_sensor_token'])
    pose_record = nusc.get('ego_pose', sd_rec['ego_pose_token'])
    lidar_path, boxes, _ = nusc.get_sample_data(lidar_token)
    lidar_path = str(lidar_path)

    l2e_r = cs_record['rotation']
    l2e_t = cs_record['translation']
    e2g_r = pose_record['rotation']
    e2g_t = pose_record['translation']
    l2e_r_mat = Quaternion(l2e_r).rotation_matrix
    e2g_r_mat = Quaternion(e2g_r).rotation_matrix

    info = {
        'lidar_path': lidar_path,
        'token': sample['token'],
        'prev': sample['prev'],
        'next': sample['next'],
        'sweeps': [],
        'cams': dict(),
        'scene_token': sample['scene_token'],
        'lidar2ego_translation': l2e_t,
        'lidar2ego_rotation': l2e_r,
        'ego2global_translation': e2g_t,
        'ego2global_rotation': e2g_r,
        'timestamp': sample['timestamp'],
    }

    # 6 cameras
    for cam in CAMERA_TYPES:
        cam_token = sample['data'][cam]
        cam_path, _, cam_intrinsic = nusc.get_sample_data(cam_token)
        cam_info = obtain_sensor2top(nusc, cam_token, l2e_t, l2e_r_mat,
                                     e2g_t, e2g_r_mat, cam)
        cam_info.update(cam_intrinsic=cam_intrinsic)
        info['cams'][cam] = cam_info

    # sweeps
    sd_rec = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    sweeps = []
    while len(sweeps) < max_sweeps:
        if sd_rec['prev'] != '':
            sweep = obtain_sensor2top(nusc, sd_rec['prev'], l2e_t,
                                      l2e_r_mat, e2g_t, e2g_r_mat, 'lidar')
            sweeps.append(sweep)
            sd_rec = nusc.get('sample_data', sd_rec['prev'])
        else:
            break
    info['sweeps'] = sweeps

    # annotations
    if not test:
        annotations = [nusc.get('sample_annotation', token)
                       for token in sample['anns']]
        locs = np.array([b.center for b in boxes]).reshape(-1, 3)
        dims = np.array([b.wlh for b in boxes]).reshape(-1, 3)
        rots = np.array([b.orientation.yaw_pitch_roll[0]
                         for b in boxes]).reshape(-1, 1)
        velocity = np.array(
            [nusc.box_velocity(token)[:2] for token in sample['anns']])
        valid_flag = np.array(
            [(anno['num_lidar_pts'] + anno['num_radar_pts']) > 0
             for anno in annotations], dtype=bool).reshape(-1)

        for i in range(len(boxes)):
            velo = np.array([*velocity[i], 0.0])
            velo = velo @ np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T
            velocity[i] = velo[:2]

        names = [b.name for b in boxes]
        for i in range(len(names)):
            if names[i] in NuScenesDataset.NameMapping:
                names[i] = NuScenesDataset.NameMapping[names[i]]
        names = np.array(names)

        assert len(boxes) == len(annotations) == len(velocity)
        info['gt_boxes'] = np.concatenate([locs, dims, rots], axis=1)
        info['gt_names'] = names
        info['gt_velocity'] = velocity.reshape(-1, 2)
        info['num_lidar_pts'] = np.array([a['num_lidar_pts'] for a in annotations])
        info['num_radar_pts'] = np.array([a['num_radar_pts'] for a in annotations])
        info['valid_flag'] = valid_flag

    is_train = sample['scene_token'] in train_tokens
    return ('train' if is_train else 'val', info)


def _worker_init(root_path, version):
    """Each worker loads its own NuScenes instance."""
    _process_single_sample.nusc = NuScenes(
        version=version, dataroot=root_path, verbose=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root-path', type=str, default='./data/nuscenes')
    parser.add_argument('--version', type=str, default='v1.0')
    parser.add_argument('--max-sweeps', type=int, default=10)
    parser.add_argument('--extra-tag', type=str, default='nuscenes2d')
    parser.add_argument('--workers', type=int, default=0,
                        help='Number of workers. 0 = auto (all cores)')
    args = parser.parse_args()

    n_workers = args.workers if args.workers > 0 else cpu_count()
    print(f'Using {n_workers} workers (CPU cores: {cpu_count()})')

    version = f'{args.version}-trainval'
    root_path = args.root_path

    # Load nuScenes in main process for scene filtering
    print('Loading nuScenes (main process)...')
    nusc = NuScenes(version=version, dataroot=root_path, verbose=True)

    from nuscenes.utils import splits
    if version == 'v1.0-trainval':
        train_scenes_names = splits.train
        val_scenes_names = splits.val
    else:
        raise ValueError(f'Unsupported version: {version}')

    available_scenes = get_available_scenes(nusc)
    available_scene_names = [s['name'] for s in available_scenes]
    train_scenes_names = [s for s in train_scenes_names if s in available_scene_names]
    val_scenes_names = [s for s in val_scenes_names if s in available_scene_names]

    train_tokens = set(
        available_scenes[available_scene_names.index(s)]['token']
        for s in train_scenes_names)
    val_tokens = set(
        available_scenes[available_scene_names.index(s)]['token']
        for s in val_scenes_names)

    test = 'test' in version
    print(f'train scenes: {len(train_tokens)}, val scenes: {len(val_tokens)}')
    print(f'Total samples: {len(nusc.sample)}')

    # Build args for each sample
    task_args = [
        (sample, root_path, version, args.max_sweeps, test, train_tokens, val_tokens)
        for sample in nusc.sample
    ]

    # Process in parallel
    print(f'Processing {len(task_args)} samples with {n_workers} workers...')
    del nusc  # free main process memory before forking

    train_infos = []
    val_infos = []
    done = 0
    total = len(task_args)

    with Pool(n_workers, initializer=_worker_init,
              initargs=(root_path, version)) as pool:
        for result in pool.imap_unordered(_process_single_sample, task_args, chunksize=64):
            done += 1
            if done % 1000 == 0 or done == total:
                print(f'  [{done}/{total}] ({100*done/total:.0f}%)')
            if result is None:
                continue
            split, info = result
            if split == 'train':
                train_infos.append(info)
            else:
                val_infos.append(info)

    # Add frame_idx (must be sequential per scene, so do it after parallel)
    for infos in [train_infos, val_infos]:
        infos.sort(key=lambda x: (x['scene_token'], x['timestamp']))
        frame_idx = 0
        prev_scene = None
        for info in infos:
            if info['scene_token'] != prev_scene:
                frame_idx = 0
                prev_scene = info['scene_token']
            info['frame_idx'] = frame_idx
            frame_idx += 1

    # Save
    metadata = dict(version=version)
    print(f'train samples: {len(train_infos)}, val samples: {len(val_infos)}')

    info_path = osp.join(root_path, f'{args.extra_tag}_temporal_infos_train.pkl')
    mmengine.dump(dict(infos=train_infos, metadata=metadata), info_path)
    print(f'Saved: {info_path}')

    info_val_path = osp.join(root_path, f'{args.extra_tag}_temporal_infos_val.pkl')
    mmengine.dump(dict(infos=val_infos, metadata=metadata), info_val_path)
    print(f'Saved: {info_val_path}')

    print('Done!')


if __name__ == '__main__':
    main()
