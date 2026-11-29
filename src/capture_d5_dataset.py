# src/capture_d5_dataset.py
import threading
import queue
import time
import numpy as np
import cv2
import carla
import os

QUEUE_MAXSIZE = 1024
SAVE_RGB_DIR = "data/raw/rgb"
SAVE_SEM_VIS_DIR = "data/raw/sem_vis"   # 彩色可视化语义图（周报看图）
SAVE_SEM_RAW_DIR = "data/raw/sem_raw"   # 原始类别ID灰度图（评估脚本使用）
RUN_SECONDS = 90
CARLA_RPC_PORT = 2000
TM_PORT = 8000

os.makedirs(SAVE_RGB_DIR, exist_ok=True)
os.makedirs(SAVE_SEM_VIS_DIR, exist_ok=True)
os.makedirs(SAVE_SEM_RAW_DIR, exist_ok=True)

img_q = queue.Queue(maxsize=QUEUE_MAXSIZE)
stop_event = threading.Event()
frame_cnt = 0

def rgb_callback(image):
    global frame_cnt
    if stop_event.is_set():
        return
    img_q.put(("rgb", image, frame_cnt))

def sem_callback(image):
    if stop_event.is_set():
        return
    img_q.put(("sem", image, frame_cnt))

def consumer():
    while not stop_event.is_set() or not img_q.empty():
        try:
            typ, img, fid = img_q.get(timeout=0.2)
            arr = np.frombuffer(img.raw_data, dtype=np.uint8)
            arr = arr.reshape((img.height, img.width, 4))
            # CARLA raw_data 排布：BGRA
            # arr[...,0] = B, arr[...,1] = G, arr[...,2] = R, arr[...,3] = A
            # 语义分割相机：类别ID存在 R 通道（arr[...,2]）
            sem_id = arr[:, :, 2]

            if typ == "rgb":
                bgr = arr[:, :, :3]
                out_path = os.path.join(SAVE_RGB_DIR, f"{fid:06d}.png")
                cv2.imwrite(out_path, bgr)
            elif typ == "sem":
                # 原始标签图，评估用
                raw_path = os.path.join(SAVE_SEM_RAW_DIR, f"{fid:06d}.png")
                cv2.imwrite(raw_path, sem_id)

                # 校验预览图，放大10倍方便肉眼查看
                sem_check = (sem_id * 10).astype(np.uint8)
                check_path = os.path.join(SAVE_SEM_RAW_DIR, f"{fid:06d}_check.png")
                cv2.imwrite(check_path, sem_check)

                # 上色可视化图
                cmap = np.zeros((256, 3), dtype=np.uint8)
                cmap[10] = [128, 64, 128]  # road
                cmap[24] = [0, 0, 255]     # vehicle
                cmap[22] = [220, 20, 60]   # pedestrian
                sem_color = cmap[sem_id]
                vis_path = os.path.join(SAVE_SEM_VIS_DIR, f"{fid:06d}.png")
                cv2.imwrite(vis_path, sem_color)
        except queue.Empty:
            continue

def main():
    global frame_cnt
    client = carla.Client("127.0.0.1", CARLA_RPC_PORT)
    client.set_timeout(20.0)
    world = client.get_world()
    map = world.get_map()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    bp_lib = world.get_blueprint_library()
    car_bp = bp_lib.filter("vehicle.*")[0]

    waypoints = map.generate_waypoints(1.0)
    ego = None
    for wp in waypoints:
        try:
            ego = world.spawn_actor(car_bp, wp.transform)
            break
        except:
            continue
    if ego is None:
        print("自车生成失败")
        return

    tm = client.get_trafficmanager(TM_PORT)
    tm.set_synchronous_mode(True)
    ego.set_autopilot(True, TM_PORT)

    tm.ignore_lights_percentage(ego, 0)
    tm.ignore_vehicles_percentage(ego, 0)
    tm.ignore_walkers_percentage(ego, 0)
    tm.set_random_device_seed(0)

    # RGB相机
    rgb_bp = bp_lib.find("sensor.camera.rgb")
    rgb_bp.set_attribute("image_size_x", "640")
    rgb_bp.set_attribute("image_size_y", "360")
    rgb_bp.set_attribute("fov", "90")
    cam_tf = carla.Transform(carla.Location(x=1.2, z=1.8), carla.Rotation(pitch=-15))
    rgb_cam = world.spawn_actor(rgb_bp, cam_tf, attach_to=ego)
    rgb_cam.listen(rgb_callback)

    # 语义分割相机
    sem_bp = bp_lib.find("sensor.camera.semantic_segmentation")
    sem_bp.set_attribute("image_size_x", "640")
    sem_bp.set_attribute("image_size_y", "360")
    sem_cam = world.spawn_actor(sem_bp, cam_tf, attach_to=ego)
    sem_cam.listen(sem_callback)

    t_consumer = threading.Thread(target=consumer, daemon=True)
    t_consumer.start()

    start = time.time()
    print("📸 D5专用采集开始，90s...")
    while time.time() - start < RUN_SECONDS and not stop_event.is_set():
        world.tick()
        frame_cnt += 1

    stop_event.set()
    t_consumer.join()
    rgb_cam.destroy()
    sem_cam.destroy()
    ego.destroy()
    settings.synchronous_mode = False
    world.apply_settings(settings)
    print(f"✅ 采集结束，总帧数：{frame_cnt}")

if __name__ == "__main__":
    main()
