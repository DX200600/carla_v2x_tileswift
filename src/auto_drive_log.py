# src/auto_drive_log.py
import threading
import queue
import time
import csv
import numpy as np
import cv2
import carla
import os

# ===================== D4 配置区 =====================
QUEUE_MAXSIZE = 1024
TARGET_MAP = "Town03"
SAVE_CSV_PATH = "data/track_log.csv"
SAVE_IMG_DIR = "data/d4_images/"
RUN_SECONDS = 120
CARLA_RPC_PORT = 2000
TM_PORT = 8000
# =====================================================

if not os.path.exists(SAVE_IMG_DIR):
    os.makedirs(SAVE_IMG_DIR)

img_q = queue.Queue(maxsize=QUEUE_MAXSIZE)
stop_event = threading.Event()
cnt_lock = threading.Lock()
frame_cnt = 0

def image_callback(img):
    try:
        img_q.put(img, block=False)
    except queue.Full:
        pass

def consumer():
    global frame_cnt
    f = open(SAVE_CSV_PATH, "w", newline="", encoding="utf-8")
    writer = csv.writer(f)
    writer.writerow(["timestamp","x","y","z","speed_mps","speed_kmh","img_filename"])
    cv2.namedWindow("Ego Camera", cv2.WINDOW_NORMAL)

    while not stop_event.is_set() or not img_q.empty():
        try:
            img = img_q.get(timeout=0.15)
        except queue.Empty:
            continue
        ts_img = img.timestamp
        v = ego_vehicle.get_velocity()
        loc = ego_vehicle.get_location()
        sp_ms = np.sqrt(v.x**2 + v.y**2 + v.z**2)
        sp_kmh = sp_ms * 3.6

        fname = f"frame_{frame_cnt:06d}.png"
        fpath = os.path.join(SAVE_IMG_DIR, fname)
        arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)
        bgr = arr[...,:3]
        cv2.imwrite(fpath, bgr)
        cv2.imshow("Ego Camera", bgr)
        cv2.waitKey(1)

        writer.writerow([ts_img, loc.x, loc.y, loc.z, sp_ms, sp_kmh, fname])
        with cnt_lock:
            frame_cnt += 1
    cv2.destroyAllWindows()
    f.close()
    print(f"\n✅ 轨迹csv保存完成，共采集 {frame_cnt} 组图像+轨迹")

def monitor_loop(ego):
    while not stop_event.is_set():
        v = ego.get_velocity()
        sp_ms = np.sqrt(v.x**2 + v.y**2 + v.z**2)
        sp_kmh = sp_ms * 3.6
        print(f"\r当前车速：{sp_kmh:.1f} km/h", end="")
        time.sleep(0.08)

def main():
    global ego_vehicle
    client = carla.Client("127.0.0.1", CARLA_RPC_PORT)
    client.set_timeout(20.0)

    current_map_name = client.get_world().get_map().name.split("/")[-1]
    if current_map_name != TARGET_MAP:
        print(f"🔄 当前地图 {current_map_name}, 加载 {TARGET_MAP}")
        client.load_world(TARGET_MAP)
        print("⌛ 等待地图加载...")
        time.sleep(8)

    world = client.get_world()
    bp_lib = world.get_blueprint_library()
    car_bp = bp_lib.filter("vehicle.*")[0]

    spawn_points = world.get_map().get_spawn_points()
    ego_vehicle = None
    for sp in spawn_points:
        try:
            ego_vehicle = world.spawn_actor(car_bp, sp)
            print(f"✅ 自车生成成功：{sp.location}")
            break
        except RuntimeError:
            continue
    if ego_vehicle is None:
        print("❌ 找不到可用生成点")
        return

    tm = client.get_trafficmanager(TM_PORT)
    tm.set_synchronous_mode(True)
    ego_vehicle.set_autopilot(True, TM_PORT)

    # ========== 全部使用TM原生默认策略，无任何超速、忽略、距离修改 ==========
    # 遵守限速、红绿灯、行人、前车、弯道减速、环岛行驶，完全真实交通行为
    # 不调用 vehicle_percentage_speed_difference、ignore_xxx、修改前瞻距离等魔改接口

    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", "640")
    cam_bp.set_attribute("image_size_y", "360")
    cam_bp.set_attribute("fov", "90")
    cam_tf = carla.Transform(carla.Location(x=1.2, z=1.8), carla.Rotation(pitch=-15))
    cam = world.spawn_actor(cam_bp, cam_tf, attach_to=ego_vehicle)
    cam.listen(image_callback)
    print("📷 原生TM版本｜完全遵循道路限速与交通规则，真实车辆行驶行为")

    start_t = time.time()
    t_cons = threading.Thread(target=consumer, daemon=True)
    t_mon = threading.Thread(target=monitor_loop, args=(ego_vehicle,), daemon=True)
    t_cons.start()
    t_mon.start()

    while not stop_event.is_set():
        if time.time() - start_t >= RUN_SECONDS:
            stop_event.set()
            break
        world.tick()

    cam.stop()
    cam.destroy()
    ego_vehicle.set_autopilot(False)
    ego_vehicle.destroy()
    tm.set_synchronous_mode(False)
    print(f"\n==== D4采集结束 ====")
    print(f"总帧数：{frame_cnt}")
    print(f"csv路径：{SAVE_CSV_PATH}")

if __name__ == "__main__":
    main()
