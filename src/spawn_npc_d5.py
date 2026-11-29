# src/spawn_npc_d5.py
# D5专用：生成较多车辆、行人，用于YOLO测试数据集采集
import carla
import random
import time

def main():
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    blueprint_lib = world.get_blueprint_library()
    spawn_points = world.get_map().get_spawn_points()

    # D5数据集：调高NPC数量，保证画面有车、行人
    VEHICLE_NUM = 35
    WALKER_NUM = 25

    vehicle_bps = blueprint_lib.filter("vehicle.*")
    walker_bps = blueprint_lib.filter("walker.*")
    walker_controller_bp = blueprint_lib.find("controller.ai.walker")

    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)

    vehicle_list = []
    walker_list = []
    walker_ctrl_list = []

    random.shuffle(spawn_points)
    for bp in vehicle_bps:
        if len(vehicle_list) >= VEHICLE_NUM:
            break
        sp = random.choice(spawn_points)
        try:
            veh = world.spawn_actor(bp, sp)
            veh.set_autopilot(True, tm.get_port())
            vehicle_list.append(veh)
        except Exception:
            continue

    for _ in range(WALKER_NUM):
        w_bp = random.choice(walker_bps)
        w_spawn = random.choice(world.get_map().get_spawn_points())
        try:
            walker = world.spawn_actor(w_bp, w_spawn)
            w_ctrl = world.spawn_actor(walker_controller_bp, w_spawn, attach_to=walker)
            w_ctrl.start()
            w_ctrl.go_to_location(world.get_random_location_from_navigation())
            w_ctrl.set_max_speed(1 + random.random())
            walker_list.append(walker)
            walker_ctrl_list.append(w_ctrl)
        except Exception:
            continue

    print(f"✅【D5】生成车辆：{len(vehicle_list)} 台，行人：{len(walker_list)} 个")
    print("按 Ctrl+C 清理NPC并退出")

    try:
        while True:
            try:
                world.tick()
            except RuntimeError:
                # 捕获actor找不到的tick异常，继续跑
                pass
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n开始清理actor...")
        for v in vehicle_list:
            if v.is_alive:
                v.destroy()
        for c in walker_ctrl_list:
            if c.is_alive:
                try:
                    c.stop()
                except Exception:
                    pass
                c.destroy()
        for w in walker_list:
            if w.is_alive:
                w.destroy()
        print("✅【D5】NPC清理完成")

if __name__ == "__main__":
    main()
