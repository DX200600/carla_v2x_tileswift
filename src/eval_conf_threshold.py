# src/eval_conf_threshold.py
import os
import cv2
import numpy as np
from ultralytics import YOLO

# ========== 配置 ==========
RGB_DIR = "data/raw/rgb"
SEM_RAW_DIR = "data/raw/sem_raw"
CONF_LIST = [0.3, 0.4, 0.5, 0.6, 0.7]
IOU_THR = 0.3
TARGET_LABELS = [22, 24] # CARLA：22行人，24车辆
YOLO_KEEP_CLS = [0, 2]   # COCO：0=person，2=car
MODEL_NAME = "yolov8n.pt"
MIN_GT_AREA = 120        # 过滤远景极小目标
DEBUG_PRINT = True
# ==========================

def get_bboxes_from_semantic(sem_gray: np.ndarray):
    bboxes = []
    for lbl in TARGET_LABELS:
        mask = (sem_gray == lbl).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_GT_AREA:
                continue
            x1, y1, w, h = cv2.boundingRect(cnt)
            x2 = x1 + w
            y2 = y1 + h
            bboxes.append([x1, y1, x2, y2])
    return bboxes

def iou(box1, box2):
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    inter_x1 = max(x1_1, x1_2)
    inter_y1 = max(y1_1, y1_2)
    inter_x2 = min(x2_1, x2_2)
    inter_y2 = min(y2_1, y2_2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0

def match_boxes(pred_boxes, gt_boxes):
    gt_matched = [False]*len(gt_boxes)
    pred_matched = [False]*len(pred_boxes)
    for pi, pb in enumerate(pred_boxes):
        for gi, gb in enumerate(gt_boxes):
            if not gt_matched[gi]:
                i = iou(pb, gb)
                if i >= IOU_THR:
                    pred_matched[pi] = True
                    gt_matched[gi] = True
                    break
    tp = sum(pred_matched)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - sum(gt_matched)
    return tp, fp, fn

def main():
    model = YOLO(MODEL_NAME)
    rgb_files = sorted([f for f in os.listdir(RGB_DIR) if f.endswith(".png")])
    if len(rgb_files) == 0:
        print("rgb目录为空！")
        return
    print(f"一共 {len(rgb_files)} 张测试帧\n")

    first_debug = True

    for conf in CONF_LIST:
        total_tp = 0
        total_fp = 0
        total_fn = 0
        for fname in rgb_files:
            rgb_path = os.path.join(RGB_DIR, fname)
            sem_path = os.path.join(SEM_RAW_DIR, fname)
            if not os.path.exists(sem_path):
                continue
            rgb = cv2.imread(rgb_path)
            sem_gray = cv2.imread(sem_path, cv2.IMREAD_GRAYSCALE)
            gt_bboxes = get_bboxes_from_semantic(sem_gray)

            res = model(rgb, conf=conf, verbose=False)[0]
            pred_bboxes = []
            for box in res.boxes:
                cls_id = int(box.cls[0].cpu().numpy())
                if cls_id in YOLO_KEEP_CLS:
                    x1,y1,x2,y2 = box.xyxy[0].cpu().numpy()
                    pred_bboxes.append([x1,y1,x2,y2])

            if first_debug and conf == 0.3:
                print(f"\n==== Debug frame {fname} ====")
                print(f"GT数量（过滤后）: {len(gt_bboxes)}")
                print(f"Pred(person/car)数量: {len(pred_bboxes)}")
                if len(gt_bboxes)>0:
                    print("GT示例框：", gt_bboxes[0])
                if len(pred_bboxes)>0:
                    print("Pred示例框：", pred_bboxes[0])
                first_debug = False

            tp, fp, fn = match_boxes(pred_bboxes, gt_bboxes)
            total_tp += tp
            total_fp += fp
            total_fn += fn

        if total_tp + total_fp == 0:
            prec = 0.0
        else:
            prec = total_tp / (total_tp + total_fp)
        if total_tp + total_fn == 0:
            rec = 0.0
        else:
            rec = total_tp / (total_tp + total_fn)
        if prec + rec == 0:
            f1 = 0.0
        else:
            f1 = 2 * prec * rec / (prec + rec)
        print(f"conf={conf:.1f} | P={prec:.3f} | R={rec:.3f} | F1={f1:.3f} | TP={total_tp} FP={total_fp} FN={total_fn}")

if __name__ == "__main__":
    main()
