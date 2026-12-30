import os
import re
import json
import time
import tempfile
from datetime import datetime
from collections import Counter

import numpy as np
import cv2
from PIL import Image
import openpyxl
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Font, Alignment, PatternFill
from ultralytics import YOLO
from google import genai
from google.genai import types
import streamlit as st

# ==========================================
# 0. Streamlit 頁面設定與快取載入 YOLO 模型
# ==========================================
st.set_page_config(
    page_title="PCBA 智慧 BOM 分析工具",
    page_icon="🔍",
    layout="wide",
)

MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "best.pt")
PASSIVE_CLASSES = {"capacitor", "resistor", "potentiometer"}

CUSTOM_MARKING_DB = {
    "JWH": ("JW5033 (JoulWatt 傑華特) | 替代: SY8120B / MP2359", "同步降壓轉換器 (Buck Converter)", "4.5V-18V 輸入 / 2A 同步降壓 (SOT-23-6)"),
    "JWB": ("JW5250A (JoulWatt 傑華特) | 替代: SY8089A / RT8059", "同步降壓轉換器 (Buck Converter)", "2.5V-6V 輸入 / 2A 同步降壓 (SOT-23-6)"),
    "803": ("SGM803-XXN3L/TR (SGMICRO 聖邦微) | 替代: NCP803 / MAX803", "電壓監控重置IC (Voltage Supervisor)", "低電平有效開漏重置監控 (SOT-23-3)"),
}

CANDIDATE_MODELS = [
    "gemini-3-flash-preview",
    "gemini-4-hydrogen",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]


@st.cache_resource(show_spinner="正在載入本地 YOLO 模型...")
def load_yolo_model(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到模型檔案：{path}（請確認 best.pt 是否已放在專案根目錄）")
    return YOLO(path)


def get_default_api_key() -> str:
    """優先從 Streamlit Secrets 讀取，其次從環境變數讀取"""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


# ==========================================
# 1. 專屬絲印字典、過濾規則、欄位一致性校驗與影像增強
# ==========================================
def apply_custom_marking_rules(item):
    marking = str(item.get("marking", "")).upper().strip()
    for prefix, (exact_mpn, exact_type, exact_spec) in CUSTOM_MARKING_DB.items():
        if marking.startswith(prefix) or f" {prefix}" in marking:
            item["possible_mpn"] = f"{exact_mpn} [字典匹配:{prefix}]"
            item["component_type"] = exact_type
            item["estimated_spec"] = exact_spec
            item["component_class"] = "IC"
            item["confidence"] = "高"
            break
    return item


def should_exclude_component(item):
    cls_name = str(item.get("component_class", "")).lower().strip()
    comp_type = str(item.get("component_type", "")).lower()
    pkg = str(item.get("package", "")).upper().strip()
    designator = str(item.get("designator", "")).upper().strip()
    spec = str(item.get("estimated_spec", "")).lower()
    marking = str(item.get("marking", "")).upper().strip()

    if cls_name in {"ic", "led", "diode", "transistor", "crystal", "connector"}:
        return False
    if cls_name in {"capacitor", "resistor", "potentiometer"}:
        return True

    power_inductor_keywords = ["功率", "一體成型", "繞線", "遮蔽", "power", "molded", "shielded", "choke"]
    has_ind_marking = bool(re.search(r"\b\dR\d\b|\b\d{3}\b", marking))
    is_power_inductor = any(k in comp_type or k in spec for k in power_inductor_keywords) or has_ind_marking
    if is_power_inductor:
        return False

    if designator.startswith("FB"):
        return True
    exclude_keywords = ["磁珠", "ferrite", "bead", "貼片電感", "積層電感", "smd inductor", "chip inductor"]
    if any(k in comp_type or k in spec for k in exclude_keywords):
        return True

    tiny_inductor_pkgs = ["0201", "0402", "0603"]
    if (cls_name == "inductor" or "電感" in comp_type) and any(p in pkg for p in tiny_inductor_pkgs):
        return True

    return False


def enforce_field_consistency(item):
    des = str(item.get("designator", "")).upper().strip()
    comp_type = str(item.get("component_type", ""))
    pkg = str(item.get("package", "")).upper()

    if re.match(r"^(D|ZD|TVS|ESD)\d+", des):
        if any(k in comp_type.upper() for k in ["MOSFET", "電晶體", "LDO", "穩壓器", "轉換器"]):
            if "4" in pkg or "DFN" in pkg or "QFN" in pkg:
                item["component_type"] = "ESD 靜電保護二極體 / TVS 陣列"
            else:
                item["component_type"] = "二極體 / 稽納二極體 (Diode / Zener)"
            item["component_class"] = "diode"
            item["circuit_function"] = f"[位號 {des} 自動校正] {item.get('circuit_function', '')}"
    elif re.match(r"^(Q|VT)\d+", des):
        if "二極體" in comp_type or "DIODE" in comp_type.upper():
            item["component_type"] = "電晶體 / MOSFET (Transistor)"
            item["component_class"] = "transistor"
            item["circuit_function"] = f"[位號 {des} 自動校正] {item.get('circuit_function', '')}"

    return item


def refine_passive_class_by_color(bgr_img, box_xyxy, current_cls):
    if current_cls not in {"capacitor", "resistor"}:
        return current_cls

    x1, y1, x2, y2 = box_xyxy
    w, h = x2 - x1, y2 - y1
    if w < 6 or h < 6:
        return current_cls

    cx1, cy1 = x1 + int(w * 0.25), y1 + int(h * 0.25)
    cx2, cy2 = x2 - int(w * 0.25), y2 - int(h * 0.25)
    core_roi = bgr_img[cy1:cy2, cx1:cx2]
    if core_roi.size == 0:
        return current_cls

    hsv_roi = cv2.cvtColor(core_roi, cv2.COLOR_BGR2HSV)
    mean_h, mean_s, mean_v = np.mean(hsv_roi, axis=(0, 1))

    if 8 <= mean_h <= 28 and mean_s >= 65 and mean_v >= 70:
        return "capacitor"
    if mean_v < 75 and mean_s < 60:
        return "resistor"
    return current_cls


def enhance_crop_for_ocr(bgr_crop):
    upscaled = cv2.resize(bgr_crop, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    gaussian = cv2.GaussianBlur(upscaled, (0, 0), 2.0)
    return cv2.addWeighted(upscaled, 1.6, gaussian, -0.6, 0)


def apply_clahe_enhancement(bgr_img):
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def call_multimodal_json(client, pil_image, prompt_text, candidate_models, expect_list=True, log_fn=None):
    last_error = None
    for model_name in candidate_models:
        try:
            if log_fn:
                log_fn(f"  -> 呼叫模型：{model_name} ...")
            if model_name.startswith("gemma-"):
                response = client.models.generate_content(
                    model=model_name,
                    contents=[pil_image, prompt_text],
                )
            else:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[pil_image, prompt_text],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        media_resolution="MEDIA_RESOLUTION_HIGH",
                    ),
                )
            if log_fn:
                log_fn(f"  -> 成功連線：{model_name}")
            raw_text = response.text.strip()
            pattern = r"\[.*\]" if expect_list else r"\{.*\}"
            match = re.search(pattern, raw_text, re.DOTALL)
            clean_str = match.group(0) if match else raw_text
            return json.loads(clean_str)
        except Exception as err:
            if log_fn:
                log_fn(f"     [跳過 {model_name}] 原因：{err}")
            last_error = err
            continue
    raise last_error


def _build_dual_view_tile(full_img, box, idx, designator, is_small_ambiguous):
    h, w = full_img.shape[:2]
    ymin, xmin, ymax, xmax = box
    bx1 = max(0, int((xmin / 1000.0) * w))
    by1 = max(0, int((ymin / 1000.0) * h))
    bx2 = min(w, int((xmax / 1000.0) * w))
    by2 = min(h, int((ymax / 1000.0) * h))
    if bx2 <= bx1 or by2 <= by1:
        return None

    tile_h = 220
    zx1 = max(0, bx1 - 22)
    zy1 = max(0, by1 - 22)
    zx2 = min(w, bx2 + 22)
    zy2 = min(h, by2 + 22)
    sharp_crop = enhance_crop_for_ocr(full_img[zy1:zy2, zx1:zx2])
    zoom_w = max(140, min(280, int(sharp_crop.shape[1] * (tile_h / sharp_crop.shape[0]))))
    zoom_panel = cv2.resize(sharp_crop, (zoom_w, tile_h))

    if is_small_ambiguous:
        bw, bh = bx2 - bx1, by2 - by1
        pad_x = max(70, int(bw * 1.8))
        pad_y = max(70, int(bh * 1.8))
        cx1 = max(0, bx1 - pad_x)
        cy1 = max(0, by1 - pad_y)
        cx2 = min(w, bx2 + pad_x)
        cy2 = min(h, by2 + pad_y)

        context_crop = full_img[cy1:cy2, cx1:cx2].copy()
        cv2.rectangle(context_crop, (bx1 - cx1, by1 - cy1), (bx2 - cx1, by2 - cy1), (0, 255, 0), 2)

        ctx_panel = cv2.resize(context_crop, (165, tile_h))
        sep = np.full((tile_h, 2, 3), (0, 220, 255), dtype=np.uint8)
        combined = np.hstack([ctx_panel, sep, zoom_panel])
    else:
        combined = zoom_panel

    tag_text = f"ID:{idx} ({designator})" if designator and designator != "無絲印" else f"ID:{idx}"
    cv2.rectangle(combined, (0, 0), (min(combined.shape[1], 165), 26), (0, 0, 0), -1)
    cv2.putText(combined, tag_text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)
    return cv2.copyMakeBorder(combined, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(240, 240, 240))


def _pack_tiles_into_grid(tiles, max_cols=3):
    rows = [np.hstack(tiles[i:i + max_cols]) for i in range(0, len(tiles), max_cols)]
    max_w = max(r.shape[1] for r in rows)
    padded_rows = [
        cv2.copyMakeBorder(r, 0, 0, 0, max_w - r.shape[1], cv2.BORDER_CONSTANT, value=(60, 60, 60))
        if r.shape[1] < max_w else r
        for r in rows
    ]
    return np.vstack(padded_rows)


def batch_refine_sot23_montage(client, full_img, components_list, candidate_models, log_fn=None):
    target_indices, crop_tiles = [], []
    large_ic_keywords = ["SOIC", "SOP", "TSSOP", "MSOP", "LQFP", "TQFP", "BGA", "DIP"]
    target_keywords = ["SOT", "DFN", "QFN", "SOD", "LDO", "轉換器", "IC", "MOS", "二極體", "DIODE", "TVS", "ESD", "電晶體"]

    for idx, c in enumerate(components_list):
        box = c.get("box_2d", [])
        if len(box) != 4:
            continue
        pkg_str = str(c.get("package", "")).upper()
        type_str = str(c.get("component_type", "")).upper()
        designator = str(c.get("designator", "無絲印"))

        if any(k in pkg_str or k in type_str for k in target_keywords):
            is_small_ambiguous = not any(lk in pkg_str for lk in large_ic_keywords)
            tile = _build_dual_view_tile(full_img, box, idx, designator, is_small_ambiguous)
            if tile is not None:
                target_indices.append(idx)
                crop_tiles.append(tile)

    if not crop_tiles:
        return components_list

    montage_bgr = _pack_tiles_into_grid(crop_tiles, max_cols=3)
    pil_montage = Image.fromarray(cv2.cvtColor(montage_bgr, cv2.COLOR_BGR2RGB))

    montage_prompt = f"""
這是一張由多顆 PCB 元件拼成的網格檢查圖（需檢查編號：{target_indices}）。
- 若方塊內分為「左、右兩格（中間有黃線分隔）」：**左格為廣角視野（綠框標示目標，可觀察旁邊 PCB 白色絲印位號如 D3、Q1、U2 與周邊線路）**；**右格為 2 倍放大高解析特寫**。
- 若方塊僅有一格，則為該元件的 2 倍放大特寫。

請結合【左格的周邊位號/電路脈絡】與【右格的實體引腳/印字細節】，用客觀幾何特徵判定每顆元件：
1. **外殼與引腳形態**：
  - 有外伸銀色海鷗翼引腳：精準計算兩側金屬腳數（3+2=5腳 `SOT-23-5`；3+3=6腳 `SOT-23-6`；2+1=3腳 `SOT-23-3`）。
  - 無外伸引腳的扁平方形/矩形封裝：觀察四角或四邊焊盤（例如四角共4接點 = `DFN-4` 或 `QFN-4`）。
2. **位號與類型一致性**：`D`/`ZD`/`ESD`/`TVS` 開頭必為二極體家族；`Q` 開頭為 MOSFET/BJT。

請嚴格只輸出一個 JSON 陣列（不要包含 ```json 標記）：
[
  {{
    "id": 0,
    "pin_count_detail": "例如：方形無外伸引腳，四角共4個焊盤（左格可見位號D3）",
    "component_class": "必須嚴格從以下 10 類擇一：IC, LED, capacitor, connector, crystal, diode, dip capacitor, inductor, resistor, transistor",
    "package": "精準封裝名稱（如 DFN-4、SOT-23-5、SOT-23-6、SOT-23-3、SOIC-8）",
    "marking": "特寫圖看清楚的印字代碼",
    "component_type": "元件類型",
    "estimated_spec": "推估規格",
    "possible_mpn": "首選料號 | 替代料號",
    "confidence": "高 / 中 / 低"
  }}
]
"""
    try:
        if log_fn:
            log_fn(f"  [雙視角網格覆核] 將本圖 {len(crop_tiles)} 顆目標元件送審...")
        refined_list = call_multimodal_json(client, pil_montage, montage_prompt, candidate_models, expect_list=True, log_fn=log_fn)
        if isinstance(refined_list, list):
            for ref in refined_list:
                tid = ref.get("id")
                if isinstance(tid, int) and 0 <= tid < len(components_list) and ref.get("package"):
                    for k in ["component_class", "package", "marking", "component_type", "estimated_spec", "possible_mpn", "confidence"]:
                        if ref.get(k):
                            components_list[tid][k] = ref[k]
    except Exception as e:
        if log_fn:
            log_fn(f"  [雙視角網格覆核略過] 原因：{e}")

    return components_list


# ==========================================
# 2. 跨照片特徵點匹配與幾何去重引擎
# ==========================================
class PCBAFeatureDeduplicator:
    def __init__(self, config):
        self.cfg = config
        self.history_bank = []
        if self.cfg["feature_detector"].upper() == "SIFT":
            self.detector = cv2.SIFT_create(nfeatures=self.cfg["max_features"])
            self.norm_type = cv2.NORM_L2
        else:
            self.detector = cv2.ORB_create(nfeatures=self.cfg["max_features"])
            self.norm_type = cv2.NORM_HAMMING
        self.matcher = cv2.BFMatcher(self.norm_type, crossCheck=False)

    def extract_features(self, bgr_img):
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        return self.detector.detectAndCompute(gray, None)

    @staticmethod
    def _is_valid_homography(H, src_shape):
        if H is None:
            return False
        det = np.linalg.det(H[:2, :2])
        if det < 0.25 or det > 4.0:
            return False
        h, w = src_shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
        return cv2.isContourConvex(np.int32(projected))

    @staticmethod
    def _project_box(box_xyxy, H, target_shape):
        x1, y1, x2, y2 = box_xyxy
        pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
        warped_pts = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
        th, tw = target_shape[:2]
        nx1 = max(0, int(np.min(warped_pts[:, 0])))
        ny1 = max(0, int(np.min(warped_pts[:, 1])))
        nx2 = min(tw, int(np.max(warped_pts[:, 0])))
        ny2 = min(th, int(np.max(warped_pts[:, 1])))
        return [nx1, ny1, nx2, ny2] if (nx2 > nx1 and ny2 > ny1) else None

    @staticmethod
    def compute_overlap_score(curr_box, proj_box):
        ax1, ay1, ax2, ay2 = curr_box
        bx1, by1, bx2, by2 = proj_box
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter_area = (ix2 - ix1) * (iy2 - iy1)
        area_curr = max(1, (ax2 - ax1) * (ay2 - ay1))
        area_proj = max(1, (bx2 - bx1) * (by2 - by1))
        return max(inter_area / float(area_curr + area_proj - inter_area), inter_area / float(area_curr))

    def get_projected_history_boxes(self, curr_img, curr_kp, curr_des):
        projected_records = []
        best_match_info = {"filename": None, "inliers": 0, "coverage_ratio": 0.0}
        if curr_des is None or len(curr_kp) < self.cfg["min_inliers"] or not self.history_bank:
            return projected_records, best_match_info

        curr_h, curr_w = curr_img.shape[:2]
        curr_area = float(curr_h * curr_w)

        for entry in self.history_bank:
            hist_kp, hist_des = entry["keypoints"], entry["descriptors"]
            if hist_des is None or len(hist_kp) < self.cfg["min_inliers"]:
                continue

            raw_matches = self.matcher.knnMatch(hist_des, curr_des, k=2)
            good_matches = [m for m_pair in raw_matches if len(m_pair) == 2 for m, n in [m_pair] if m.distance < self.cfg["lowe_ratio"] * n.distance]
            if len(good_matches) < self.cfg["min_inliers"]:
                continue

            src_pts = np.float32([hist_kp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([curr_kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, self.cfg["ransac_thresh"])
            if mask is None:
                continue

            inliers = int(np.sum(mask))
            if inliers < self.cfg["min_inliers"] or not self._is_valid_homography(H, entry["shape"]):
                continue

            hh, hw = entry["shape"][:2]
            h_corners = np.float32([[0, 0], [hw, 0], [hw, hh], [0, hh]]).reshape(-1, 1, 2)
            proj_corners = cv2.perspectiveTransform(h_corners, H).reshape(-1, 2)
            overlap_area = max(0.0, min(curr_w, np.max(proj_corners[:, 0])) - max(0, np.min(proj_corners[:, 0]))) * \
                           max(0.0, min(curr_h, np.max(proj_corners[:, 1])) - max(0, np.min(proj_corners[:, 1])))
            coverage_ratio = overlap_area / curr_area

            if inliers > best_match_info["inliers"]:
                best_match_info = {"filename": entry["filename"], "inliers": inliers, "coverage_ratio": coverage_ratio}

            for rec in entry["boxes"]:
                p_box = self._project_box(rec["xyxy"], H, curr_img.shape)
                if p_box is not None:
                    projected_records.append({"xyxy": p_box, "cls_name": rec["cls_name"], "source": entry["filename"]})

        return projected_records, best_match_info

    def is_duplicate(self, box_xyxy, projected_records):
        best_score, matched_source = 0.0, ""
        for p_rec in projected_records:
            score = self.compute_overlap_score(box_xyxy, p_rec["xyxy"])
            if score > best_score:
                best_score, matched_source = score, p_rec["source"]
        return (best_score > self.cfg["dup_overlap_thresh"]), best_score, matched_source

    def register_image(self, filename, img_shape, keypoints, descriptors, accepted_boxes):
        self.history_bank.append({
            "filename": filename, "shape": img_shape,
            "keypoints": keypoints, "descriptors": descriptors, "boxes": accepted_boxes,
        })


# ==========================================
# 3. 視覺化與 Excel 報表寫入
# ==========================================
def draw_dashed_rect_with_mask(img, x1, y1, x2, y2, label="SKIP(Dup)"):
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (130, 130, 130), -1)
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
    color, dash_len, gap_len = (160, 160, 160), 6, 4
    for x in range(x1, x2, dash_len + gap_len):
        cv2.line(img, (x, y1), (min(x + dash_len, x2), y1), color, 2)
        cv2.line(img, (x, y2), (min(x + dash_len, x2), y2), color, 2)
    for y in range(y1, y2, dash_len + gap_len):
        cv2.line(img, (x1, y), (x1, min(y + dash_len, y2)), color, 2)
        cv2.line(img, (x2, y), (x2, min(y + dash_len, y2)), color, 2)
    cv2.putText(img, label, (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)


def init_excel(excel_path):
    if not os.path.exists(excel_path):
        wb = openpyxl.Workbook()
        ws_bom = wb.active
        ws_bom.title = "Active_BOM_明細"
        headers_bom = [
            "項次", "來源照片", "板號/絲印位號", "元件特寫圖", "元件分類 (Class)",
            "元件類型 (Category)", "封裝尺寸 (Package)", "表面印字 (Marking)",
            "推估規格/數值 (Value/Spec)", "首選與替代料號 (MPN / Alt)", "數量",
            "電路功能推論 (Function)", "信心度", "檢測時間",
        ]
        ws_bom.append(headers_bom)
        header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        for col_idx in range(1, len(headers_bom) + 1):
            cell = ws_bom.cell(row=1, column=col_idx)
            cell.fill, cell.font = header_fill, header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for idx, width in enumerate([8, 22, 16, 18, 16, 22, 16, 20, 24, 34, 8, 36, 10, 18], start=1):
            ws_bom.column_dimensions[openpyxl.utils.get_column_letter(idx)].width = width

        ws_stat = wb.create_sheet(title="元件數量統計總表")
        headers_stat = ["檢測時間", "來源照片 / 批次", "資料來源", "元件分類", "統計數量 (顆)", "備註說明"]
        ws_stat.append(headers_stat)
        stat_fill = PatternFill(start_color="2E75B6", end_color="2E75B6", fill_type="solid")
        for col_idx in range(1, len(headers_stat) + 1):
            cell = ws_stat.cell(row=1, column=col_idx)
            cell.fill, cell.font = stat_fill, header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for idx, width in enumerate([20, 26, 22, 22, 16, 40], start=1):
            ws_stat.column_dimensions[openpyxl.utils.get_column_letter(idx)].width = width
        wb.save(excel_path)


def save_combined_bom(excel_path, img_dir, yolo_model, yolo_new_counts, dup_skipped_count, gemini_active_list, full_img, yolo_annotated_img, ts_tag, source_filename):
    init_excel(excel_path)
    wb = openpyxl.load_workbook(excel_path)
    ws_bom, ws_stat = wb["Active_BOM_明細"], wb["元件數量統計總表"]
    h, w = full_img.shape[:2]
    combined_overview = yolo_annotated_img.copy()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    batch_label = f"{source_filename} ({ts_tag})"

    for cls_name in sorted(set(yolo_model.names.values()) | set(yolo_new_counts.keys())):
        cnt = yolo_new_counts.get(cls_name, 0)
        is_passive = cls_name in PASSIVE_CLASSES
        note = f"去重後新增計數 (本圖過濾 {dup_skipped_count} 顆重疊)" if is_passive else "去重後 YOLO 偵測計數"
        ws_stat.append([timestamp, batch_label, "本地 YOLO 模型", cls_name, cnt, note])
        curr_row = ws_stat.max_row
        fill_color = "F2F2F2" if is_passive else "E9EDF4"
        for c_idx in range(1, 7):
            cell = ws_stat.cell(row=curr_row, column=c_idx)
            cell.alignment = Alignment(horizontal="center" if c_idx != 6 else "left", vertical="center")
            cell.fill = PatternFill(start_color=fill_color, end_color=fill_color, fill_type="solid")

    ws_stat.append([timestamp, batch_label, "Gemini / Gemma 解析", "Active / 功率電感 / 特殊元件總計", len(gemini_active_list), "詳見 Active_BOM_明細 分頁"])
    curr_row = ws_stat.max_row
    for c_idx in range(1, 7):
        cell = ws_stat.cell(row=curr_row, column=c_idx)
        cell.alignment = Alignment(horizontal="center" if c_idx != 6 else "left", vertical="center")
        cell.fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")

    safe_name = re.sub(r'[\\/:*?"<>|\s]+', "_", os.path.splitext(source_filename)[0])
    for idx, item in enumerate(gemini_active_list, start=1):
        next_row = ws_bom.max_row + 1
        item_no = next_row - 1
        designator = item.get("designator", f"COMP_{idx}")
        box = item.get("box_2d", [0, 0, 100, 100])
        crop_path = ""
        if len(box) == 4:
            ymin, xmin, ymax, xmax = box
            x1 = max(0, int((xmin / 1000.0) * w) - 10)
            y1 = max(0, int((ymin / 1000.0) * h) - 10)
            x2 = min(w, int((xmax / 1000.0) * w) + 10)
            y2 = min(h, int((ymax / 1000.0) * h) + 10)
            if x2 > x1 and y2 > y1:
                sharp_crop = enhance_crop_for_ocr(full_img[y1:y2, x1:x2])
                safe_des = re.sub(r"[^A-Za-z0-9_-]+", "", str(designator)) or f"COMP{idx}"
                crop_path = os.path.join(img_dir, f"{safe_name}_{ts_tag}_{idx}_{safe_des}.png")
                ok, buf = cv2.imencode(".png", sharp_crop)
                if ok:
                    buf.tofile(crop_path)
                cv2.rectangle(combined_overview, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(combined_overview, f"G#{item_no} {safe_des}", (x1, max(20, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        ws_bom.append([
            item_no, source_filename, designator, "",
            item.get("component_class", "未知"), item.get("component_type", "未知"),
            item.get("package", "未知"), item.get("marking", "無印字"),
            item.get("estimated_spec", "未知"), item.get("possible_mpn", "待確認"),
            1, item.get("circuit_function", ""), item.get("confidence", "中"), timestamp,
        ])
        ws_bom.row_dimensions[next_row].height = 65
        for col_idx in range(1, 15):
            cell = ws_bom.cell(row=next_row, column=col_idx)
            cell.alignment = Alignment(vertical="center", wrap_text=True,
                                       horizontal="center" if col_idx in [1, 3, 5, 7, 11, 13, 14] else "left")
        if crop_path and os.path.exists(crop_path):
            try:
                xl_img = XLImage(crop_path)
                xl_img.width, xl_img.height = 80, 80
                ws_bom.add_image(xl_img, f"D{next_row}")
            except Exception:
                pass

    wb.save(excel_path)
    return combined_overview


# ==========================================
# 4. Prompt 與單張分析流程
# ==========================================
ACTIVE_ONLY_BOM_PROMPT = """
你是一位擁有20年經驗的資深硬體與 PCBA 逆向工程師，極度精通亞洲供應鏈（如 JoulWatt 傑華特、SGMICRO 聖邦微、Silergy 矽力杰、Richtek 立錡、AWINIC 艾為、Murata、Yageo）與歐美原廠（TI、ON Semi、ADI/Maxim、Diodes）的 SMD Marking Code 與通用料號。

請仔細掃描這張顯微鏡拍攝的電路板完整照片。

**【重要過濾與強制抓取規則】**：
1. **【完全忽略的被動元件】**：畫面中的「MLCC 陶瓷電容 (Capacitor)」、「貼片電阻 (Resistor)」、「可變電阻 (Potentiometer)」、「貼片磁珠 (Ferrite Bead，位號 FB 開頭)」、「0402/0603 尺寸的黑色/深灰貼片電感 (SMD Inductor)」，**請完全忽略它們，不要輸出！**
2. **【重要遮罩規則】**：若畫面中有部分零件被**純灰色色塊（帶有 SKIP 標記）**遮蔽，代表該區域已在前一張照片建檔完成，**請完全忽略被灰色色塊蓋住的元件，只解析未被遮蔽的新增區域！**
3. **【強制保留：功率電感】**：體積明顯大於一般電阻電容的**功率電感 (Power Inductor)**（如方形一體成型電感、表面印有 `1R0`、`2R2`、`4R7`、`100` 等代碼、或外露銅線繞線電感），**請務必輸出！**
4. **【強制保留：所有主動元件與小封裝二極體/LED】**：IC 晶片、**二極體（含 0603/SOD-523/SOD-323）**、電晶體 (MOSFET/BJT)、**LED（含 0402/0603）**、晶振 (Crystal)、連接器 (Connector)、開關等。

【幾何外觀、數腳位與位號一致性規則】：
- **有外伸銀色引腳（SOT 封裝）**：分別計算兩側實體銀色金屬腳數（3+2=5 腳為 `SOT-23-5`；3+3=6 腳為 `SOT-23-6`；2+1=3 腳為 `SOT-23-3`）。
- **無外伸引腳的小型方形元件（DFN / QFN / SOT-343）**：四角或四邊共 4 個金屬接點/焊盤，標註為 `DFN-4` 或 `QFN-4`，多為 **ESD 靜電保護二極體 / TVS 陣列**。
- **位號與類型一致性**：`D`/`ZD`/`ESD`/`TVS` 開頭必為二極體家族；`Q` 開頭為電晶體/MOSFET；`U` 開頭為 IC。
- JoulWatt 字頭 `JWH` 為 `JW5033`；字頭 `JWB` 為 `JW5250A`。
- 3 腳電壓監控重置 IC 優先考慮 `SGM803` 系列並列出 `NCP803 / MAX803` 替代料。

針對每一顆偵測到的**非電容/非電阻/非磁珠/非貼片電感元件**，**嚴格只輸出一個 JSON 陣列**，不要包含 ```json 標記：
[
  {
    "designator": "板子上的絲印位號（如 U1、D2、Q3、L1、J1；無標示請填「無絲印」）",
    "box_2d": [ymin, xmin, ymax, xmax],
    "component_class": "必須嚴格從以下 10 類擇一：IC, LED, capacitor, connector, crystal, diode, inductor, potentiometer, resistor, transistor",
    "component_type": "元件類型",
    "package": "封裝尺寸",
    "marking": "元件本體印字（無字請填「無印字」）",
    "estimated_spec": "推估規格",
    "possible_mpn": "首選原廠料號 | Pin-to-Pin 替代料號",
    "circuit_function": "推斷的電路功能",
    "confidence": "高 / 中 / 低"
  }
]
"""


def analyze_single_image(client, yolo_model, full_img, ts_tag, source_filename, deduplicator, dedup_cfg, excel_path, img_dir, conf_threshold=0.22, log_fn=None):
    h, w = full_img.shape[:2]
    curr_kp, curr_des = deduplicator.extract_features(full_img)
    projected_boxes, best_match = deduplicator.get_projected_history_boxes(full_img, curr_kp, curr_des)

    results = yolo_model.predict(source=full_img, imgsz=1024, conf=conf_threshold, iou=0.45, agnostic_nms=True, verbose=False)[0]
    yolo_annotated_img = full_img.copy()
    gemini_input_img = full_img.copy()

    yolo_new_counts = Counter()
    dup_count = 0
    accepted_yolo_boxes = []
    total_yolo_raw = len(results.boxes)

    for box in results.boxes:
        cls_id = int(box.cls[0].item())
        raw_cls_name = yolo_model.names[cls_id]
        conf = float(box.conf[0].item())
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        xyxy = [x1, y1, x2, y2]

        cls_name = refine_passive_class_by_color(full_img, xyxy, raw_cls_name)
        is_dup, overlap_score, _ = deduplicator.is_duplicate(xyxy, projected_boxes)

        if is_dup:
            dup_count += 1
            draw_dashed_rect_with_mask(yolo_annotated_img, x1, y1, x2, y2, label=f"SKIP(Dup:{overlap_score:.2f})")
            if dedup_cfg["mask_dup_for_gemini"] and (cls_name not in PASSIVE_CLASSES):
                cv2.rectangle(gemini_input_img, (x1, y1), (x2, y2), (128, 128, 128), -1)
                cv2.putText(gemini_input_img, "SKIP", (x1 + 2, min(y2 - 2, y1 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (240, 240, 240), 1)
            continue

        yolo_new_counts[cls_name] += 1
        accepted_yolo_boxes.append({"xyxy": xyxy, "cls_name": cls_name})
        color = (0, 255, 255) if cls_name in PASSIVE_CLASSES else (255, 200, 0)
        cv2.rectangle(yolo_annotated_img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(yolo_annotated_img, f"Y:{cls_name}({conf:.2f})", (x1, max(15, y1 - 4) if cls_name in PASSIVE_CLASSES else y2 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    dup_ratio = (dup_count / total_yolo_raw) if total_yolo_raw > 0 else 0.0
    skip_gemini = (total_yolo_raw > 0 and dup_ratio > dedup_cfg["full_dup_skip_ratio"]) or \
                  (best_match["coverage_ratio"] > dedup_cfg["full_dup_skip_ratio"] and total_yolo_raw == 0)

    gemini_active_list = []
    if not skip_gemini:
        pil_img = Image.fromarray(cv2.cvtColor(gemini_input_img, cv2.COLOR_BGR2RGB))
        components = call_multimodal_json(client, pil_img, ACTIVE_ONLY_BOM_PROMPT, CANDIDATE_MODELS, expect_list=True, log_fn=log_fn)
        if not isinstance(components, list):
            components = [components]

        new_components = []
        for c in components:
            if should_exclude_component(c):
                continue
            box = c.get("box_2d", [])
            if len(box) == 4:
                ymin, xmin, ymax, xmax = box
                gx1, gy1 = max(0, int((xmin / 1000.0) * w)), max(0, int((ymin / 1000.0) * h))
                gx2, gy2 = min(w, int((xmax / 1000.0) * w)), min(h, int((ymax / 1000.0) * h))
                g_xyxy = [gx1, gy1, gx2, gy2]
                is_g_dup, g_score, _ = deduplicator.is_duplicate(g_xyxy, projected_boxes)
                if is_g_dup:
                    draw_dashed_rect_with_mask(yolo_annotated_img, gx1, gy1, gx2, gy2, label=f"SKIP(G-Dup:{g_score:.2f})")
                    continue
                accepted_yolo_boxes.append({"xyxy": g_xyxy, "cls_name": c.get("component_class", c.get("component_type", "active"))})
            new_components.append(c)

        if dedup_cfg["enable_sot23_crop_refine"] and new_components:
            new_components = batch_refine_sot23_montage(client, full_img, new_components, CANDIDATE_MODELS, log_fn=log_fn)

        for c in new_components:
            item = enforce_field_consistency(apply_custom_marking_rules(c))
            if not should_exclude_component(item):
                gemini_active_list.append(item)

    deduplicator.register_image(source_filename, full_img.shape, curr_kp, curr_des, accepted_yolo_boxes)
    overview_bgr = save_combined_bom(
        excel_path, img_dir, yolo_model, yolo_new_counts, dup_count,
        gemini_active_list, full_img, yolo_annotated_img, ts_tag, source_filename
    )
    return overview_bgr, yolo_new_counts, dup_count, gemini_active_list, skip_gemini


# ==========================================
# 5. Streamlit 主介面
# ==========================================
st.title("🔍 PCBA 智慧辨識與 BOM 報表生成工具")
st.caption("上傳單張或多張顯微鏡照片，自動執行 YOLO 計數、SIFT 跨照片去重、Gemini 主動元件解析與雙視角網格覆核。")

with st.sidebar:
    st.header("參數設定")
    default_key = get_default_api_key()
    user_api_key = st.text_input(
        "Gemini API Key",
        type="password",
        placeholder="留空則使用系統預設 Key" if default_key else "請輸入你的 Gemini API Key",
    )
    active_api_key = user_api_key.strip() or default_key

    conf_threshold = st.slider("YOLO 信心度門檻", 0.05, 0.80, 0.22, 0.01)
    min_inliers = st.number_input("跨照片對齊最小內點數 (min_inliers)", 6, 50, 12, 1)
    dup_overlap_thresh = st.slider("重複判定重疊閾值 (dup_overlap_thresh)", 0.15, 0.80, 0.35, 0.05)
    enable_montage = st.checkbox("開啟雙視角網格拼圖覆核 (SOT/DFN/IC)", value=True)
    mask_dup = st.checkbox("送 Gemini 前遮蔽重複主動元件", value=True)

uploaded_files = st.file_uploader(
    "請拖曳或選擇 PCBA 照片（支援批次多張上傳，會自動跨照片去重）",
    type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"],
    accept_multiple_files=True,
)

if uploaded_files and st.button("🚀 開始分析", type="primary", use_container_width=True):
    if not active_api_key:
        st.error("請先在左側欄輸入 Gemini API Key（或於部署平台設定 GEMINI_API_KEY Secret）。")
        st.stop()

    try:
        yolo_model = load_yolo_model(MODEL_PATH)
    except Exception as e:
        st.error(f"YOLO 模型載入失敗：{e}")
        st.stop()

    client = genai.Client(
        api_key=active_api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )

    dedup_cfg = {
        "feature_detector": "SIFT",
        "max_features": 2500,
        "lowe_ratio": 0.75,
        "min_inliers": int(min_inliers),
        "ransac_thresh": 5.0,
        "dup_overlap_thresh": float(dup_overlap_thresh),
        "full_dup_skip_ratio": 0.85,
        "mask_dup_for_gemini": bool(mask_dup),
        "enable_sot23_crop_refine": bool(enable_montage),
    }

    deduplicator = PCBAFeatureDeduplicator(dedup_cfg)
    progress_bar = st.progress(0)
    status_box = st.empty()
    log_expander = st.expander("檢視執行紀錄 (Log)", expanded=False)
    logs = []

    def add_log(msg: str):
        logs.append(msg)
        log_expander.text("\n".join(logs[-40:]))

    overview_gallery = []
    start_time = time.time()

    with tempfile.TemporaryDirectory() as tmp_dir:
        excel_path = os.path.join(tmp_dir, "PCBA_BOM_Report.xlsx")
        img_dir = os.path.join(tmp_dir, "crops")
        os.makedirs(img_dir, exist_ok=True)

        for idx, f in enumerate(uploaded_files, start=1):
            status_box.info(f"正在分析 ({idx}/{len(uploaded_files)})：{f.name} ...")
            add_log(f"=== [{idx}/{len(uploaded_files)}] {f.name} ===")

            pil_temp = Image.open(f).convert("RGB")
            full_img = cv2.cvtColor(np.array(pil_temp), cv2.COLOR_RGB2BGR)
            enhanced_img = apply_clahe_enhancement(full_img)
            ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

            overview_bgr, y_counts, d_cnt, g_list, skipped = analyze_single_image(
                client, yolo_model, enhanced_img, ts_tag, f.name,
                deduplicator, dedup_cfg, excel_path, img_dir,
                conf_threshold=conf_threshold, log_fn=add_log,
            )

            overview_rgb = cv2.cvtColor(overview_bgr, cv2.COLOR_BGR2RGB)
            caption = f"{f.name}｜YOLO 新增 {sum(y_counts.values())} 顆｜去重 {d_cnt} 顆｜Gemini 解析 {len(g_list)} 顆"
            if skipped:
                caption += "（已自動跳過重複視野）"
            overview_gallery.append((overview_rgb, caption))
            progress_bar.progress(idx / len(uploaded_files))

        elapsed = time.time() - start_time
        status_box.success(f"全部 {len(uploaded_files)} 張照片分析完成！總耗時 {elapsed:.1f} 秒。")

        if os.path.exists(excel_path):
            with open(excel_path, "rb") as ef:
                st.download_button(
                    label="📥 下載 PCBA_BOM_Report.xlsx",
                    data=ef.read(),
                    file_name="PCBA_BOM_Report.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    use_container_width=True,
                )

    st.subheader("標註結果總覽")
    for img_rgb, cap in overview_gallery:
        st.image(img_rgb, caption=cap, use_container_width=True)