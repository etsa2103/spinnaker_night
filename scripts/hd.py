#!/usr/bin/env python3
from __future__ import annotations
import argparse, gc, math, os, time
from datetime import datetime
from typing import List, Tuple

import numpy as np
import cv2
import PySpin

# ======= Constants / defaults =======
MIN_EXP_S = 0.01         # 10 ms
MAX_EXP_S = 3.00         # 3 s
METER_TOL = 0.03
METER_ITERS = 8

# ============================= Low-level helpers =============================
def _enum_set(nm, enum_name: str, entry_name: str):
    e = PySpin.CEnumerationPtr(nm.GetNode(enum_name))
    if not PySpin.IsAvailable(e) or not PySpin.IsWritable(e):
        raise RuntimeError(f"Enum {enum_name} not available/writable")
    ent = e.GetEntryByName(entry_name)
    if not PySpin.IsAvailable(ent) or not PySpin.IsReadable(ent):
        raise RuntimeError(f"Entry {entry_name} for {enum_name} not available/readable")
    e.SetIntValue(ent.GetValue())

def _bool_set(nm, name: str, val: bool):
    n = PySpin.CBooleanPtr(nm.GetNode(name))
    if PySpin.IsAvailable(n) and PySpin.IsWritable(n): n.SetValue(bool(val))

def _float_clamp_set(nm, name: str, value: float) -> float:
    n = PySpin.CFloatPtr(nm.GetNode(name))
    if not PySpin.IsAvailable(n) or not PySpin.IsWritable(n):
        raise RuntimeError(f"Float {name} not available/writable")
    lo, hi = n.GetMin(), n.GetMax()
    v = max(lo, min(hi, value))
    n.SetValue(v)
    return v

def _set_first_available_bayer8(nm):
    for pf in ("BayerRG8","BayerGR8","BayerGB8","BayerBG8"):
        try:
            _enum_set(nm, "PixelFormat", pf)
            break
        except Exception:
            continue

def _rgb_luma(rgb8: np.ndarray) -> np.ndarray:
    r = rgb8[...,0].astype(np.float32)
    g = rgb8[...,1].astype(np.float32)
    b = rgb8[...,2].astype(np.float32)
    return 0.2126*r + 0.7152*g + 0.0722*b

def _brightness_to_target_luma(brightness_0_100: int) -> float:
    b = max(0, min(100, int(brightness_0_100)))
    # map 0..100 -> ~0.10..0.85 mean luma
    return 0.10 + (0.85 - 0.10) * (b / 100.0)

# ============================= Camera setup =============================
def configure_night(cam: PySpin.CameraPtr, nm):
    s = cam.GetTLStreamNodeMap()
    try:
        sbhm = PySpin.CEnumerationPtr(s.GetNode("StreamBufferHandlingMode"))
        if PySpin.IsAvailable(sbhm) and PySpin.IsWritable(sbhm):
            newest = sbhm.GetEntryByName("NewestOnly")
            if PySpin.IsAvailable(newest) and newest.IsReadable():
                sbhm.SetIntValue(newest.GetValue())
    except Exception:
        pass
    
    # Set pixel format & auto modes
    try: _set_first_available_bayer8(nm)
    except Exception: pass
    for k in ("ExposureAuto","GainAuto","BalanceWhiteAuto"):
        try: _enum_set(nm, k, "Off")
        except Exception: pass
        
    # Set acquisition mode to SingleFrame
    try: 
        _enum_set(nm, "AcquisitionMode", "SingleFrame")
        _bool_set(nm, "AcquisitionFrameRateEnable", False)
    except Exception: pass

    # Setup software trigger
    for k, v in (
        ("TriggerMode", "On"),
        ("TriggerSelector", "FrameStart"),
        ("TriggerSource", "Software"),
        ("TriggerActivation", "RisingEdge"),
    ):
        try:
            _enum_set(nm, k, v)
        except Exception:
            pass
        
    return

def configure_day(cam: PySpin.CameraPtr, nm):    
    try:
        _enum_set(nm, "TriggerMode", "Off")
        _enum_set(nm, "AcquisitionMode", "Continuous")
        _bool_set(nm, "AcquisitionFrameRateEnable", True)
    except Exception:
        pass
        
    return

#============================================= Custom Auto Exposure ==============================================
def auto_meter_all(cam, exp, gain, gamma, learning_rate,
                   target_luma=0.40, tol=METER_TOL, max_iters=METER_ITERS):
    nm = cam.GetNodeMap()
    trig = PySpin.CCommandPtr(nm.GetNode("TriggerSoftware"))
    if not (PySpin.IsAvailable(trig) and PySpin.IsWritable(trig)):
        raise RuntimeError("TriggerSoftware not available")

    ip = PySpin.ImageProcessor()
    algo = getattr(PySpin, "SPINNAKER_COLOR_PROCESSING_ALGORITHM_HQ_LINEAR", None) \
        or getattr(PySpin, "HQ_LINEAR", None)
    if algo:
        ip.SetColorProcessing(algo)

    for i in range(max_iters):
        _float_clamp_set(nm, "ExposureTime", exp * 1e6)
        _float_clamp_set(nm, "Gain", gain)
        _float_clamp_set(nm, "Gamma", gamma)

        time.sleep(0.05)
        img = conv = None
        cam.BeginAcquisition()
        try:
            trig.Execute()
            timeout = int(exp * 1000 * 2.0 + 1000)  # allow long exposures
            img = cam.GetNextImage(timeout)
            if img.IsIncomplete():
                img.Release()
                continue
            conv = ip.Convert(img, PySpin.PixelFormat_RGB8)
            mean = float((_rgb_luma(conv.GetNDArray()) / 255.0).mean())
        finally:
            if img: img.Release()
            if conv: conv.Release()
            cam.EndAcquisition()

        err = mean - target_luma
        if abs(err) <= tol:
            print(f"[auto_all] Converged exp={exp:.3f}s gain={gain:.2f} gamma={gamma:.2f} mean={mean:.3f}")
            return exp, gain, gamma

        ratio = target_luma / (mean + 1e-6)  # avoid div0

        # Adjust exposure proportionally within limits
        
        if MIN_EXP_S < exp < MAX_EXP_S:
            exp = np.clip(exp * ratio ** learning_rate, MIN_EXP_S, MAX_EXP_S)
        else:
            # Exposure at limit, fall back to gain scaling
            if 0.5 < gain < 47:
                gain = np.clip(gain * ratio ** learning_rate, 0.5, 47)
            else:
                # Last resort: tweak gamma
                gamma = max(0.25, min(1.5, gamma * (1.0/(ratio**learning_rate))))

        print(f"[auto_all] iter={i} -> exp={exp:.3f}s gain={gain:.2f} gamma={gamma:.2f} mean={mean:.3f} target={target_luma:.3f}")

    return exp, gain, gamma
# ============================= HDR capture + fuse =============================
def _hdr_brackets(base: float, stops: int) -> Tuple[List[float], List[int]]:
    evs = [-1,0,1] if stops <= 3 else [-2,-1,0,1,2]
    base = max(MIN_EXP_S, min(MAX_EXP_S, base))
    exps = [max(MIN_EXP_S, min(MAX_EXP_S, base * (2.0 ** ev))) for ev in evs]
    out_e, out_ev, seen = [], [], set()
    for e, ev in zip(exps, evs):
        k = round(e, 4)
        if k not in seen: out_e.append(e); out_ev.append(ev); seen.add(k)
    return out_e, out_ev

def capture_hdr_and_fuse(
    cam: PySpin.CameraPtr,
    stops: int,
    out_dir: str,
    fused_out: str,
    exp: float,
    gain: float,
    gamma: float,
    learning_rate: float,
    brightness: int = 30
) -> None:
    # Setup
    cam.Init()
    nm = cam.GetNodeMap()
    configure_night(cam, nm)
    
    # Set exposure
    target_luma = _brightness_to_target_luma(brightness)
    exp, gain, gamma = auto_meter_all(cam, exp, gain, gamma, learning_rate, target_luma=target_luma)
        
    # Make sure we are not already streaming
    try:
        if cam.IsStreaming():
            cam.EndAcquisition()
    except Exception:
        pass
    
    # Check if trigger is available
    trig = PySpin.CCommandPtr(nm.GetNode("TriggerSoftware"))
    if not (PySpin.IsAvailable(trig) and PySpin.IsWritable(trig)):
        raise RuntimeError("TriggerSoftware not available for auto-meter")
    
    # Image processor for debayer (All ChatGPT)
    ip = PySpin.ImageProcessor()
    algo = getattr(PySpin, "SPINNAKER_COLOR_PROCESSING_ALGORITHM_HQ_LINEAR", None) or getattr(PySpin, "HQ_LINEAR", None)
    if algo is not None:
        try: ip.SetColorProcessing(algo)
        except Exception: pass
    
    # Build exposure sequence
    exps, evs = _hdr_brackets(exp, stops)
    os.makedirs(out_dir, exist_ok=True)
    frames: List[np.ndarray] = []
    # --- Bracket capture loop ---
    for i, exp in enumerate(exps):
        exp = max(MIN_EXP_S, min(MAX_EXP_S, float(exp)))
        _float_clamp_set(nm, "ExposureTime", exp * 1e6)

        # small settle time after changing exposure
        time.sleep(min(0.3, max(0.05, exp * 0.10)))

        timeout_ms = int(math.ceil(exp * 1000 * 4.0 + 8000))
        out_name = os.path.join(out_dir, f"bracket_ev{evs[i]:+d}_{int(round(exp * 1000))}ms.tiff")

        got = False
        for attempt in range(3):  # retry a couple times for transient hiccups
            img = None
            conv = None
            cam.BeginAcquisition()
            try:
                trig.Execute()
                img = cam.GetNextImage(timeout_ms)
                if img.IsIncomplete():
                    # release and retry
                    try:
                        img.Release()
                    except Exception:
                        pass
                    img = None
                    time.sleep(0.08)
                    continue

                # ---- convert WHILE acquisition is active (prevents -1013) ----
                conv = ip.Convert(img, PySpin.PixelFormat_RGB8)
                rgb = conv.GetNDArray().copy()
                got = True
            finally:
                # release buffers BEFORE ending acquisition
                try:
                    if img is not None:
                        img.Release()
                except Exception:
                    pass
                try:
                    if conv is not None:
                        conv.Release()
                except Exception:
                    pass
                try:
                    cam.EndAcquisition()
                except Exception:
                    pass

            if got:
                frames.append(rgb)
                if not cv2.imwrite(out_name, rgb[..., ::-1]):  # cv2 expects BGR
                    raise RuntimeError("cv2.imwrite failed")
                print(f"[ok] saved {out_name}")
                break

        if not got:
            raise RuntimeError(f"Failed HDR image at EV {evs[i]} (exp={exp:.3f}s)")

    if len(frames) == 0:
        raise RuntimeError("No HDR frames captured; cannot fuse")

    # --- Global Reinhard-like fuse + gamma ---
    rad = None
    gamma_reinhard = 1.5
    for f, e in zip(frames, exps):
        f32 = f.astype(np.float32) / 255.0
        e = max(MIN_EXP_S, min(MAX_EXP_S, float(e)))
        contrib = f32 / e
        rad = contrib if rad is None else (rad + contrib)
    rad /= len(frames)

    tm = rad / (1.0 + rad)
    if gamma_reinhard and gamma_reinhard > 0:
        tm = np.clip(tm, 0.0, 1.0) ** (1.0 / gamma_reinhard)
    fused8 = (np.clip(tm, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    
    #new_fused_out = fused_out + f".exp{exp:.2f}s.gain{gain:.1f}.gamma{gamma:.2f}.png"

    if not cv2.imwrite(fused_out, fused8[..., ::-1]):
        raise RuntimeError(f"cv2.imwrite failed for {fused_out}")
    print(f"[ok] HDR fused image saved: {fused_out}")

    # free memory
    frames.clear()
    configure_day(cam, nm)


# ============================= System / CLI =============================
def pick_camera(system: PySpin.System) -> PySpin.CameraPtr:
    cams = system.GetCameras()
    if cams.GetSize() == 0:
        cams.Clear()
        raise RuntimeError("No cameras detected")
    cam = cams.GetByIndex(0)
    cams.Clear()
    return cam

def main():
    pass

if __name__ == "__main__":
    main()
