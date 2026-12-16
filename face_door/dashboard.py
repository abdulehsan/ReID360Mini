"""Operator console for the local face-door monitor."""

from base64 import b64encode
from html import escape
import logging
from threading import Event, Lock, Thread

import cv2
import gradio as gr
from matplotlib.figure import Figure

from .controller import LEAVE_CM, NEAR_CM


CSS = """
:root {
    --fd-bg: #0b0c0e;
    --fd-surface: #121417;
    --fd-surface-2: #171a1f;
    --fd-border: #23272f;
    --fd-border-strong: #323844;
    --fd-text: #f3f4f6;
    --fd-muted: #9aa2ae;
    --fd-dim: #646d7a;
    --fd-green: #22c55e;
    --fd-red: #ef4444;
    --fd-amber: #f59e0b;
    --fd-mono: "JetBrains Mono", "Cascadia Mono", Consolas, monospace;
}
html, body, .gradio-container {
    background: var(--fd-bg) !important;
    color: var(--fd-text) !important;
    color-scheme: dark;
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif !important;
}
footer { display: none !important; }
#face-door { max-width: 1180px; margin: 14px auto 28px; gap: 14px; padding: 0 8px; }
.door-topbar {
    display: flex; justify-content: space-between; align-items: center; gap: 16px;
    padding: 4px 2px 14px; border-bottom: 1px solid var(--fd-border);
}
.door-brand { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.door-brand h1 {
    margin: 0; font-size: 20px; font-weight: 650; letter-spacing: -0.025em; color: var(--fd-text);
}
.door-brand .door-sub {
    font-family: var(--fd-mono); font-size: 11px; color: var(--fd-dim);
    text-transform: uppercase; letter-spacing: 0.08em;
}
.door-chips { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.chip {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 9px; border-radius: 5px; font-family: var(--fd-mono);
    font-size: 11px; font-weight: 500; letter-spacing: 0.02em;
    background: var(--fd-surface); border: 1px solid var(--fd-border); color: var(--fd-muted);
}
.chip .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--fd-dim); }
.chip.is-live .dot { background: var(--fd-green); }
.chip.is-sim .dot { background: var(--fd-amber); }
.chip.is-gpu { color: var(--fd-text); border-color: var(--fd-border-strong); }

#face-door .tab-nav { border-bottom: 1px solid var(--fd-border) !important; gap: 4px; }
#face-door [role=tab] {
    font-size: 13px !important; font-weight: 550 !important; min-height: 38px;
    padding: 6px 14px !important; color: var(--fd-muted) !important;
    border-radius: 6px 6px 0 0 !important; background: transparent !important;
}
#face-door [role=tab][aria-selected=true] {
    color: var(--fd-text) !important; border-color: var(--fd-text) !important;
}
#face-door :focus-visible { outline: 2px solid #cbd5e1; outline-offset: 2px; }

#door-monitor { align-items: start; gap: 16px; }
.monitor {
    aspect-ratio: 16 / 9; background: #07080a; position: relative;
    display: grid; place-items: center; border-radius: 8px; overflow: hidden;
    border: 1px solid var(--fd-border);
}
.monitor.is-known { border-color: rgba(34, 197, 94, 0.55); }
.monitor.is-unknown, .monitor.is-fault { border-color: rgba(239, 68, 68, 0.55); }
.monitor.is-multiple { border-color: rgba(245, 158, 11, 0.55); }
.monitor.is-idle::before {
    content: ""; position: absolute; inset: 18px; pointer-events: none;
    border: 1px dashed rgba(148, 163, 184, 0.14); border-radius: 4px;
}
.monitor-tag {
    position: absolute; left: 12px; top: 12px; z-index: 2;
    display: inline-flex; align-items: center; gap: 7px;
    padding: 4px 9px; border-radius: 4px;
    background: rgba(11, 12, 14, 0.86); border: 1px solid var(--fd-border-strong);
    color: var(--fd-text); font-family: var(--fd-mono); font-size: 11px;
    letter-spacing: 0.04em; text-transform: uppercase;
}
.monitor-tag .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--fd-dim); }
.monitor.is-known .monitor-tag .dot { background: var(--fd-green); }
.monitor.is-unknown .monitor-tag .dot, .monitor.is-fault .monitor-tag .dot { background: var(--fd-red); }
.monitor.is-multiple .monitor-tag .dot, .monitor.is-look .monitor-tag .dot { background: var(--fd-amber); }
.monitor-empty { text-align: center; padding: 20px; color: var(--fd-dim); }
.monitor-empty strong {
    display: block; color: var(--fd-muted); font-size: 14px; font-weight: 600;
    letter-spacing: 0.04em; text-transform: uppercase; font-family: var(--fd-mono);
    margin-bottom: 6px;
}
.monitor-empty span { font-size: 13px; }
.monitor img { width: 100%; height: 100%; object-fit: contain; display: block; }
.enroll-preview .monitor { max-height: 250px; margin-bottom: 10px; }

.card {
    background: var(--fd-surface); border: 1px solid var(--fd-border);
    border-radius: 8px; padding: 14px 15px; color: var(--fd-text);
}
.card + .card { margin-top: 12px; }
.card-head {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    font-size: 11px; font-weight: 650; text-transform: uppercase;
    letter-spacing: 0.07em; color: var(--fd-muted);
}
.card-meta { font-family: var(--fd-mono); font-size: 11px; font-weight: 500; color: var(--fd-dim); text-transform: none; letter-spacing: 0; }

.sensor-reading {
    color: var(--fd-text); margin: 10px 0 8px; font-family: var(--fd-mono);
    font-size: 28px; line-height: 1.1; font-weight: 650; font-variant-numeric: tabular-nums;
}
.sensor-reading.fault { color: #fca5a5; font-size: 17px; font-family: inherit; }
.range-wrap { margin: 8px 0 10px; }
.range-track {
    position: relative; height: 6px; border-radius: 3px;
    background: #1c2026; overflow: visible;
}
.range-fill {
    height: 100%; border-radius: 3px; background: #64748b; transition: width 0.15s ease;
}
.range-fill.is-near { background: var(--fd-green); }
.range-fill.is-band { background: var(--fd-amber); }
.range-mark {
    position: absolute; top: -3px; bottom: -3px; width: 2px;
    background: var(--fd-text); opacity: 0.7;
}
.range-scale {
    display: flex; justify-content: space-between; margin-top: 4px;
    font-family: var(--fd-mono); font-size: 10px; color: var(--fd-dim);
}
.sensor-detail { color: var(--fd-muted); font-size: 12px; line-height: 1.45; margin: 4px 0 0; }
.sensor-packet {
    margin: 8px 0 0; padding-top: 8px; border-top: 1px solid var(--fd-border);
    display: flex; justify-content: space-between; align-items: center;
    font-family: var(--fd-mono); font-size: 11px; color: var(--fd-dim);
}
.sensor-packet code { color: var(--fd-text); background: var(--fd-surface-2); padding: 2px 6px; border-radius: 4px; }

.led-row { display: inline-flex; align-items: center; gap: 10px; }
.led {
    display: inline-flex; align-items: center; gap: 5px;
    font-family: var(--fd-mono); font-size: 10px; color: var(--fd-dim);
    text-transform: uppercase; letter-spacing: 0.05em;
}
.led::before {
    content: ""; width: 7px; height: 7px; border-radius: 50%;
    background: #272b33; border: 1px solid #39404d;
}
.led.on-green { color: #86efac; }
.led.on-green::before { background: var(--fd-green); border-color: #86efac; }
.led.on-red { color: #fca5a5; }
.led.on-red::before { background: var(--fd-red); border-color: #fca5a5; }

.lcd-bezel {
    margin-top: 10px; padding: 6px; border-radius: 6px;
    background: #080a0c; border: 1px solid #262b33;
}
.lcd {
    background: #0c1811; border: 1px solid #1d3527; border-radius: 4px;
    padding: 10px 12px; color: #86efac; min-height: 60px;
    font: 600 15px/1.45 var(--fd-mono); letter-spacing: 0.06em;
    box-shadow: inset 0 1px 6px rgba(0, 0, 0, 0.55);
    white-space: pre; overflow-x: auto;
}
.metrics {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0 14px; margin: 12px 0 0;
}
.metrics div { border-top: 1px solid var(--fd-border); padding: 8px 0; }
.metrics dt {
    color: var(--fd-dim); font-size: 11px; text-transform: uppercase;
    letter-spacing: 0.05em; font-weight: 550;
}
.metrics dd {
    color: var(--fd-text); margin: 3px 0 0; font-family: var(--fd-mono);
    font-size: 13px; font-weight: 600; font-variant-numeric: tabular-nums;
    overflow-wrap: anywhere;
}

.pin-warning {
    background: rgba(239, 68, 68, 0.1); border: 1px solid rgba(239, 68, 68, 0.35);
    color: #fca5a5; border-radius: 6px; padding: 10px 12px; font-size: 12.5px; margin-bottom: 10px;
}
.pin-warning code { font-family: var(--fd-mono); color: #fecaca; }
.progress-box {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 8px 10px; border-radius: 6px; background: var(--fd-surface-2);
    border: 1px solid var(--fd-border); font-family: var(--fd-mono); font-size: 12px;
    color: var(--fd-muted);
}
.progress-bar { flex: 1; height: 5px; background: #23272f; border-radius: 3px; overflow: hidden; }
.progress-bar > span { display: block; height: 100%; background: var(--fd-green); transition: width 0.15s ease; }

#enroll-grid { align-items: start; gap: 16px; }
@media (max-width: 760px) {
    #face-door { margin: 8px auto; }
    #door-status { order: -1; }
}
"""


def theme():
    colors = {
        "body_background_fill": "#0b0c0e",
        "body_text_color": "#f3f4f6",
        "body_text_color_subdued": "#9aa2ae",
        "background_fill_primary": "#121417",
        "background_fill_secondary": "#171a1f",
        "border_color_primary": "#23272f",
        "border_color_accent": "#4b5563",
        "block_background_fill": "#121417",
        "block_border_color": "#23272f",
        "block_label_text_color": "#9aa2ae",
        "block_label_background_fill": "#171a1f",
        "block_title_text_color": "#d1d5db",
        "accordion_text_color": "#d1d5db",
        "panel_background_fill": "#121417",
        "input_background_fill": "#0e1013",
        "input_background_fill_focus": "#12151a",
        "input_border_color": "#2a303a",
        "input_border_color_focus": "#64748b",
        "input_placeholder_color": "#646d7a",
        "table_even_background_fill": "#121417",
        "table_odd_background_fill": "#16191e",
        "table_border_color": "#23272f",
        "table_text_color": "#e5e7eb",
        "button_primary_background_fill": "#f3f4f6",
        "button_primary_background_fill_hover": "#ffffff",
        "button_primary_text_color": "#0b0c0e",
        "button_primary_text_color_hover": "#0b0c0e",
        "button_secondary_background_fill": "#171a1f",
        "button_secondary_background_fill_hover": "#21262e",
        "button_secondary_border_color": "#2e3440",
        "button_secondary_text_color": "#e5e7eb",
        "button_secondary_text_color_hover": "#ffffff",
        "button_cancel_background_fill": "#2a1416",
        "button_cancel_background_fill_hover": "#3d1a1d",
        "button_cancel_border_color": "#5c2529",
        "button_cancel_text_color": "#fca5a5",
        "button_cancel_text_color_hover": "#fecaca",
        "error_background_fill": "#2a1416",
        "error_text_color": "#fca5a5",
    }
    layout = {
        "block_border_width": "1px",
        "block_radius": "8px",
        "block_shadow": "none",
        "input_radius": "6px",
        "button_large_radius": "6px",
        "button_small_radius": "5px",
    }
    return gr.themes.Base(primary_hue="neutral", neutral_hue="slate").set(
        **layout, **colors, **{f"{name}_dark": color for name, color in colors.items()})


def figures(hourly, scores):
    figure = Figure(figsize=(10.5, 3.1), layout="constrained", facecolor="#121417")
    counts, similarity = figure.subplots(1, 2)
    palette = {
        "KNOWN": "#22c55e",
        "UNKNOWN": "#ef4444",
        "NO_FACE": "#64748b",
        "MULTIPLE_FACES": "#f59e0b",
        "CAMERA_ERROR": "#f97316",
        "SENSOR_ERROR": "#fb923c",
        "OFFLINE": "#94a3b8",
    }
    hours = sorted({hour for hour, _, _ in hourly})
    bottom = [0] * len(hours)
    for decision in sorted({decision for _, decision, _ in hourly}):
        index = {hour: count for hour, state, count in hourly if state == decision}
        values = [index.get(hour, 0) for hour in hours]
        counts.bar([hour[5:] for hour in hours], values, bottom=bottom, label=decision,
                   color=palette.get(decision, "#38bdf8"), width=0.65)
        bottom = [old + new for old, new in zip(bottom, values)]
    if hours:
        counts.legend(fontsize=7.5, frameon=True, edgecolor="#23272f")
        counts.tick_params(axis="x", labelrotation=35, labelsize=7.5)
    if scores:
        similarity.barh([name for name, _ in scores], [score for _, score in scores],
                        color="#22c55e", height=0.55)
    counts.set_title("Decisions per hour (24h UTC)", fontsize=10, fontweight="semibold", loc="left", pad=8)
    similarity.set_title("Average match score", fontsize=10, fontweight="semibold", loc="left", pad=8)
    similarity.set_xlim(0, 1)
    for axis, data in ((counts, hourly), (similarity, scores)):
        axis.set_facecolor("#121417")
        axis.grid(axis="y" if axis is counts else "x", color="#23272f", linestyle="--", linewidth=0.7)
        axis.set_axisbelow(True)
        axis.tick_params(colors="#9aa2ae", labelsize=8)
        axis.title.set_color("#f3f4f6")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_color("#2a303a")
        axis.spines["bottom"].set_color("#2a303a")
        if axis.get_legend():
            axis.get_legend().get_frame().set_facecolor("#171a1f")
            for label in axis.get_legend().get_texts():
                label.set_color("#d1d5db")
        if not data:
            axis.text(.5, .5, "No events recorded", transform=axis.transAxes,
                      ha="center", va="center", color="#646d7a", fontsize=9)
    return figure


def sensor_panel(port, distance, error, packet, age):
    fault = distance is None
    if port is None:
        reading = f"{distance:.1f} cm" if distance is not None else "Waiting for simulation"
        detail = "Simulated distance. Start with --com-port auto to read the Uno."
    elif error or packet is None:
        if error and error != "Waiting for Arduino":
            if packet is not None:
                reading = "Readings interrupted"
            elif error == "Arduino stopped reporting distance":
                reading = "No distance packets"
            else:
                reading = "Serial connection error"
            detail = f"{error}. Check the USB connection and COM port, and close Serial Monitor."
        else:
            reading = "Waiting for readings"
            detail = "Waiting for the first distance packet from the Uno."
        fault = True
    elif distance is None:
        reading = "No valid distance"
        detail = ("No echo or object outside 2–400 cm. Point the sensor at a wall about 1 m away."
                  if packet.strip() == "D ERR" else "The Uno sent an invalid distance.")
    else:
        reading = f"{distance:.1f} cm"
        if distance < NEAR_CM:
            detail = f"Within the {NEAR_CM} cm trigger distance."
        elif distance < LEAVE_CM:
            detail = f"Between trigger and reset. Step back to {LEAVE_CM} cm to reset."
        else:
            detail = f"Clear. Move closer than {NEAR_CM} cm to trigger."
    source = f"{port} · 115200" if port else "Simulation"
    quality = " fault" if fault else ""
    range_html = ""
    if not fault and distance is not None:
        max_cm = 150.0
        pct = min(100.0, max(0.0, distance / max_cm * 100.0))
        mark_pct = NEAR_CM / max_cm * 100.0
        band = " is-near" if distance < NEAR_CM else " is-band" if distance < LEAVE_CM else ""
        range_html = (
            f'<div class="range-wrap">'
            f'<div class="range-track"><div class="range-fill{band}" style="width:{pct:.1f}%"></div>'
            f'<div class="range-mark" style="left:{mark_pct:.1f}%" title="Trigger {NEAR_CM} cm"></div></div>'
            f'<div class="range-scale"><span>0 cm</span><span>{NEAR_CM} cm trigger</span><span>150+ cm</span></div>'
            f'</div>'
        )
    last_packet = ""
    if packet is not None:
        when = "just now" if age < 1 else f"{int(age)} s ago"
        last_packet = f'<div class="sensor-packet"><span>Last packet <code>{escape(packet)}</code></span><span>{when}</span></div>'
    return (
        f'<section class="card">'
        f'<header class="card-head"><span>Ultrasonic sensor</span>'
        f'<span class="card-meta">{escape(source)}</span></header>'
        f'<p class="sensor-reading{quality}">{escape(reading)}</p>'
        f'{range_html}'
        f'<p class="sensor-detail">{escape(detail)}</p>{last_packet}</section>'
    )


def annotate_preview(frame, state, result, faces):
    height, width = frame.shape[:2]
    scale = 640 / width if width > 640 else 1.0
    if scale < 1.0:
        small = cv2.resize(frame, (640, max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    elif faces:
        small = frame.copy()
    else:
        return frame
    if not faces:
        return small
    colors = {
        "KNOWN": (94, 197, 34),
        "UNKNOWN": (68, 68, 239),
        "MULTIPLE": (11, 158, 245),
    }
    color = colors.get(state, (203, 213, 225))
    label = (f"{result.match.name} · {result.score:.2f}" if state == "KNOWN" and result and result.match
             else "UNKNOWN" if state == "UNKNOWN"
             else "ONE FACE ONLY" if state == "MULTIPLE"
             else "SCANNING")
    sh, sw = small.shape[:2]
    for idx, face in enumerate(faces):
        left, top, right, bottom = [round(coord * scale) for coord in face.box]
        left, top = max(0, min(sw - 1, left)), max(0, min(sh - 1, top))
        right, bottom = max(0, min(sw - 1, right)), max(0, min(sh - 1, bottom))
        cv2.rectangle(small, (left, top), (right, bottom), color, 2)
        if idx == 0:
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            tag_top = max(0, top - th - 10) if top >= th + 10 else top
            cv2.rectangle(small, (left, tag_top), (min(sw - 1, left + tw + 12), min(sh - 1, tag_top + th + 10)),
                          color, -1)
            cv2.putText(small, label, (left + 6, min(sh - 4, tag_top + th + 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (11, 12, 14), 1, cv2.LINE_AA)
    return small


def format_events(events):
    rows = []
    for when, decision, pid, name, score, distance, elapsed_ms, source in events:
        rows.append([
            when.replace("T", " ").removesuffix("+00:00"),
            decision,
            pid if pid is not None else "",
            name or "",
            f"{score:.3f}" if score is not None else "",
            f"{distance:.1f}" if distance is not None else "",
            f"{elapsed_ms:.0f}" if elapsed_ms is not None else "",
            source,
        ])
    return rows


def build(door):
    cached_frame, cached_key, cached_preview = None, None, None
    frame_revision = 0
    preview_lock = Lock()

    def to_bgr(image):
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image is not None else None

    def refresh(previous):
        nonlocal cached_frame, cached_key, cached_preview, frame_revision
        (frame, state, distance, (first, second, led), result, elapsed, error,
         count, required, packet, received, faces) = door.view()
        person = result.match if result else None
        badge = {
            "KNOWN": f"GRANTED · {person.name}" if person else "GRANTED",
            "UNKNOWN": "UNKNOWN PERSON",
            "MULTIPLE": "ONE FACE ONLY",
            "NO_FACE": "NO FACE FOUND",
            "LOOK": "SCANNING",
            "READY": "STANDBY",
            "CAMERA_ERROR": "CAMERA FAULT",
            "SENSOR_ERROR": "SENSOR FAULT",
            "OFFLINE": "ARDUINO OFFLINE",
        }.get(state, state)
        render_key = (state, len(faces), person.id if person else None)
        with preview_lock:
            if frame is not cached_frame or render_key != cached_key:
                cached_frame, cached_key, cached_preview = frame, render_key, None
                frame_revision += 1
                if frame is not None:
                    small = annotate_preview(frame, state, result, faces)
                    ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 78])
                    if ok:
                        cached_preview = b64encode(encoded).decode()
                    else:
                        cached_frame = cached_key = None
            image, revision = cached_preview, frame_revision
        if image:
            preview = f'<img alt="Door camera frame" src="data:image/jpeg;base64,{image}">'
        else:
            camera_state, hint = {
                "READY": ("Camera standby", "Activates automatically below 60 cm."),
                "LOOK": ("Opening camera", "Waiting for the first frame."),
                "OFFLINE": ("Camera standby", "Waiting for Arduino connection."),
                "SENSOR_ERROR": ("Camera standby", "Waiting for a valid sonar reading."),
                "CAMERA_ERROR": ("Camera unavailable", "Check the webcam connection."),
            }.get(state, ("Waiting for camera", "No frame available."))
            preview = f'<div class="monitor-empty"><strong>{camera_state}</strong><span>{hint}</span></div>'
        state_cls = {
            "KNOWN": " is-known",
            "UNKNOWN": " is-unknown",
            "MULTIPLE": " is-multiple",
            "LOOK": " is-look",
            "NO_FACE": " is-fault",
            "CAMERA_ERROR": " is-fault",
            "SENSOR_ERROR": " is-fault",
            "OFFLINE": " is-fault",
        }.get(state, "")
        green_cls = " on-green" if led == "G" else ""
        red_cls = " on-red" if led == "R" else ""
        row1 = first.ljust(16)[:16]
        row2 = second.ljust(16)[:16]
        values = [
            ("Identity", person.name if person else "—"),
            ("Person ID", f"#{person.id}" if person else "—"),
            ("Similarity", f"{result.score:.3f}" if result and result.score is not None else "—"),
            ("Latency", f"{elapsed:.0f} ms" if elapsed is not None else "—"),
            ("Threshold", f"{door.threshold:.2f}"),
            ("State", state),
        ]
        details = "".join(f"<div><dt>{label}</dt><dd>{escape(str(value))}</dd></div>" for label, value in values)
        panel = sensor_panel(door.board.port if door.board else None, distance, error, packet,
                             door.clock() - received if received is not None else 0)
        panel += (
            f'<section class="card">'
            f'<header class="card-head"><span>Arduino output</span>'
            f'<span class="led-row"><span class="led{green_cls}">GRN</span>'
            f'<span class="led{red_cls}">RED</span></span></header>'
            f'<div class="lcd-bezel"><div class="lcd">{escape(row1)}\n{escape(row2)}</div></div>'
            f'<dl class="metrics">{details}</dl></section>'
        )
        unknown = state == "UNKNOWN"
        monitor_class = f"monitor{state_cls}" if image else f"monitor is-idle{state_cls}"
        monitor_html = (
            f'<div class="{monitor_class}">'
            f'<span class="monitor-tag"><span class="dot"></span>{escape(badge)}</span>'
            f'{preview}</div>'
        )
        enroll_html = f'<div class="enroll-preview">{monitor_html}</div>' if unknown else ""
        pct = (count / required * 100.0) if required else 0.0
        progress_text = f"{count} / {required} frames" if required else "0 frames"
        progress_html = (
            f'<div class="progress-box"><span>Enrollment progress</span>'
            f'<div class="progress-bar"><span style="width:{pct:.0f}%"></span></div>'
            f'<span>{progress_text}</span></div>'
        )
        preview_key = (revision, None if image else state, badge)
        keys = (preview_key, preview_key if unknown else None, panel, unknown, progress_html, unknown)
        values = (monitor_html, enroll_html, panel, gr.Group(visible=unknown), progress_html, gr.Button(visible=unknown))
        return (*[value if key != old else gr.skip() for value, key, old in zip(values, keys, previous)],
                keys)

    def report(seen):
        events, hourly, scores = door.store.report()
        choices = [(f"{name} (ID {pid})", pid) for pid, name in door.store.people()]
        snapshot = repr((events, hourly, scores, choices))
        if snapshot == seen:
            return (gr.skip(),) * 4
        dropdown = gr.Dropdown(choices=choices, value=None) if not choices else gr.Dropdown(choices=choices)
        return format_events(events), figures(hourly, scores), dropdown, snapshot

    def act(action, *args):
        try:
            return action(*args)
        except (ValueError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def arrive(image, previous):
        door.simulate(30, to_bgr(image), clear_frame=image is None)
        door.step()
        return refresh(previous)

    def leave(previous):
        door.simulate(100)
        door.step()
        return refresh(previous)

    def begin(pin, name, count):
        act(door.begin_enrollment, pin or "", name or "", int(count))
        return "Enrollment started. Capture distinct frames one at a time."

    def capture(pin, image):
        result = act(door.capture, pin or "", to_bgr(image))
        return result, ("" if result.startswith("Enrolled ") else gr.skip())

    def remove(pin, pid, confirmed):
        if pid is None or not confirmed:
            raise gr.Error("Select a person and confirm deletion")
        act(door.delete, pin or "", int(pid))
        return "Person deleted", False, None

    with gr.Blocks(title="Face Door · Access Console", analytics_enabled=False, delete_cache=(3600, 3600)) as app:
        with gr.Column(elem_id="face-door"):
            is_arduino = door.board is not None
            is_gpu = getattr(door.engine, "provider", None) == "CUDAExecutionProvider"
            mode_chip = (f'<span class="chip is-live"><span class="dot"></span>UNO · {escape(door.board.port)}</span>'
                         if is_arduino else '<span class="chip is-sim"><span class="dot"></span>SIMULATION</span>')
            gpu_chip = ('<span class="chip is-gpu">CUDA · GPU</span>'
                        if is_gpu else '<span class="chip">ONNX · CPU</span>')
            gr.HTML(
                f'<header class="door-topbar">'
                f'<div class="door-brand"><h1>Face Door</h1><span class="door-sub">AI-316 · Local Access Console</span></div>'
                f'<div class="door-chips">{mode_chip}{gpu_chip}</div></header>'
            )
            with gr.Tabs() as tabs:
                with gr.Tab("Monitor", id="monitor"):
                    with gr.Row(elem_id="door-monitor"):
                        with gr.Column(scale=7, min_width=320):
                            preview = gr.HTML()
                            if not is_arduino:
                                with gr.Row():
                                    near = gr.Button("Simulate approach", variant="primary")
                                    far = gr.Button("Simulate leaving", variant="secondary")
                                with gr.Accordion("Test image override", open=False):
                                    image = gr.Image(type="numpy", label="Upload photo (leave empty for live webcam)",
                                                     sources=["upload"], height=150)
                            else:
                                image = gr.Image(visible=False, type="numpy")
                        with gr.Column(scale=4, min_width=290, elem_id="door-status"):
                            status = gr.HTML()
                            enroll_link = gr.Button("Enroll unknown person →", variant="primary", visible=False)
                with gr.Tab("Enrollment", id="enrollment") as enrollment_tab:
                    if not door.pin:
                        gr.HTML('<div class="pin-warning">Admin PIN is not configured. Restart with '
                                '<code>FACE_DOOR_ADMIN_PIN</code> set to enable enrollment and deletion.</div>')
                    with gr.Row(elem_id="enroll-grid"):
                        with gr.Column(scale=7, min_width=320):
                            gr.Markdown("Live enrollment activates automatically when an **unknown face** is detected.")
                            with gr.Group(visible=False) as form:
                                enroll_preview = gr.HTML()
                                collected = gr.HTML()
                                with gr.Row():
                                    name = gr.Textbox(label="Full name", placeholder="e.g. Abdullah Ehsan")
                                    count = gr.Slider(5, 10, value=5, step=1, label="Samples")
                                with gr.Row():
                                    start = gr.Button("Start enrollment", variant="secondary")
                                    take = gr.Button("Capture frame", variant="primary")
                                if not is_arduino:
                                    upload_sample = gr.Image(type="numpy", label="Optional sample override",
                                                             sources=["upload"], height=130)
                                else:
                                    upload_sample = image
                            message = gr.Textbox(label="Status", interactive=False)
                        with gr.Column(scale=4, min_width=270):
                            pin = gr.Textbox(label="Admin PIN", type="password", placeholder="Enter admin PIN")
                            with gr.Accordion("Enrolled registry", open=True):
                                people = gr.Dropdown(label="Enrolled person", choices=[])
                                confirmed = gr.Checkbox(label="Confirm permanent deletion")
                                delete = gr.Button("Delete person", variant="stop")
                with gr.Tab("History", id="history") as history_tab:
                    plot = gr.Plot(show_label=False)
                    log = gr.Dataframe(headers=["Time (UTC)", "Decision", "ID", "Name", "Score",
                                                "Distance (cm)", "Latency (ms)", "Source"],
                                       interactive=False)
        seen = gr.State("")
        live_seen = gr.State((None,) * 6)
        outputs = [preview, enroll_preview, status, form, collected, enroll_link, live_seen]
        report_outputs = [log, plot, people, seen]
        app.load(refresh, live_seen, outputs, api_name=False)
        gr.Timer(.25).tick(refresh, live_seen, outputs, show_progress="hidden", api_name=False, queue=False)
        gr.Timer(5).tick(report, seen, report_outputs, show_progress="hidden", api_name=False)
        for tab in (history_tab, enrollment_tab):
            tab.select(report, seen, report_outputs, show_progress="hidden", api_name=False)
        enroll_link.click(lambda: gr.Tabs(selected="enrollment"), outputs=tabs, api_name=False)
        if not is_arduino:
            near.click(arrive, (image, live_seen), outputs, api_name="simulate_approach")
            far.click(leave, live_seen, outputs, api_name="simulate_leaving")
        start.click(begin, (pin, name, count), message, api_name=False)
        take.click(capture, (pin, upload_sample), (message, name), api_name=False).success(
            report, seen, report_outputs, show_progress="hidden", api_name=False)
        delete.click(remove, (pin, people, confirmed), (message, confirmed, people), api_name=False).success(
            report, seen, report_outputs, show_progress="hidden", api_name=False)
    return app


def run(door, port):
    app = build(door)
    done = Event()

    def monitor():
        while not done.wait(.04):
            try:
                door.step()
            except Exception:
                logging.exception("Face monitor failed")
                done.set()

    worker = Thread(target=monitor, daemon=True)
    worker.start()
    try:
        app.launch(server_name="127.0.0.1", server_port=port, share=False,
                   theme=theme(), css=CSS)
    finally:
        done.set()
        worker.join(timeout=5)
        door.close()
