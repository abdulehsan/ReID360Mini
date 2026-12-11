"""Operator console for the local face-door monitor."""

from html import escape
from threading import Event, Lock, Thread
from base64 import b64encode
import logging

import cv2
import gradio as gr
from matplotlib.figure import Figure

from .controller import LEAVE_CM, NEAR_CM


CSS = """
html, body { background:#121716; color-scheme:dark; }
#face-door { max-width:1160px; margin:24px auto; gap:14px; }
.door-heading { display:flex; justify-content:space-between; align-items:center;
    gap:16px; padding:6px 2px 18px; border-bottom:1px solid #343e39; }
.door-heading h1 { margin:0; color:#f2f4eb; font-size:34px; letter-spacing:-.045em; line-height:1.1; }
.door-heading p { margin:6px 0 0; color:#b4c0b8; font-size:14px; }
.runtime { border:1px solid #3c5046; border-radius:6px; padding:7px 10px;
    color:#a4e3bf; background:#1b2922; font-size:12px; font-weight:650; white-space:nowrap; }
#face-door [role=tab] { font-size:14px; min-height:42px; }
#face-door [role=tab][aria-selected=true] { color:#a4e3bf; border-color:#a4e3bf; }
#face-door :focus-visible { outline:2px solid #a4e3bf; outline-offset:2px; }
#door-monitor { align-items:start; gap:16px; }
.monitor { aspect-ratio:16/9; background:#151b19; position:relative;
    display:grid; place-items:center; border-radius:12px; overflow:hidden;
    border:1px solid #34403a; }
.monitor.is-idle { background-image:radial-gradient(ellipse at center,#222d27,#151b19 72%); }
.monitor-tag { position:absolute; left:14px; top:14px; padding:4px 10px; border-radius:6px;
    background:#171f1bf0; border:1px solid #415148; color:#dbe5dc; font-size:12px; }
.monitor-empty { text-align:center; padding:20px; color:#b4c0b8; }
.monitor-empty strong { display:block; color:#f2f4eb; font-size:21px; margin-bottom:4px; }
.monitor img { width:100%; height:100%; object-fit:contain; }
.readout { background:#1b2320; border:1px solid #34403a; border-radius:12px;
    padding:16px; color:#f2f4eb; }
.readout header { display:flex; align-items:center; justify-content:space-between;
    gap:10px; font-size:14px; font-weight:650; }
.indicator { display:inline-flex; align-items:center; gap:7px; color:#b4c0b8; font-size:12px; }
.indicator::before { content:""; width:8px; height:8px; border-radius:50%; background:#919f96; }
.indicator.Green::before { background:#7ee6aa; }
.indicator.Red::before { background:#ff8e88; }
.lcd { background:#111a15; border:1px solid #344b3d; color:#bef5c8; padding:12px 13px;
    margin-top:10px; border-radius:8px; font:600 17px/1.4 Consolas,monospace;
    min-height:71px; overflow-wrap:anywhere; }
.metrics { display:grid; grid-template-columns:repeat(2,minmax(0,1fr));
    gap:0 14px; margin:10px 0 0; }
.metrics div { border-top:1px solid #34403a; padding:8px 0; }
.metrics dt { color:#b4c0b8; font-size:12px; }
.metrics dd { color:#f2f4eb; margin:3px 0 0; font-weight:650; font-variant-numeric:tabular-nums;
    overflow-wrap:anywhere; }
.sensor-card { margin-bottom:12px; }
.sensor-card .sensor-source { color:#b4c0b8; font-size:12px; }
.sensor-reading { color:#f2f4eb; margin:9px 0 2px; font-size:27px; line-height:1.25;
    font-weight:650; font-variant-numeric:tabular-nums; overflow-wrap:anywhere; }
.sensor-reading.fault { color:#ffa6a0; font-size:19px; }
.sensor-detail { color:#b4c0b8; font-size:13px; margin:5px 0 0; overflow-wrap:anywhere; }
.sensor-detail code { color:#bef5c8; font:13px Consolas,monospace; }
@media(max-width:720px) {
    #face-door { margin:6px auto; }
    .door-heading { padding:5px 2px 13px; }
    .door-heading h1 { font-size:27px; }
    #door-status { order:-1; }
}
"""


def theme():
    colors = {
        "body_background_fill": "#121716", "body_text_color": "#f2f4eb",
        "body_text_color_subdued": "#b4c0b8", "background_fill_primary": "#1b2320",
        "background_fill_secondary": "#222c27", "border_color_primary": "#34403a",
        "border_color_accent": "#a4e3bf", "block_background_fill": "#1b2320",
        "block_border_color": "#34403a", "block_label_text_color": "#dbe5dc",
        "block_label_background_fill": "#222c27", "block_title_text_color": "#dbe5dc",
        "accordion_text_color": "#dbe5dc", "panel_background_fill": "#1b2320",
        "input_background_fill": "#161d19", "input_background_fill_focus": "#19261e",
        "input_border_color": "#405048", "input_placeholder_color": "#a0afa5",
        "table_even_background_fill": "#1b2320", "table_odd_background_fill": "#222c27",
        "table_text_color": "#f2f4eb", "button_primary_background_fill": "#a4e3bf",
        "button_primary_background_fill_hover": "#b9f0cd", "button_primary_text_color": "#15241a",
        "button_primary_text_color_hover": "#15241a", "button_secondary_background_fill": "#26332c",
        "button_secondary_background_fill_hover": "#304238", "button_secondary_border_color": "#405048",
        "button_secondary_text_color": "#f2f4eb", "button_secondary_text_color_hover": "#f2f4eb",
        "error_background_fill": "#3d2323", "error_text_color": "#ffbab4",
    }
    return gr.themes.Soft(primary_hue="green", neutral_hue="gray").set(
        **colors, **{f"{name}_dark": color for name, color in colors.items()})


def figures(hourly, scores):
    figure = Figure(figsize=(10, 3), layout="constrained", facecolor="#1b2320")
    counts, similarity = figure.subplots(1, 2)
    hours = sorted({hour for hour, _, _ in hourly})
    bottom = [0] * len(hours)
    for decision in sorted({decision for _, decision, _ in hourly}):
        index = {hour: count for hour, state, count in hourly if state == decision}
        values = [index.get(hour, 0) for hour in hours]
        counts.bar([hour[5:] for hour in hours], values, bottom=bottom, label=decision)
        bottom = [old + new for old, new in zip(bottom, values)]
    if hours:
        counts.legend(fontsize=7)
        counts.tick_params(axis="x", labelrotation=45, labelsize=7)
    if scores:
        similarity.barh([name for name, _ in scores], [score for _, score in scores], color="#a4e3bf")
    counts.set(title="Decisions per hour", xlabel="Last 24 hours (UTC)")
    similarity.set(title="Average recognized score per person", xlim=(-1, 1))
    for axis, data in ((counts, hourly), (similarity, scores)):
        axis.set_facecolor("#1b2320")
        axis.tick_params(colors="#b4c0b8")
        axis.title.set_color("#f2f4eb")
        axis.xaxis.label.set_color("#b4c0b8")
        for spine in axis.spines.values():
            spine.set_color("#56685d")
        if axis.get_legend():
            axis.get_legend().get_frame().set_facecolor("#1b2320")
            for label in axis.get_legend().get_texts():
                label.set_color("#f2f4eb")
        if not data:
            axis.text(.5, .5, "No events yet", transform=axis.transAxes, ha="center", color="#b4c0b8")
    return figure


def sensor_panel(port, distance, error, packet, age):
    fault = distance is None
    if port is None:
        reading = f"{distance:.1f} cm" if distance is not None else "Waiting for simulation"
        detail = "Simulated distance. Start with --com-port to read the Uno."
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
    source = f"{port} · 115200 baud" if port else "Simulation"
    quality = " fault" if fault else ""
    last_packet = ""
    if packet is not None:
        when = "just now" if age < 1 else f"{int(age)} s ago"
        last_packet = f'<p class="sensor-detail">Last packet <code>{escape(packet)}</code> · {when}</p>'
    return (f'<section class="readout sensor-card"><header>Ultrasonic distance'
            f'<span class="sensor-source">{escape(source)}</span></header>'
            f'<p class="sensor-reading{quality}">{escape(reading)}</p>'
            f'<p class="sensor-detail">{escape(detail)}</p>{last_packet}</section>')


def build(door):
    cached_frame, cached_preview = None, None
    frame_revision = 0
    preview_lock = Lock()

    def to_bgr(image):
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image is not None else None

    def refresh(previous):
        nonlocal cached_frame, cached_preview, frame_revision
        frame, state, distance, (first, second, led), result, elapsed, error, count, packet, received = door.view()
        caption = "Camera feed"
        with preview_lock:
            if frame is not cached_frame:
                cached_frame, cached_preview = frame, None
                frame_revision += 1
                if frame is not None:
                    height, width = frame.shape[:2]
                    small = (cv2.resize(frame, (640, max(1, round(height * 640 / width))),
                                        interpolation=cv2.INTER_AREA) if width > 640 else frame)
                    ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 74])
                    if ok:
                        cached_preview = b64encode(encoded).decode()
            image, revision = cached_preview, frame_revision
        if image:
            preview = f'<img alt="Door camera frame" src="data:image/jpeg;base64,{image}">'
        else:
            cached_frame = cached_preview = None
            camera_state, hint = {
                "READY": ("Camera off", "Waiting for someone to approach."),
                "LOOK": ("Opening camera", "Waiting for the first frame."),
                "OFFLINE": ("Camera off", "Waiting for the Arduino connection."),
                "SENSOR_ERROR": ("Camera off", "Waiting for a valid ultrasonic reading."),
                "CAMERA_ERROR": ("Camera unavailable", "Check the webcam connection."),
            }.get(state, ("Waiting for camera", "No frame available."))
            preview = f'<div class="monitor-empty"><strong>{camera_state}</strong>{hint}</div>'
        person = result.match if result else None
        indicator = {"G": "Green", "R": "Red", "-": "Off"}[led]
        values = [
            ("Decision time", f"{elapsed:.0f} ms" if elapsed is not None else "—"),
            ("Name", person.name if person else "—"),
            ("Person ID", person.id if person else "—"),
            ("Match score", f"{result.score:.3f}" if result and result.score is not None else "—"),
            ("Threshold", f"{door.threshold:.2f}"),
        ]
        details = "".join(f"<div><dt>{label}</dt><dd>{escape(str(value))}</dd></div>" for label, value in values)
        panel = sensor_panel(door.board.port if door.board else None, distance, error, packet,
                             door.clock() - received if received is not None else 0)
        panel += (f'<div class="readout"><header>Door display<span class="indicator {indicator}">'
                 f'LED {indicator.lower()}</span></header><div class="lcd">{escape(first)}<br>'
                 f'{escape(second)}</div><dl class="metrics">{details}</dl></div>')
        unknown = state == "UNKNOWN"
        keys = ((revision, None if image else state), panel, unknown, count, unknown)
        monitor_class = "monitor" if image else "monitor is-idle"
        values = (f'<div class="{monitor_class}"><span class="monitor-tag">{caption}</span>{preview}</div>',
                  panel, gr.Group(visible=unknown),
                  f"Frames collected: {count}", gr.Button(visible=unknown))
        return (*[value if key != old else gr.skip() for value, key, old in zip(values, keys, previous)],
                keys)

    def report(seen):
        events, hourly, scores = door.store.report()
        choices = [(f"{name} (ID {pid})", pid) for pid, name in door.store.people()]
        snapshot = repr((events, hourly, scores, choices))
        if snapshot == seen:
            return (gr.skip(),) * 4
        return [list(event) for event in events], figures(hourly, scores), gr.Dropdown(choices=choices), snapshot

    def act(action, *args):
        try:
            return action(*args)
        except (ValueError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def arrive(image, previous):
        door.simulate(30, to_bgr(image))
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
        return act(door.capture, pin or "", to_bgr(image))

    def remove(pin, pid, confirmed):
        if pid is None or not confirmed:
            raise gr.Error("Select a person and confirm deletion")
        act(door.delete, pin or "", int(pid))
        return "Person deleted"

    with gr.Blocks(title="Face Door", analytics_enabled=False, delete_cache=(3600, 3600)) as app:
        with gr.Column(elem_id="face-door"):
            mode = "Arduino mode" if door.board else "Simulation mode"
            runtime = "NVIDIA GPU · CUDA" if door.engine.provider == "CUDAExecutionProvider" else "CPU inference"
            gr.HTML(f'<div class="door-heading"><div><h1>Face Door</h1><p>{mode}</p></div>'
                    f'<span class="runtime">{runtime}</span></div>')
            with gr.Tabs() as tabs:
                with gr.Tab("Monitor", id="monitor"):
                    with gr.Row(elem_id="door-monitor"):
                        with gr.Column(scale=2, min_width=300):
                            preview = gr.HTML()
                            if not door.board:
                                with gr.Row():
                                    near = gr.Button("Simulate approach", variant="primary")
                                    far = gr.Button("Simulate leaving")
                                with gr.Accordion("Use a test image", open=False):
                                    image = gr.Image(type="numpy", label="Simulation frame",
                                                     sources=["upload"], height=140)
                                    gr.Markdown("Leave this empty to use your webcam.")
                            else:
                                image = gr.Image(visible=False, type="numpy")
                        with gr.Column(scale=1, min_width=270, elem_id="door-status"):
                            status = gr.HTML()
                            enroll_link = gr.Button("Enroll this person", variant="primary", visible=False)
                with gr.Tab("Enrollment", id="enrollment") as enrollment_tab:
                    gr.Markdown("Enrollment opens after the door detects an unknown face.")
                    pin = gr.Textbox(label="Admin PIN", type="password")
                    with gr.Group(visible=False) as form:
                        with gr.Row():
                            name = gr.Textbox(label="Name")
                            count = gr.Slider(5, 10, value=5, step=1, label="Frames to capture")
                        with gr.Row():
                            start = gr.Button("Start enrollment")
                            take = gr.Button("Capture frame", variant="primary")
                        if not door.board:
                            upload_sample = gr.Image(type="numpy", label="Optional enrollment sample",
                                                     sources=["upload"], height=140)
                        else:
                            upload_sample = image
                        collected = gr.Markdown("Frames collected: 0")
                    with gr.Accordion("Manage enrolled people", open=True):
                        people = gr.Dropdown(label="Enrolled person", choices=[])
                        confirmed = gr.Checkbox(label="Confirm deletion")
                        delete = gr.Button("Delete person", variant="stop")
                    message = gr.Textbox(label="Enrollment status", interactive=False)
                with gr.Tab("History", id="history") as history_tab:
                    log = gr.Dataframe(headers=["Time (UTC)", "Decision", "ID", "Name", "Score",
                                                "Distance (cm)", "Latency (ms)", "Source"],
                                       interactive=False)
                    plot = gr.Plot(show_label=False)
        seen = gr.State("")
        live_seen = gr.State((None,) * 5)
        outputs = [preview, status, form, collected, enroll_link, live_seen]
        report_outputs = [log, plot, people, seen]
        app.load(refresh, live_seen, outputs, api_name=False)
        gr.Timer(.25).tick(refresh, live_seen, outputs, show_progress="hidden", api_name=False, queue=False)
        gr.Timer(5).tick(report, seen, report_outputs, show_progress="hidden", api_name=False)
        for tab in (history_tab, enrollment_tab):
            tab.select(report, seen, report_outputs, show_progress="hidden", api_name=False)
        enroll_link.click(lambda: gr.Tabs(selected="enrollment"), outputs=tabs, api_name=False)
        if not door.board:
            near.click(arrive, (image, live_seen), outputs, api_name="simulate_approach")
            far.click(leave, live_seen, outputs, api_name="simulate_leaving")
        start.click(begin, (pin, name, count), message, api_name=False)
        take.click(capture, (pin, upload_sample), message, api_name=False).success(
            report, seen, report_outputs, show_progress="hidden", api_name=False)
        delete.click(remove, (pin, people, confirmed), message, api_name=False).success(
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
