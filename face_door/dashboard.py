"""Operator console for the local face-door monitor."""

from html import escape
from threading import Event, Thread
from time import monotonic
from base64 import b64encode
import logging

import cv2
import gradio as gr
from matplotlib.figure import Figure


CSS = """
.gradio-container { --body-background-fill: #eff4f6; --block-background-fill: #fff;
    --body-text-color: #132c36; --button-primary-background-fill: #106b61;
    --button-primary-text-color: #fff; }
#face-door { max-width: 1220px; margin-inline:auto; gap:16px; }
.monitor { aspect-ratio: 16/9; background:#142a34; color:#c5d9df; display:grid;
    place-items:center; border-radius:12px; overflow:hidden; }
.monitor img { width:100%; height:100%; object-fit:contain; }
.readout { background:#f7faf9; border:1px solid #cbdedb; border-radius:12px;
    padding:14px; color:#193a41; }
.readout strong {color:#143f3c; font-size:1.28rem;}
.readout dl { display:grid; grid-template-columns:auto 1fr; gap:6px 16px; margin:10px 0; }
.readout dd {margin:0; overflow-wrap:anywhere;}
.lcd {background:#263e31; color:#d7ffa9; padding:10px; border-radius:7px;
     font:16px Consolas,monospace; min-height: 2.8em;}
"""


def figures(hourly, scores):
    figure = Figure(figsize=(10, 3), layout="constrained")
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
        similarity.barh([name for name, _ in scores], [score for _, score in scores], color="#278678")
    counts.set(title="Decisions per hour", xlabel="Last 24 hours (UTC)")
    similarity.set(title="Average recognized score per person", xlim=(-1, 1))
    for axis, data in ((counts, hourly), (similarity, scores)):
        if not data:
            axis.text(.5, .5, "No events yet", transform=axis.transAxes, ha="center")
    return figure


def build(door):
    def to_bgr(image):
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image is not None else None

    def refresh(seen):
        with door.lock:
            frame, state, distance = door.frame, door.state, door.distance
            first, second, led = door.output()
            result, elapsed = door.result, door.elapsed_ms
            error = door.board.error if door.board else None
            count = len(door.enrollment.vectors) if door.enrollment else 0
        if frame is not None:
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
            img = b64encode(encoded).decode() if ok else ""
        else:
            img = ""
        preview = (f'<img alt="Door webcam view" src="data:image/jpeg;base64,{img}">' if img else
                   "<span>Camera off or waiting for a frame</span>")
        person = result.match if result else None
        values = [
            ("Name", person.name if person else "—"),
            ("ID", person.id if person else "—"),
            ("Similarity", f"{result.score:.3f}" if result and result.score is not None else "—"),
            ("Distance", f"{distance:.1f} cm" if distance is not None else "—"),
            ("Result latency", f"{elapsed:.0f} ms" if elapsed is not None else "—"),
            ("Indicator", {"G": "Green", "R": "Red", "-": "Off"}[led]),
        ]
        details = "".join(f"<dt>{label}</dt><dd>{escape(str(value))}</dd>" for label, value in values)
        panel = f'<div class="readout"><strong>{escape(first)}</strong><dl>{details}</dl>'
        panel += f'<div class="lcd">{escape(first)}<br>{escape(second)}</div>'
        if error:
            panel += f"<p>{escape(error)}</p>"
        panel += "</div>"
        events, hourly, scores = door.store.report()
        choices = [(f"{name} (ID {pid})", pid) for pid, name in door.store.people()]
        snapshot = (events, choices)
        table, plot, people = gr.skip(), gr.skip(), gr.skip()
        if repr(snapshot) != seen:
            table = [list(event) for event in events]
            plot = figures(hourly, scores)
            people = gr.Dropdown(choices=choices)
        return (f'<div class="monitor">{preview}</div>', panel, table, plot, people,
                gr.Group(visible=state == "UNKNOWN"), f"Frames collected: {count}",
                repr(snapshot))

    def act(action, *args):
        try:
            return action(*args)
        except (ValueError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def arrive(image, seen):
        door.simulate(30, to_bgr(image))
        door.step()
        return refresh(seen)

    def leave(seen):
        door.simulate(100)
        door.step()
        return refresh(seen)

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
            gr.Markdown("# Face Door\n" + ("Arduino · Live webcam" if door.board else
                                           "Simulation · Upload a test frame or use the webcam."))
            with gr.Row():
                with gr.Column(scale=2, min_width=290):
                    preview = gr.HTML()
                with gr.Column(scale=1, min_width=220):
                    status = gr.HTML()
            image = gr.Image(type="numpy", label="Simulation frame", visible=not bool(door.board),
                             height=175)
            if not door.board:
                with gr.Row():
                    near = gr.Button("Simulate approach", variant="primary")
                    far = gr.Button("Simulate leaving")
            with gr.Accordion("Enrollment and people", open=False):
                pin = gr.Textbox(label="Admin PIN", type="password")
                with gr.Group(visible=False) as form:
                    with gr.Row():
                        name = gr.Textbox(label="Name")
                        count = gr.Slider(5, 10, value=5, step=1, label="Frames to capture")
                    with gr.Row():
                        start = gr.Button("Start enrollment")
                        take = gr.Button("Capture frame", variant="primary")
                    collected = gr.Markdown("Frames collected: 0")
                with gr.Row():
                    people = gr.Dropdown(label="Enrolled person", choices=[])
                    confirmed = gr.Checkbox(label="Confirm deletion")
                    delete = gr.Button("Delete person", variant="stop")
                message = gr.Textbox(label="Enrollment status", interactive=False)
            with gr.Accordion("Events and charts", open=True):
                log = gr.Dataframe(headers=["Time (UTC)", "Decision", "ID", "Name", "Score",
                                            "Distance (cm)", "Latency (ms)", "Source"],
                                   interactive=False)
                plot = gr.Plot(show_label=False)
        seen = gr.State("")
        outputs = [preview, status, log, plot, people, form, collected, seen]
        app.load(refresh, seen, outputs, api_name=False)
        gr.Timer(.6).tick(refresh, seen, outputs, show_progress="hidden", api_name=False)
        if not door.board:
            near.click(arrive, (image, seen), outputs, api_name="simulate_approach")
            far.click(leave, seen, outputs, api_name="simulate_leaving")
        start.click(begin, (pin, name, count), message, api_name=False)
        take.click(capture, (pin, image), message, api_name=False)
        delete.click(remove, (pin, people, confirmed), message, api_name=False)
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
                   theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"), css=CSS)
    finally:
        done.set()
        worker.join(timeout=5)
        door.close()
