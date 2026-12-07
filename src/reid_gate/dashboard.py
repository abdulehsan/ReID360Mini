"""Gradio monitoring dashboard for viewing cameras and reviewing decisions."""

from datetime import datetime

import cv2
import gradio as gr
from matplotlib.figure import Figure

from reid_gate.demo import SCENARIOS
from reid_gate.rules import CORRIDOR, ROOM_1, ROOM_2


def charts(hourly, scores):
    figure = Figure(figsize=(11, 3.5), layout="constrained")
    decisions, averages = figure.subplots(1, 2)
    hours = list(dict.fromkeys(row[0] for row in hourly))
    totals = [0] * len(hours)
    for decision in sorted({row[1] for row in hourly}):
        counts = {hour: count for hour, name, count in hourly if name == decision}
        values = [counts.get(hour, 0) for hour in hours]
        decisions.bar([hour[5:] for hour in hours], values, bottom=totals,
                      label=decision.replace("_", " ").title())
        totals = [total + value for total, value in zip(totals, values)]
    if hourly:
        decisions.legend(fontsize=8)
        decisions.tick_params(axis="x", labelrotation=50, labelsize=8)
    decisions.set(title="Decisions per hour", xlabel="Last 24 hours (UTC)", ylabel="Events")
    averages.barh([person for person, _, _ in scores], [score for _, score, _ in scores])
    averages.set(title="Mean ReID score by person", xlabel="Cosine similarity", xlim=(0, 1))
    for axes, rows in ((decisions, hourly), (averages, scores)):
        if not rows:
            axes.text(0.5, 0.5, "No events yet", ha="center", transform=axes.transAxes)
    return figure


def build_dashboard(monitor, simulation: bool):
    def refresh():
        state, frames = monitor.snapshot()
        event = state["event"] or {}
        actuator = state["actuators"]
        actuator_text = ", ".join(name for key, name in (
            ("green_led", "Green LED"), ("red_led", "Red LED"), ("buzzer", "Buzzer")
        ) if actuator.get(key)) or "Off"
        distance = state["distance_cm"]
        images = [cv2.cvtColor(frames[key], cv2.COLOR_BGR2RGB) if key in frames else None
                  for key in (CORRIDOR, ROOM_1, ROOM_2)]
        rows = [
            [datetime.fromtimestamp(row["timestamp"]).strftime("%H:%M:%S"), row["decision"],
             row["person"], row["score"], row["last_camera"], row["distance_cm"], row["reason"]]
            for row in monitor.log.recent()
        ]
        return (*images, state["status"], distance, event.get("decision", "Waiting"),
                event.get("score"), actuator_text, rows, charts(*monitor.log.analytics()))

    with gr.Blocks(title="ReID-Gate", analytics_enabled=False) as view:
        gr.Markdown("# ReID-Gate")
        if simulation:
            with gr.Row():
                scenario = gr.Dropdown(list(SCENARIOS), value=next(iter(SCENARIOS)),
                                       label="Simulation scenario", scale=3)
                run = gr.Button("Run scenario", variant="primary")
        with gr.Row():
            frames = [gr.Image(label=name, interactive=False) for name in
                      ("Corridor · Camera 1", "Room 1 · Camera 2", "Room 2 · Camera 3")]
        with gr.Row():
            status = gr.Textbox(label="Input status", interactive=False)
            distance = gr.Number(label="Distance (cm)", interactive=False)
            decision = gr.Textbox(label="Latest decision", interactive=False)
            score = gr.Number(label="ReID score", interactive=False)
            actuators = gr.Textbox(label="Actuator command", interactive=False)
        history = gr.Dataframe(
            headers=["Time", "Decision", "Person", "Score", "Last camera", "Distance (cm)", "Reason"],
            label="Recent events", interactive=False,
        )
        plots = gr.Plot(show_label=False)
        outputs = [*frames, status, distance, decision, score, actuators, history, plots]
        if simulation:
            def run_scenario(selected):
                monitor.simulate(selected)
                return refresh()

            run.click(run_scenario, scenario, outputs)
        else:
            gr.Timer(1.5).tick(refresh, outputs=outputs, show_progress="hidden")
        view.load(refresh, outputs=outputs)
    return view
