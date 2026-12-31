import os

import gradio as gr

from hardware import detect
from segment import DEFAULT, LABELS, make_mask, mask_image, overlay, predict


def run(image, names):
    if image is None:
        raise gr.Error("Bitte zuerst ein Bild laden.")
    if not names:
        raise gr.Error("Bitte mindestens ein Kleidungsteil wählen.")
    seg = predict(image)
    mask = make_mask(seg, names)
    return overlay(image, mask), mask_image(mask)


info = detect()
status = f"Gerät: {info['name']} ({info['device']}), VRAM: {info['vram_gb']} GB"
print(status)

with gr.Blocks(title="Bild-Anzieher, Etappe 1") as demo:
    gr.Markdown(f"## Etappe 1: Kleidermaske\n{status}")
    with gr.Row():
        inp = gr.Image(type="pil", label="Original")
        out = gr.Image(type="pil", label="Maske über Bild")
        mask_out = gr.Image(type="pil", label="Maske")
    names = gr.CheckboxGroup(
        choices=list(LABELS.keys()), value=DEFAULT, label="Was soll maskiert werden?"
    )
    btn = gr.Button("Maske erzeugen")
    btn.click(run, [inp, names], [out, mask_out])

demo.launch(server_name=os.environ.get("APP_HOST", "127.0.0.1"))
