import os
import time

import gradio as gr
import numpy as np
from PIL import Image

import hands as H
from hardware import detect, max_side
from segment import DEFAULT, LABELS, make_mask, mask_image, predict, prepare, tint

INFO = detect()
LIMIT = max_side(INFO)
STATUS = (
    f"Gerät: {INFO['name']} ({INFO['device']}), VRAM: {INFO['vram_gb']} GB, "
    f"RAM: {INFO['ram_gb']} GB, Stufe: {INFO['tier']}, max. Bildseite: {LIMIT}px"
)
print(STATUS)
os.makedirs("ergebnisse", exist_ok=True)


def _unpack(editor):
    if editor is None:
        return None, None
    if isinstance(editor, Image.Image):
        return editor, None
    bg = editor.get("background") or editor.get("composite")
    if bg is None:
        return None, None
    manual = None
    for layer in editor.get("layers") or []:
        if layer is None:
            continue
        a = np.array(layer.convert("RGBA").resize(bg.size))[..., 3] > 0
        manual = a if manual is None else (manual | a)
    return bg, manual


def _hand_mask_all(hands_list, shape, grow, manual):
    m = np.zeros(shape[:2], bool)
    for hd in hands_list:
        m |= H.hand_mask(hd, shape, grow)
    if manual is not None and manual.shape == m.shape:
        m |= manual
    return m


def analyse(editor, photo2, names, grow, close, hgrow):
    bg, manual = _unpack(editor)
    if bg is None:
        raise gr.Error("Bitte zuerst Bild 1 laden.")
    img = prepare(bg, LIMIT)
    if manual is not None:
        manual = np.array(Image.fromarray(manual).resize(img.size)) > 0
    t0 = time.time()
    cmask = np.zeros((img.height, img.width), bool)
    if names:
        cmask = make_mask(predict(img), names, int(grow), int(close))
    hands1 = H.detect_hands(img)
    hmask = _hand_mask_all(hands1, np.array(img).shape, hgrow, manual)
    shown = tint(img, cmask, (255, 0, 0), 0.45)
    shown = tint(shown, hmask, (0, 90, 255), 0.55)
    skel = H.skeleton_image(img, hands1)
    lines = [f"Bild 1: {len(hands1)} Hand/Hände erkannt."]
    if photo2 is not None:
        p2 = prepare(photo2, LIMIT)
        hands2 = H.detect_hands(p2)
        lines.append(f"Foto 2: {len(hands2)} Hand/Hände erkannt.")
        for i, j, d in H.match(hands1, hands2):
            lines.append(
                f"Bild-1-Hand {i + 1} ({hands1[i].label}) passt zu Foto-2-Hand "
                f"{j + 1} ({hands2[j].label}), Unterschied {d:.2f}"
            )
    lines.append(f"Dauer: {time.time() - t0:.1f} s")
    return shown, mask_image(cmask), mask_image(hmask), skel, "\n".join(lines)


def swap(editor, photo2, hgrow, threshold, opacity, feather, skin):
    bg, _ = _unpack(editor)
    if bg is None or photo2 is None:
        raise gr.Error("Bitte Bild 1 und Foto 2 laden.")
    img = prepare(bg, LIMIT)
    p2 = prepare(photo2, LIMIT)
    h1, h2 = H.detect_hands(img), H.detect_hands(p2)
    if not h1 or not h2:
        raise gr.Error("In Bild 1 oder Foto 2 wurden keine Hände erkannt.")
    arr, ref = np.array(img), np.array(p2)
    done, skipped = 0, []
    for i, j, d in H.match(h1, h2):
        if d <= threshold:
            arr = H.transplant(arr, ref, h1[i], h2[j], opacity, feather, skin)
            done += 1
        else:
            skipped.append(f"Hand {i + 1} (Unterschied {d:.2f})")
    out = Image.fromarray(arr)
    path = os.path.join("ergebnisse", f"hand_{int(time.time())}.png")
    out.save(path)
    msg = f"{done} Hand/Hände eingesetzt."
    if skipped:
        msg += " Übersprungen, zu unterschiedlich: " + ", ".join(skipped)
    return out, msg + f" Gespeichert: {path}"


with gr.Blocks(title="Bild-Anzieher") as demo:
    gr.Markdown(f"## Bild-Anzieher\n{STATUS}")
    with gr.Row():
        ed = gr.ImageEditor(
            type="pil",
            label="Bild 1 (KI-Bild). Mit dem Pinsel kannst du Hände zusätzlich markieren",
            sources=["upload", "clipboard"],
            transforms=[],
            brush=gr.Brush(default_size=25, colors=["#3366ff"], color_mode="fixed"),
            eraser=gr.Eraser(default_size=25),
        )
        p2 = gr.Image(type="pil", label="Foto 2 (Kleidung, gute Qualität)")
    names = gr.CheckboxGroup(
        choices=list(LABELS.keys()), value=DEFAULT, label="Kleidung maskieren"
    )
    with gr.Row():
        grow = gr.Slider(0, 60, 8, step=1, label="Kleidermaske vergrößern (px)")
        close = gr.Slider(0, 30, 6, step=1, label="Löcher schließen (px)")
        hgrow = gr.Slider(0.0, 0.8, 0.3, step=0.05, label="Handmaske Rand")
    btn = gr.Button("Analysieren (Kleider und Hände)", variant="primary")
    with gr.Row():
        o1 = gr.Image(type="pil", label="Rot: Kleidung, Blau: Hände")
        o2 = gr.Image(type="pil", label="Kleidermaske")
        o3 = gr.Image(type="pil", label="Handmaske")
        o4 = gr.Image(type="pil", label="Handpunkte")
    info = gr.Textbox(label="Info", lines=6)
    btn.click(analyse, [ed, p2, names, grow, close, hgrow], [o1, o2, o3, o4, info])

    gr.Markdown("### Hände aus Foto 2 einsetzen")
    with gr.Row():
        thr = gr.Slider(0.05, 1.0, 0.35, step=0.01, label="Max. Unterschied der Fingerstellung")
        opa = gr.Slider(0.1, 1.0, 1.0, step=0.05, label="Deckkraft")
        fea = gr.Slider(0.0, 0.3, 0.08, step=0.01, label="Weicher Rand")
        skin = gr.Checkbox(True, label="Hautton anpassen")
    btn2 = gr.Button("Hände einsetzen")
    res = gr.Image(type="pil", label="Ergebnis")
    msg = gr.Textbox(label="Info Hände")
    btn2.click(swap, [ed, p2, hgrow, thr, opa, fea, skin], [res, msg])

demo.launch(server_name=os.environ.get("APP_HOST", "127.0.0.1"), inbrowser=True)
