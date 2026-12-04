"""HTML viewer for predict.py outputs: one full-height frame per image (input, predicted room map, predicted floorplan
and, if present, sem_attn/<name>_sem_attn.png side by side), scrolled vertically with snapping; the slider and the
arrow keys scroll smoothly to an image, and scrolling moves the slider. Clicking a panel opens it at 1.5x its displayed size over a dark background (scroll to pan if it is larger than the
screen; click or Esc to close).

Links are relative to the page, so nothing is copied; keep the page and the image folder in the same place relative
to each other.

Usage (from website/):
  python make_html.py best_model                    # writes ./predictions.html
"""
import argparse
import html
import json
import os
from pathlib import Path

PANELS = {"input": "{}.png", "predicted map": "{}_pred_room_map.png", "predicted map (semantic)": "{}_pred_floorplan.png",
          "semantic attention": "sem_attn/{}_sem_attn.png"}

ap = argparse.ArgumentParser()
ap.add_argument("folder", type=Path, help="predict.py output folder")
ap.add_argument("--out", type=Path, default=Path("predictions.html"), help="page to write (default: ./predictions.html)")

a = ap.parse_args()
out = a.out
rel = Path(os.path.relpath(a.folder, out.parent))  # image folder as seen from the page

# input images are the .png files without a _pred_ / _sem_attn suffix
names = sorted(f.stem for f in a.folder.glob("*.png") if "_pred_" not in f.stem and "_sem_attn" not in f.stem)
items = []
for name in names:
    panels = []
    for title, pattern in PANELS.items():
        path = pattern.format(name)
        if (a.folder / path).exists():
            panels.append({"title": title, "src": (rel / path).as_posix()})
    items.append({"name": name, "panels": panels})

page = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Predictions on test set from highest-performing model</title>
<style>
html, body { margin: 0; height: 100%; font-family: sans-serif; background: #fafafa; color: #222; }
body { display: flex; flex-direction: column; }
h1 { font-size: 20px; margin: 0; padding: 14px 16px 2px; background: white; }
.hint { margin: 0; padding: 0 16px 10px; font-size: 13px; color: #555; background: white; border-bottom: 1px solid #ddd; }
main { flex: 1; min-height: 0; display: flex; }
#frames { flex: 1; overflow-y: auto; scroll-snap-type: y mandatory; scroll-behavior: smooth; scrollbar-width: none; }
#frames::-webkit-scrollbar { display: none; }  /* the slider on the right replaces the scrollbar */
/* vertical slider, first image at top; plain grey track and handle (no coloured fill) */
#slider { writing-mode: vertical-lr; -webkit-appearance: none; appearance: none; background: transparent;
          width: 14px; margin: 12px 10px; cursor: pointer; }
#slider::-webkit-slider-runnable-track { block-size: 14px; background: #e2e2e2; border-radius: 7px; }
#slider::-webkit-slider-thumb { -webkit-appearance: none; width: 14px; height: 14px; border-radius: 50%;
                                background: #777; }
#slider::-moz-range-track { block-size: 14px; background: #e2e2e2; border-radius: 7px; }
#slider::-moz-range-progress { background: transparent; }
#slider::-moz-range-thumb { width: 14px; height: 14px; border: none; border-radius: 50%; background: #777; }
.frame { height: 100%; scroll-snap-align: start; box-sizing: border-box; padding: 16px; display: flex;
         flex-direction: column; }
.frame h2 { font-size: 15px; margin: 0 0 8px; }
.row { display: flex; gap: 12px; }
figure { margin: 0; flex: 1; min-width: 0; }
.row img { width: 100%; max-height: 70vh; object-fit: contain; border: 1px solid #ddd; background: white;
           cursor: zoom-in; }
figcaption { font-size: 12px; color: #555; }
#lightbox { display: none; position: fixed; inset: 0; background: rgba(0, 0, 0, 0.85); cursor: zoom-out;
            overflow: auto; }
#lightbox img { margin: auto; background: white; }  /* auto margins centre it; larger than the screen -> scroll */
</style></head>
<body>
<h1>Predictions on test set from highest-performing model</h1>
<p class="hint"><em>Click on an image to view.</em></p>
<main>
  <div id="frames"></div>
  <input id="slider" type="range" min="0" value="0" title="drag to scroll through the images">
</main>
<div id="lightbox"><img id="big" alt=""></div>
<script>
const items = ITEMS;
const frames = document.getElementById("frames"), slider = document.getElementById("slider");
const lightbox = document.getElementById("lightbox"), big = document.getElementById("big");
slider.max = items.length - 1;

// one full-height frame per image; images load lazily as they come into view
for (const item of items) {
  const frame = document.createElement("section");
  frame.className = "frame";
  const title = document.createElement("h2");
  title.textContent = item.name;
  const row = document.createElement("div");
  row.className = "row";
  for (const p of item.panels) {
    const fig = document.createElement("figure");
    const img = document.createElement("img");
    img.src = p.src;
    img.alt = p.title;
    img.loading = "lazy";
    img.addEventListener("click", function () {  // open at 1.5x the size shown in the frame
      big.src = p.src;
      big.style.width = 1.5 * img.clientWidth + "px";
      lightbox.style.display = "flex";
    });
    const cap = document.createElement("figcaption");
    cap.textContent = p.title;
    fig.append(img, cap);
    row.append(fig);
  }
  frame.append(title, row);
  frames.append(frame);
}

function current() { return Math.round(frames.scrollTop / frames.clientHeight); }
function go(i) {  // smooth scroll to image i
  i = Math.max(0, Math.min(items.length - 1, i));
  frames.scrollTo({ top: i * frames.clientHeight, behavior: "smooth" });
}

frames.addEventListener("scroll", function () {  // scrolling moves the slider
  const i = current();
  slider.value = i;
});
slider.addEventListener("input", function () { go(Number(slider.value)); });
lightbox.addEventListener("click", function () { lightbox.style.display = "none"; });
document.addEventListener("keydown", function (e) {
  if (e.key === "Escape") lightbox.style.display = "none";
  else if (e.key === "ArrowUp" || e.key === "ArrowLeft") { e.preventDefault(); go(current() - 1); }
  else if (e.key === "ArrowDown" || e.key === "ArrowRight") { e.preventDefault(); go(current() + 1); }
});
</script>
</body></html>
"""
page = page.replace("ITEMS", json.dumps(items))
out.write_text(page)
print(f"wrote {out} ({len(names)} images)")
