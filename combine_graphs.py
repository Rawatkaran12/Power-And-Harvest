"""Stack the electricity (Gradient Boosting) and agriculture (Extra Trees) graphs into ONE png.
Run the two model scripts first, then:  python combine_graphs.py
Output: both_datasets_graphs.png"""
from PIL import Image, ImageDraw, ImageFont
files = [("1. ELECTRICITY DATA: Gradient Boosting (daily demand)", "gradient_boosting_graphs.png"),
         ("2. AGRICULTURE DATA: Extra Trees (crop yield)", "extra_trees_graphs.png")]
imgs = [Image.open(f).convert("RGB") for _, f in files]
W = max(i.width for i in imgs)
imgs = [i.resize((W, int(i.height * W / i.width))) for i in imgs]
try: font = ImageFont.truetype("DejaVuSans-Bold.ttf", int(W * 0.022))
except Exception: font = ImageFont.load_default()
bar = int(W * 0.045); H = sum(i.height + bar for i in imgs)
out = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(out); y = 0
for (title, _), im in zip(files, imgs):
    d.rectangle([0, y, W, y + bar], fill="#1f4e78"); d.text((int(W * 0.015), y + bar * 0.2), title, fill="white", font=font)
    out.paste(im, (0, y + bar)); y += bar + im.height
out.save("both_datasets_graphs.png"); print("Saved both_datasets_graphs.png", out.size)
