from PIL import Image, ImageOps
def load_and_preprocess(image_path: str,max_side: int = 1536,autocontrast: bool = True)->Image.Image:
    img=Image.open(image_path)
    img=ImageOps.exif_transpose(img)
    img=img.convert("RGB")
    if autocontrast:
        img=ImageOps.autocontrast(img, cutoff=1)
    w, h=img.size
    longest=max(w, h)
    if longest>max_side:
        scale=max_side/longest
        img=img.resize((int(w*scale), int(h*scale)),Image.LANCZOS)
    return img