import torch

try:
    import psutil

    RAM_GB = round(psutil.virtual_memory().total / 1024**3, 1)
except Exception:
    RAM_GB = None


def _tier(info):
    v = info["vram_gb"]
    if info["device"] == "cuda" and v >= 12:
        return "hoch"
    if info["device"] == "cuda" and v >= 8:
        return "mittel"
    if info["device"] in ("cuda", "mps"):
        return "niedrig"
    return "cpu"


def detect():
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info = {
            "device": "cuda",
            "name": p.name,
            "vram_gb": round(p.total_memory / 1024**3, 1),
        }
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        info = {"device": "mps", "name": "Apple GPU", "vram_gb": 0}
    else:
        info = {"device": "cpu", "name": "CPU", "vram_gb": 0}
    info["ram_gb"] = RAM_GB
    info["tier"] = _tier(info)
    return info


def max_side(info):
    return {"hoch": 2048, "mittel": 1792, "niedrig": 1536, "cpu": 1280}[info["tier"]]
