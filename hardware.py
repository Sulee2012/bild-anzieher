import torch


def detect():
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return {
            "device": "cuda",
            "name": p.name,
            "vram_gb": round(p.total_memory / 1024**3, 1),
        }
    return {"device": "cpu", "name": "CPU", "vram_gb": 0}
