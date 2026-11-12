import torch
from pathlib import Path

model_path = Path("checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt")

if not model_path.exists():
    model_path = Path("sam-3d-body/checkpoints/assets/mhr_model.pt")

print("Model path:", model_path.resolve())
print("Exists:", model_path.exists())

if not model_path.exists():
    print("\nSearching for mhr_model.pt...")
    for path in Path(".").rglob("mhr_model.pt"):
        print(path)
    raise SystemExit("MHR model asset not found at expected locations.")

model = torch.jit.load(str(model_path), map_location="cpu")
model.eval()

print("\n========== MODEL TYPE ==========")
print(type(model))

print("\n========== NAMED PARAMETERS ==========")
for name, param in model.named_parameters():
    print(name, tuple(param.shape), param.dtype)

print("\n========== NAMED BUFFERS ==========")
for name, buf in model.named_buffers():
    print(name, tuple(buf.shape), buf.dtype)

print("\n========== AVAILABLE METHODS ==========")
try:
    print(model._c._method_names())
except Exception as exc:
    print("Could not list methods:", exc)

print("\n========== MODEL CODE ==========")
try:
    print(model.code)
except Exception as exc:
    print("Could not print model code:", exc)

print("\n========== DONE ==========")
