import os
import json
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from insightface.app import FaceAnalysis
from insightface.utils import face_align

from models.arcface import Arcface
from models.generator import MappingNetwork
from models.lbs import lbs

# --------------------------------------------------
# Paths and device
# --------------------------------------------------
ROOT = os.getcwd()
IMAGE_PATH = os.path.join(ROOT, "vastra-evaluation", "vastra.jpeg")
CHECKPOINT_PATH = os.path.join(ROOT, "mica", "data", "pretrained", "mica.tar")
OUTPUT_DIR = os.path.join(ROOT, "vastra-evaluation", "mica-output")

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device("cpu")
torch.set_num_threads(4)

print("Device:", device)
print("Input:", IMAGE_PATH)

if not os.path.isfile(IMAGE_PATH):
    raise FileNotFoundError(IMAGE_PATH)

if not os.path.isfile(CHECKPOINT_PATH):
    raise FileNotFoundError(CHECKPOINT_PATH)

# --------------------------------------------------
# Load MICA checkpoint
# --------------------------------------------------
print("\n[1/6] Loading MICA checkpoint...")

checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
flame_state = checkpoint["flameModel"]
arcface_state = checkpoint["arcface"]

# --------------------------------------------------
# Detect face and select largest detection
# --------------------------------------------------
print("\n[2/6] Detecting face...")

app = FaceAnalysis(
    name="antelopev2",
    providers=["CPUExecutionProvider"],
    allowed_modules=["detection"]
)
app.prepare(ctx_id=-1, det_size=(640, 640))

image = cv2.imread(IMAGE_PATH)
if image is None:
    raise RuntimeError("Could not read input image")

faces = app.get(image)

if not faces:
    raise RuntimeError("No face detected in input image")

def face_area(face):
    x1, y1, x2, y2 = face.bbox
    return max(0, x2 - x1) * max(0, y2 - y1)

face = max(faces, key=face_area)

if face_area(face) < 1000:
    raise RuntimeError("Largest detected face is too small for reliable inference")

print("Detected faces:", len(faces))
print("Selected bounding box:", face.bbox.astype(int).tolist())
print("Detection confidence:", round(float(face.det_score), 4))

# MICA's expected ArcFace alignment and preprocessing
aligned_face = face_align.norm_crop(image, landmark=face.kps)

blob = cv2.dnn.blobFromImages(
    [aligned_face],
    1.0 / 127.5,
    (112, 112),
    (127.5, 127.5, 127.5),
    swapRB=True
)

arcface_input = torch.from_numpy(blob).float().to(device)

# Save aligned face for visual verification
cv2.imwrite(
    os.path.join(OUTPUT_DIR, "aligned_face.jpg"),
    aligned_face
)

# --------------------------------------------------
# Load trained ArcFace identity encoder
# --------------------------------------------------
print("\n[3/6] Loading trained ArcFace encoder...")

arcface = Arcface(pretrained_path=None).to(device)
arcface.load_state_dict(arcface_state, strict=True)
arcface.eval()

with torch.no_grad():
    identity_embedding = arcface(arcface_input)
    identity_embedding = F.normalize(identity_embedding, dim=1)

print("Identity embedding shape:", tuple(identity_embedding.shape))

# --------------------------------------------------
# Load trained MICA identity mapping network
# --------------------------------------------------
print("\n[4/6] Loading identity mapping network...")

mapping = MappingNetwork(
    z_dim=512,
    map_hidden_dim=300,
    map_output_dim=300,
    hidden=3
).to(device)

mapping_state = {
    key[len("regressor."):]: value
    for key, value in flame_state.items()
    if key.startswith("regressor.")
}

mapping.load_state_dict(mapping_state, strict=True)
mapping.eval()

with torch.no_grad():
    shape_code = mapping(identity_embedding)

print("FLAME identity coefficients:", tuple(shape_code.shape))

# --------------------------------------------------
# Reconstruct FLAME decoder from checkpoint buffers
# No generic_model.pkl or external FLAME substitution
# --------------------------------------------------
print("\n[5/6] Reconstructing checkpoint FLAME geometry...")

class CheckpointFLAME(nn.Module):
    def __init__(self, state):
        super().__init__()

        self.dtype = torch.float32
        self.n_shape = 300
        self.n_vertices = 5023

        buffer_names = [
            "faces_tensor",
            "v_template",
            "shapedirs",
            "posedirs",
            "J_regressor",
            "parents",
            "lbs_weights",
            "lmk_faces_idx",
            "lmk_bary_coords",
            "dynamic_lmk_faces_idx",
            "dynamic_lmk_bary_coords",
            "full_lmk_faces_idx",
            "full_lmk_bary_coords",
            "neck_kin_chain",
        ]

        for name in buffer_names:
            value = state["generator." + name].clone()

            if name in ("faces_tensor", "parents",
                        "lmk_faces_idx", "dynamic_lmk_faces_idx",
                        "full_lmk_faces_idx", "neck_kin_chain"):
                value = value.long()

            self.register_buffer(name, value)

        self.register_parameter(
            "eye_pose",
            nn.Parameter(
                state["generator.eye_pose"].clone(),
                requires_grad=False
            )
        )

        self.register_parameter(
            "neck_pose",
            nn.Parameter(
                state["generator.neck_pose"].clone(),
                requires_grad=False
            )
        )

    def forward(self, shape):
        batch_size = shape.shape[0]

        expression = torch.zeros(
            (batch_size, 100),
            dtype=self.dtype,
            device=shape.device
        )

        betas = torch.cat([shape, expression], dim=1)

        pose = self.eye_pose.expand(batch_size, -1)
        eye_pose = self.eye_pose.expand(batch_size, -1)
        neck_pose = self.neck_pose.expand(batch_size, -1)

        full_pose = torch.cat(
            [
                pose[:, :3],
                neck_pose,
                pose[:, 3:],
                eye_pose
            ],
            dim=1
        )

        template = self.v_template.unsqueeze(0).expand(
            batch_size, -1, -1
        )

        vertices, _ = lbs(
            betas,
            full_pose,
            template,
            self.shapedirs,
            self.posedirs,
            self.J_regressor,
            self.parents,
            self.lbs_weights,
            dtype=self.dtype
        )

        return vertices

flame = CheckpointFLAME(flame_state).to(device)
flame.eval()

with torch.no_grad():
    vertices = flame(shape_code)

vertices_np = vertices[0].cpu().numpy()
faces_np = flame.faces_tensor.cpu().numpy()

# --------------------------------------------------
# Export OBJ and identity data
# --------------------------------------------------
print("\n[6/6] Exporting reconstructed head...")

obj_path = os.path.join(OUTPUT_DIR, "vastra_mica_head.obj")

with open(obj_path, "w") as f:
    f.write("# MICA reconstructed FLAME head\n")
    for vertex in vertices_np:
        f.write(
            "v {:.8f} {:.8f} {:.8f}\n".format(
                vertex[0], vertex[1], vertex[2]
            )
        )

    for triangle in faces_np:
        f.write(
            "f {} {} {}\n".format(
                int(triangle[0]) + 1,
                int(triangle[1]) + 1,
                int(triangle[2]) + 1
            )
        )

np.save(
    os.path.join(OUTPUT_DIR, "vastra_mica_identity.npy"),
    shape_code[0].cpu().numpy()
)

np.save(
    os.path.join(OUTPUT_DIR, "vastra_mica_vertices.npy"),
    vertices_np
)

metadata = {
    "input_image": IMAGE_PATH,
    "selected_face_bbox": face.bbox.tolist(),
    "face_detection_confidence": float(face.det_score),
    "vertices": int(vertices_np.shape[0]),
    "faces": int(faces_np.shape[0]),
    "identity_coefficients": int(shape_code.shape[1]),
    "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
    "device": str(device)
}

with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)

print("\n========== MICA RESULT ==========")
print("Vertices:", vertices_np.shape)
print("Faces:", faces_np.shape)
print("Identity coefficients:", shape_code.shape)
print("OBJ:", obj_path)
print("Output directory:", OUTPUT_DIR)
print("MICA inference completed.")
