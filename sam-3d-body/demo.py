# Copyright (c) Meta Platforms, Inc. and affiliates.
import argparse
import os
from glob import glob

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml", ".sl"],
    pythonpath=True,
    dotenv=True,
)

import cv2
import numpy as np
import torch
import trimesh
from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from tools.vis_utils import visualize_sample, visualize_sample_together
from tqdm import tqdm


def main(args):
    if args.output_folder == "":
        output_folder = os.path.join("./output", os.path.basename(args.image_folder))
    else:
        output_folder = args.output_folder

    os.makedirs(output_folder, exist_ok=True)

    # Use command-line args or environment variables
    mhr_path = args.mhr_path or os.environ.get("SAM3D_MHR_PATH", "")
    detector_path = args.detector_path or os.environ.get("SAM3D_DETECTOR_PATH", "")
    segmentor_path = args.segmentor_path or os.environ.get("SAM3D_SEGMENTOR_PATH", "")
    fov_path = args.fov_path or os.environ.get("SAM3D_FOV_PATH", "")

    # Initialize sam-3d-body model and other optional modules
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model, model_cfg = load_sam_3d_body(
        args.checkpoint_path, device=device, mhr_path=mhr_path
    )

    human_detector, human_segmentor, fov_estimator = None, None, None
    if args.detector_name:
        from tools.build_detector import HumanDetector

        human_detector = HumanDetector(
            name=args.detector_name, device=device, path=detector_path
        )
    
    if (args.segmentor_name == "sam2" and len(segmentor_path)) or args.segmentor_name != "sam2":
        from tools.build_sam import HumanSegmentor

        human_segmentor = HumanSegmentor(
            name=args.segmentor_name, device=device, path=segmentor_path
        )
    if args.fov_name:
        from tools.build_fov_estimator import FOVEstimator

        fov_estimator = FOVEstimator(name=args.fov_name, device=device, path=fov_path)

    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=human_detector,
        human_segmentor=human_segmentor,
        fov_estimator=fov_estimator,
    )

    image_extensions = [
        "*.jpg",
        "*.jpeg",
        "*.png",
        "*.gif",
        "*.bmp",
        "*.tiff",
        "*.webp",
    ]
    images_list = sorted(
        [
            image
            for ext in image_extensions
            for image in glob(os.path.join(args.image_folder, ext))
        ]
    )
     

    for image_path in tqdm(images_list):
        outputs = estimator.process_one_image(
            image_path,
            bbox_thr=args.bbox_thresh,
            use_mask=args.use_mask,
        )

        img = cv2.imread(image_path)
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        faces = np.asarray(estimator.faces, dtype=np.int64)

        for person_id, person_output in enumerate(outputs):

            vertices = np.asarray(
                person_output["pred_vertices"], dtype=np.float32
            )

            camera_translation = np.asarray(
                person_output["pred_cam_t"], dtype=np.float32
            ).reshape(1, 3)

            # Apply camera translation and renderer coordinate conversion
            vertices_export = vertices + camera_translation
            vertices_export *= np.array(
                [1.0, -1.0, -1.0], dtype=np.float32
            )

            mesh = trimesh.Trimesh(
                vertices=vertices_export,
                faces=faces,
                process=False,
            )

            prefix = os.path.join(
                output_folder,
                f"{image_name}_person_{person_id}"
            )

            # Export 3D models
            mesh.export(prefix + ".obj")
            mesh.export(prefix + ".glb")

            # Save reconstruction parameters
            np.savez_compressed(
                prefix + ".npz",
                vertices=vertices_export,
                faces=faces,
                original_vertices=vertices,
                camera_translation=camera_translation,
                pred_keypoints_3d=person_output["pred_keypoints_3d"],
                pred_keypoints_2d=person_output["pred_keypoints_2d"],
                pred_pose_raw=person_output["pred_pose_raw"],
                global_rot=person_output["global_rot"],
                pred_joint_coords=person_output["pred_joint_coords"],
                pred_global_rots=person_output["pred_global_rots"],
                mhr_model_params=person_output["mhr_model_params"],
                body_pose_params=person_output["body_pose_params"],
                hand_pose_params=person_output["hand_pose_params"],
                shape_params=person_output["shape_params"],
                expr_params=person_output["expr_params"],
                scale_params=person_output["scale_params"],
                focal_length=person_output["focal_length"],
            )

            print(f"Exported: {prefix}.obj")
            print(f"Exported: {prefix}.glb")
            print(f"Saved: {prefix}.npz")

        # Save rendered preview
        rend_img = visualize_sample_together(
            img, outputs, estimator.faces
        )

        cv2.imwrite(
            os.path.join(output_folder, image_name + ".jpg"),
            rend_img.astype(np.uint8),
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SAM 3D Body Demo - Single Image Human Mesh Recovery",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--image_folder", required=True, type=str)
    parser.add_argument("--output_folder", default="", type=str)
    parser.add_argument("--checkpoint_path", required=True, type=str)

    parser.add_argument("--detector_name", default="vitdet", type=str)
    parser.add_argument("--segmentor_name", default="sam2", type=str)
    parser.add_argument("--fov_name", default="moge2", type=str)

    parser.add_argument("--detector_path", default="", type=str)
    parser.add_argument("--segmentor_path", default="", type=str)
    parser.add_argument("--fov_path", default="", type=str)
    parser.add_argument("--mhr_path", default="", type=str)

    parser.add_argument("--bbox_thresh", default=0.8, type=float)
    parser.add_argument(
        "--use_mask",
        action="store_true",
        default=False,
    )

    args = parser.parse_args()
    main(args)
