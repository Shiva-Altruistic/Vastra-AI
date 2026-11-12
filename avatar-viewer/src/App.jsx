import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { clone as cloneSkeleton } from "three/addons/utils/SkeletonUtils.js";
import {
  Center,
  Environment,
  Html,
  OrbitControls,
  useGLTF,
} from "@react-three/drei";
import "./App.css";

const API_BASE = (import.meta.env.VITE_RECONSTRUCTION_API_URL || "http://localhost:8001").replace(/\/+$/, "");
const MAX_FILE_BYTES = 25 * 1024 * 1024;
const ACCEPTED_TYPES = ["image/jpeg", "image/png"];
const POLL_INTERVAL_MS = 2500;

function apiUrl(path) {
  return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
}

async function readApiError(response) {
  let payload;
  try {
    payload = await response.json();
  } catch {
    payload = await response.text().catch(() => "");
  }
  const detail = payload?.detail;
  if (typeof detail === "string") return detail;
  if (detail && typeof detail === "object") return detail.message || JSON.stringify(detail);
  return payload?.message || `Request failed (${response.status})`;
}

function AvatarModel({
  url,
  rigged = false,
  showSkeleton = false,
  selectedJoint = 20,
  rotationDegrees = 0,
  onDiagnostics,
}) {
  const { scene, parser } = useGLTF(url);

  // SkeletonUtils.clone preserves the relationships between a SkinnedMesh
  // and its cloned bones. Object3D.clone(true) is not sufficient for this.
  const clonedScene = useMemo(() => cloneSkeleton(scene), [scene]);

  const skinnedMeshes = useMemo(() => {
    const result = [];
    clonedScene.traverse((node) => {
      if (node.isSkinnedMesh) result.push(node);
    });
    return result;
  }, [clonedScene]);

  // Use the skin's actual joint order for the index-based diagnostic control.
  const bones = useMemo(() => {
    const skinBones = skinnedMeshes[0]?.skeleton?.bones;
    if (skinBones?.length) return [...skinBones];

    const result = [];
    clonedScene.traverse((node) => {
      if (node.isBone) result.push(node);
    });
    return result;
  }, [clonedScene, skinnedMeshes]);

  const baseRotations = useMemo(
    () => new Map(bones.map((bone) => [bone, bone.quaternion.clone()])),
    [bones],
  );

  const helper = useMemo(
    () => (rigged ? new THREE.SkeletonHelper(clonedScene) : null),
    [clonedScene, rigged],
  );

  useEffect(() => {
    const uniqueBones = new Set();
    skinnedMeshes.forEach((mesh) => {
      mesh.skeleton?.bones.forEach((bone) => uniqueBones.add(bone));
    });

    onDiagnostics?.({
      skinnedMeshCount: skinnedMeshes.length,
      boneCount: uniqueBones.size,
      skinName: parser?.json?.skins?.[0]?.name || "Unnamed skin",
    });
  }, [skinnedMeshes, parser, onDiagnostics]);

  // Restore the exported pose before applying the selected test rotation.
  useEffect(() => {
    if (!rigged) return;

    bones.forEach((bone) => {
      const original = baseRotations.get(bone);
      if (original) bone.quaternion.copy(original);
    });

    const target = bones[Number(selectedJoint)];
    if (!target || rotationDegrees === 0) {
      clonedScene.updateMatrixWorld(true);
      return;
    }

    const delta = new THREE.Quaternion().setFromAxisAngle(
      new THREE.Vector3(0, 1, 0),
      THREE.MathUtils.degToRad(rotationDegrees),
    );

    target.quaternion.copy(baseRotations.get(target)).multiply(delta);
    clonedScene.updateMatrixWorld(true);
  }, [
    rigged,
    bones,
    baseRotations,
    selectedJoint,
    rotationDegrees,
    clonedScene,
  ]);

  useFrame(() => {
    if (helper && showSkeleton) helper.updateMatrixWorld(true);
  });

  useEffect(() => {
    return () => {
      helper?.geometry?.dispose();
      if (Array.isArray(helper?.material)) {
        helper.material.forEach((material) => material.dispose());
      } else {
        helper?.material?.dispose();
      }
    };
  }, [helper]);

  return (
    <Center>
      <group>
        <primitive object={clonedScene} />
        {helper && (
          <primitive object={helper} visible={showSkeleton} />
        )}
      </group>
    </Center>
  );
}

function AvatarViewer({
  url,
  rigged = false,
  showSkeleton = false,
  selectedJoint = 20,
  rotationDegrees = 0,
  onDiagnostics,
}) {
  return (
    <Canvas
      camera={{ position: [0, 0, 4], fov: 38 }}
      dpr={[1, 1.75]}
      gl={{ antialias: true, alpha: false }}
    >
      <color attach="background" args={["#10131b"]} />
      <ambientLight intensity={1.35} />
      <directionalLight position={[4, 7, 5]} intensity={2.1} />
      <directionalLight position={[-4, 2, -3]} intensity={0.65} />
      <Suspense fallback={<Html center className="viewer-loader">Loading avatar…</Html>}>
        <AvatarModel
          url={url}
          rigged={rigged}
          showSkeleton={showSkeleton}
          selectedJoint={selectedJoint}
          rotationDegrees={rotationDegrees}
          onDiagnostics={onDiagnostics}
        />
        <Environment preset="studio" />
      </Suspense>
      <OrbitControls
        makeDefault
        enableDamping
        dampingFactor={0.08}
        minDistance={1.2}
        maxDistance={8}
        target={[0, 0, 0]}
      />
    </Canvas>
  );
}

function formatCm(value) {
  return Number.isFinite(Number(value)) ? `${Number(value).toFixed(1)} cm` : "—";
}

function getMeasurementCards(report) {
  // The reconstruction job stores the measurement API's `measurements`
  // payload, which itself contains a nested `measurements` section.
  const reportBody = report?.measurements ?? report ?? {};
  const measurements = reportBody.measurements ?? reportBody;
  const cards = [];

  const add = (key, label, value, note = "Geometric estimate") => {
    if (Number.isFinite(Number(value))) cards.push({ key, label, value: formatCm(value), note });
  };

  add("hip", "Hip-region perimeter", measurements.hip_plane?.perimeter_cm,
    "Mesh cross-section; not tape validated");
  add("waist", "Waist-region perimeter", measurements.waist_region?.perimeter_cm,
    "Geometric waist candidate");
  add("thigh-right", "Right upper-thigh perimeter",
    measurements.upper_thigh?.positive_x_side_perimeter_cm,
    "Geometric limb profile");
  add("thigh-left", "Left upper-thigh perimeter",
    measurements.upper_thigh?.negative_x_side_perimeter_cm,
    "Geometric limb profile");

  const limbs =
    reportBody.profiles?.limbs?.limbs ||
    measurements.anatomical_limb_measurements?.measurements ||
    {};
  const limbLabels = {
    right_upper_arm: "Right upper-arm",
    left_upper_arm: "Left upper-arm",
    right_forearm: "Right forearm",
    left_forearm: "Left forearm",
    right_calf: "Right calf",
    left_calf: "Left calf",
  };
  for (const [key, label] of Object.entries(limbLabels)) {
    const item = limbs[key];
    const limbValue =
      item?.midpoint_girth?.perimeter_cm ??
      item?.maximum_observed_girth?.perimeter_cm ??
      item?.mean_perimeter_cm ??
      item?.mean_girth_cm;

    add(key, label, limbValue,
      item?.maximum_observed_girth?.perimeter_cm != null
        ? "Maximum observed mesh cross-section; not tape validated"
        : "Geometric profile; not tape validated");
  }

  return cards;
}

function StatusPill({ status }) {
  const label = {
    queued: "Queued",
    reconstructing: "Reconstructing avatar",
    measuring: "Calculating measurements",
    completed: "Completed",
    failed: "Failed",
  }[status] || status || "Waiting";
  return <span className={`status-pill status-${status || "waiting"}`}>{label}</span>;
}

export default function App() {
  const [file, setFile] = useState(null);
  const [heightCm, setHeightCm] = useState("175");
  const [previewUrl, setPreviewUrl] = useState("");
  const [job, setJob] = useState(null);
  const [jobId, setJobId] = useState("");
  const [measurementReport, setMeasurementReport] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [apiHealth, setApiHealth] = useState("checking");
  const [avatarMode, setAvatarMode] = useState("static");
  const [showSkeleton, setShowSkeleton] = useState(false);
  const [selectedJoint, setSelectedJoint] = useState("20");
  const [rotationDegrees, setRotationDegrees] = useState(0);
  const [rigDiagnostics, setRigDiagnostics] = useState(null);
  const [recentJobs, setRecentJobs] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem("drapex.recentJobs") || "[]");
    } catch {
      return [];
    }
  });
  const fileInputRef = useRef(null);
  const pollAbortRef = useRef(null);

  const status = job?.status || "";
  const isProcessing = ["queued", "reconstructing", "measuring"].includes(status);
  const glbUrl = job?.assets?.glb && jobId
    ? apiUrl(`/jobs/${jobId}/assets/glb`)
    : "";
  // Stage 24 test assets
  const riggedUrl = "/models/person_3_rigged.glb";
  const deformationPreviewUrl =
    "/models/person_3_joint114_25deg_preview.glb";

  const viewerUrl =
    avatarMode === "rigged"
      ? riggedUrl
      : avatarMode === "deformation"
        ? deformationPreviewUrl
        : glbUrl;
  const handleRigDiagnostics = useCallback((data) => {
    setRigDiagnostics(data);
  }, []);
  const measurementCards = useMemo(
    () => getMeasurementCards(measurementReport || job?.measurement_result),
    [measurementReport, job?.measurement_result],
  );

  useEffect(() => {
    localStorage.setItem("drapex.recentJobs", JSON.stringify(recentJobs.slice(0, 8)));
  }, [recentJobs]);

  useEffect(() => {
    let cancelled = false;
    fetch(apiUrl("/health"))
      .then((response) => {
        if (!response.ok) throw new Error("API unavailable");
        return response.json();
      })
      .then(() => { if (!cancelled) setApiHealth("online"); })
      .catch(() => { if (!cancelled) setApiHealth("offline"); });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    if (!previewUrl) return undefined;
    return () => URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  useEffect(() => () => {
    pollAbortRef.current?.abort();
  }, []);

  const selectFile = useCallback((selected) => {
    setError("");
    if (!selected) return;
    if (!ACCEPTED_TYPES.includes(selected.type)) {
      setError("Choose a JPG, JPEG or PNG image.");
      return;
    }
    if (selected.size > MAX_FILE_BYTES) {
      setError("Image must be 25 MB or smaller.");
      return;
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
  }, [previewUrl]);

  const pollJob = useCallback(async (id, signal) => {
    while (!signal.aborted) {
      const response = await fetch(apiUrl(`/jobs/${id}`), { signal });
      if (!response.ok) throw new Error(await readApiError(response));
      const current = await response.json();
      setJob(current);

      if (current.status === "completed") {
        if (current.measurement_result?.measurements) {
          setMeasurementReport(current.measurement_result.measurements);
        }
        return current;
      }
      if (current.status === "failed") {
        throw new Error(current.error || "Reconstruction failed. Check the API logs.");
      }
      await new Promise((resolve, reject) => {
        const onAbort = () => {
          clearTimeout(timer);
          reject(new DOMException("Polling cancelled", "AbortError"));
        };
        const timer = setTimeout(() => {
          signal.removeEventListener("abort", onAbort);
          resolve();
        }, POLL_INTERVAL_MS);
        signal.addEventListener("abort", onAbort, { once: true });
      });
    }
    return null;
  }, []);

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError("");
    setMeasurementReport(null);

    if (!file) {
      setError("Upload a full-body photograph first.");
      return;
    }
    const height = Number(heightCm);
    if (!Number.isFinite(height) || height < 50 || height > 250) {
      setError("Enter a height between 50 and 250 cm.");
      return;
    }

    pollAbortRef.current?.abort();
    const controller = new AbortController();
    pollAbortRef.current = controller;
    setBusy(true);
    setJob(null);
    setJobId("");

    try {
      const form = new FormData();
      form.append("file", file);
      form.append("height_cm", String(height));

      const response = await fetch(apiUrl("/reconstruct"), {
        method: "POST",
        body: form,
        signal: controller.signal,
      });
      if (!response.ok) throw new Error(await readApiError(response));

      const accepted = await response.json();
      if (!accepted.job_id) throw new Error("API did not return a reconstruction job ID.");
      setJobId(accepted.job_id);
      setJob({
        job_id: accepted.job_id,
        status: accepted.status || "queued",
        original_filename: file.name,
        height_cm: height,
      });
      setRecentJobs((items) => [
        {
          job_id: accepted.job_id,
          filename: file.name,
          height_cm: height,
          created_at: new Date().toISOString(),
        },
        ...items.filter((item) => item.job_id !== accepted.job_id),
      ].slice(0, 8));

      const completed = await pollJob(accepted.job_id, controller.signal);
      if (completed?.status === "completed") {
        const report = completed.measurement_result?.measurements;
        if (report) setMeasurementReport(report);
      }
    } catch (err) {
      if (err.name !== "AbortError") setError(err.message || "Unable to complete reconstruction.");
    } finally {
      if (pollAbortRef.current === controller) pollAbortRef.current = null;
      setBusy(false);
    }
  };

  const reopenJob = async (id) => {
    setError("");
    pollAbortRef.current?.abort();
    const controller = new AbortController();
    pollAbortRef.current = controller;
    setBusy(true);
    setJobId(id);
    setMeasurementReport(null);
    try {
      const response = await fetch(apiUrl(`/jobs/${id}`), { signal: controller.signal });
      if (!response.ok) throw new Error(await readApiError(response));
      const existing = await response.json();
      setJob(existing);
      if (existing.status === "completed") {
        setMeasurementReport(existing.measurement_result?.measurements || null);
      } else if (["queued", "reconstructing", "measuring"].includes(existing.status)) {
        const completed = await pollJob(id, controller.signal);
        if (completed?.status === "completed") {
          setMeasurementReport(completed.measurement_result?.measurements || null);
        }
      } else if (existing.status === "failed") {
        setError(existing.error || "This reconstruction failed.");
      }
    } catch (err) {
      if (err.name !== "AbortError") setError(err.message || "Could not reopen this reconstruction.");
    } finally {
      if (pollAbortRef.current === controller) pollAbortRef.current = null;
      setBusy(false);
    }
  };

  const resetWorkflow = () => {
    pollAbortRef.current?.abort();
    setBusy(false);
    setJob(null);
    setJobId("");
    setMeasurementReport(null);
    setError("");
    setFile(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl("");
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const calibration = measurementReport?.calibration || job?.measurement_result?.measurements?.calibration;
  const heightVerified = calibration?.height_calibration_verified === true;

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="DrapeX home">
          <span className="brand-mark">D</span>
          <span><strong>DrapeX</strong><small>AI BODY STUDIO</small></span>
        </a>
        <div className="topbar-right">
          <span className={`api-indicator ${apiHealth}`}>
            <i /> API {apiHealth === "checking" ? "checking" : apiHealth}
          </span>
          <span className="topbar-tag">PHOTO → 3D AVATAR</span>
        </div>
      </header>

      <section className="hero">
        <div className="eyebrow"><span /> PERSONALIZED 3D BODY PROFILE</div>
        <h1>Your body.<br /><em>Reconstructed in 3D.</em></h1>
        <p>Upload a full-body photo to generate a 3D avatar and a body measurement report.</p>
      </section>

      <section className="workspace">
        <aside className="control-panel">
          <div className="panel-heading">
            <div><span className="step-label">STEP 01</span><h2>Upload photograph</h2></div>
            <span className="panel-icon">↥</span>
          </div>

          <form onSubmit={handleSubmit}>
            <input
              ref={fileInputRef}
              className="visually-hidden"
              type="file"
              accept="image/jpeg,image/png,.jpg,.jpeg,.png"
              onChange={(event) => selectFile(event.target.files?.[0])}
            />
            <button
              type="button"
              className={`upload-zone ${dragging ? "dragging" : ""} ${previewUrl ? "has-preview" : ""}`}
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={(event) => {
                event.preventDefault();
                setDragging(false);
                selectFile(event.dataTransfer.files?.[0]);
              }}
              aria-label="Choose or drop a full-body image"
            >
              {previewUrl ? (
                <img src={previewUrl} alt="Selected upload preview" className="upload-preview" />
              ) : (
                <>
                  <span className="upload-symbol">＋</span>
                  <strong>Drop your photo here</strong>
                  <span>or click to browse</span>
                  <small>JPG or PNG · Up to 25 MB</small>
                </>
              )}
            </button>
            {file && (
              <div className="file-row">
                <span className="file-check">✓</span>
                <span className="file-name">{file.name}</span>
                <button type="button" className="text-button" onClick={() => {
                  setFile(null);
                  if (previewUrl) URL.revokeObjectURL(previewUrl);
                  setPreviewUrl("");
                  if (fileInputRef.current) fileInputRef.current.value = "";
                }}>Remove</button>
              </div>
            )}

            <label className="field-label" htmlFor="height">Your height <span>Required for scale calibration</span></label>
            <div className="height-input">
              <input id="height" type="number" min="50" max="250" step="0.1"
                value={heightCm} onChange={(event) => setHeightCm(event.target.value)}
                disabled={busy} required />
              <span>cm</span>
            </div>
            <p className="field-note">Use your measured height. Calibration remains marked unverified unless independently validated.</p>

            {error && <div className="error-box" role="alert">{error}</div>}

            <button className="primary-button" type="submit" disabled={busy || !file}>
              {busy ? <><span className="spinner" /> Processing…</> : <>Generate my 3D avatar <span>→</span></>}
            </button>
            {busy && (
              <button className="cancel-button" type="button" onClick={() => pollAbortRef.current?.abort()}>
                Stop waiting (the server job may continue)
              </button>
            )}
          </form>

          <div className="privacy-note"><span>◇</span> Your photo is sent to your configured DrapeX reconstruction server.</div>
        </aside>

        <section className="result-panel">
          <div className="panel-heading result-heading">
            <div><span className="step-label">STEP 02</span><h2>Your 3D result</h2></div>
            {job && <StatusPill status={status} />}
          </div>

          {isProcessing && (
            <div className="processing-card" role="status">
              <div className="processing-orbit"><span /><span /><span /></div>
              <strong>{status === "measuring" ? "Calculating your body profile" : "Building your 3D avatar"}</strong>
              <p>{status === "queued" ? "Your photo is queued for processing." : status === "measuring" ? "The avatar is ready. Measurement analysis is running." : "SAM 3D is reconstructing the body from your photograph."}</p>
              <div className="progress-track"><span /></div>
              <small>This can take several minutes. Keep this page open.</small>
            </div>
          )}

          {!isProcessing && glbUrl && status === "completed" ? (
            <div className="viewer-wrap">
              <AvatarViewer
                key={`${viewerUrl}-${avatarMode}`}
                url={viewerUrl}
                rigged={avatarMode === "rigged"}
                showSkeleton={showSkeleton}
                selectedJoint={selectedJoint}
                rotationDegrees={rotationDegrees}
                onDiagnostics={handleRigDiagnostics}
              />
              <div className="viewer-controls-hint">DRAG TO ROTATE <span>·</span> SCROLL TO ZOOM <span>·</span> RIGHT-CLICK TO PAN</div>
              <div className="viewer-actions">
                <a href={viewerUrl} target="_blank" rel="noreferrer" className="secondary-button">Open GLB ↗</a>
                <button type="button" className="secondary-button" onClick={resetWorkflow}>New reconstruction</button>
              </div>
            </div>
          ) : !isProcessing ? (
            <div className="empty-viewer">
              <div className="wireframe-person" aria-hidden="true">
                <span className="wire-head" /><span className="wire-torso" />
                <span className="wire-arm left" /><span className="wire-arm right" />
                <span className="wire-leg left" /><span className="wire-leg right" />
              </div>
              <strong>Your avatar will appear here</strong>
              <p>Upload a full-body photograph to start reconstruction.</p>
            </div>
          ) : null}

          {status === "completed" && glbUrl && (
            <section className="rig-tools" aria-label="Avatar rig controls">
              <div className="rig-mode-row">
                <span className="rig-tools-title">AVATAR MODE</span>
                <div className="rig-mode-buttons">
                  <button
                    type="button"
                    className={`secondary-button ${avatarMode === "static" ? "selected" : ""}`}
                    onClick={() => {
                      setAvatarMode("static");
                      setRotationDegrees(0);
                      setShowSkeleton(false);
                    }}
                  >
                    Current reconstruction
                  </button>
                  <button
                    type="button"
                    className={`secondary-button ${avatarMode === "rigged" ? "selected" : ""}`}
                    onClick={() => {
                      setAvatarMode("rigged");
                      setRotationDegrees(0);
                      setRigDiagnostics(null);
                    }}
                  >
                    Rig test asset (person_3)
                  </button>
                  <button
                    type="button"
                    className={`secondary-button ${avatarMode === "deformation" ? "selected" : ""}`}
                    onClick={() => {
                      setAvatarMode("deformation");
                      setRotationDegrees(0);
                      setShowSkeleton(false);
                      setRigDiagnostics(null);
                    }}
                  >
                    Joint deformation preview
                  </button>
                </div>
              </div>

              {avatarMode === "rigged" && (
                <>
                  <div className="rig-diagnostics">
                    <span>Skinned meshes: <strong>{rigDiagnostics?.skinnedMeshCount ?? "Loading…"}</strong></span>
                    <span>Bones: <strong>{rigDiagnostics?.boneCount ?? "Loading…"}</strong></span>
                    <span>Skin: <strong>{rigDiagnostics?.skinName ?? "Loading…"}</strong></span>
                  </div>

                  <label className="rig-checkbox">
                    <input
                      type="checkbox"
                      checked={showSkeleton}
                      onChange={(event) => setShowSkeleton(event.target.checked)}
                    />
                    Show skeleton
                  </label>

                  <div className="joint-test">
                    <label htmlFor="joint-index">Joint index (0–126)</label>
                    <select
                      id="joint-index"
                      value={selectedJoint}
                      onChange={(event) => setSelectedJoint(event.target.value)}
                    >
                      {Array.from({ length: 127 }, (_, index) => (
                        <option value={String(index)} key={index}>
                          {`MHR_Joint_${String(index).padStart(3, "0")}`}
                        </option>
                      ))}
                    </select>

                    <label htmlFor="joint-rotation">
                      Test rotation: <strong>{rotationDegrees}°</strong>
                    </label>
                    <input
                      id="joint-rotation"
                      type="range"
                      min="-45"
                      max="45"
                      step="1"
                      value={rotationDegrees}
                      onChange={(event) => setRotationDegrees(Number(event.target.value))}
                    />

                    <button
                      type="button"
                      className="secondary-button"
                      onClick={() => setRotationDegrees(0)}
                    >
                      Reset test rotation
                    </button>
                  </div>

                  <p className="rig-note">
                    Diagnostic rotation only. Joint indices follow the exported skin
                    joint order; anatomical labels are not mapped yet.
                  </p>
                </>
              )}
            </section>
          )}

          {status === "failed" && (
            <div className="error-box result-error">{job?.error || "Reconstruction failed."}</div>
          )}

          {status === "completed" && (
            <div className="completion-strip">
              <span>✓ Reconstruction complete</span>
              <small>Job {jobId.slice(0, 8)}…</small>
            </div>
          )}
        </section>
      </section>

      {recentJobs.length > 0 && (
        <section className="history-section">
          <div className="section-title-row">
            <div><span className="step-label">YOUR WORKSPACE</span><h2>Recent reconstructions</h2></div>
            <span className="history-count">{recentJobs.length} saved in this browser</span>
          </div>
          <div className="history-list">
            {recentJobs.map((item) => (
              <button
                type="button"
                className={`history-item ${item.job_id === jobId ? "active" : ""}`}
                key={item.job_id}
                onClick={() => reopenJob(item.job_id)}
                disabled={busy}
              >
                <span className="history-thumb">3D</span>
                <span className="history-meta">
                  <strong>{item.filename || "Uploaded photograph"}</strong>
                  <small>{item.height_cm ? `${item.height_cm} cm` : "Height not recorded"} · {new Date(item.created_at).toLocaleString()}</small>
                </span>
                <span className="history-open">Open →</span>
              </button>
            ))}
          </div>
          <p className="history-note">History is stored locally in this browser. It does not create a server-side account or sync across devices.</p>
        </section>
      )}

      {status === "completed" && (
        <section className="measurements-section">
          <div className="section-title-row">
            <div><span className="step-label">STEP 03</span><h2>Body measurement report</h2></div>
            <span className={`verification-tag ${heightVerified ? "verified" : "unverified"}`}>
              {heightVerified ? "HEIGHT VERIFIED" : "HEIGHT UNVERIFIED"}
            </span>
          </div>
          {calibration && (
            <p className="calibration-note">
              Height reference: {formatCm(calibration.known_height_cm)}. {calibration.height_calibration_verified
                ? "Calibration has a verification record."
                : "This is user-supplied height and has not been independently verified."}
            </p>
          )}
          {measurementCards.length ? (
            <div className="measurement-grid">
              {measurementCards.map((item) => (
                <article className="measurement-card" key={item.key}>
                  <span>{item.label}</span>
                  <strong>{item.value}</strong>
                  <small>{item.note}</small>
                </article>
              ))}
            </div>
          ) : (
            <div className="empty-report">The reconstruction completed, but no displayable measurement values were returned.</div>
          )}
          <p className="measurement-disclaimer">
            Measurements are geometric estimates from the reconstructed mesh. They are not guaranteed to match tape measurements or clothing sizes. The upper-torso profile is not automatically a standard chest circumference.
          </p>
          {(measurementReport?.calibration?.limitations ||
            job?.measurement_result?.measurements?.calibration?.limitations ||
            []).length > 0 && (
            <ul className="limitations-list">
              {(measurementReport?.calibration?.limitations ||
                job?.measurement_result?.measurements?.calibration?.limitations ||
                []).slice(0, 4).map((item, index) => <li key={index}>{item}</li>)}
            </ul>
          )}
        </section>
      )}

      <footer className="site-footer">
        <span>DRAPEX · 3D BODY RECONSTRUCTION</span>
        <span>Measurements are estimates, not medical or tailoring-grade guarantees.</span>
      </footer>
    </main>
  );
}
