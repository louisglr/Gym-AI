// Pose detection utilities using MediaPipe
import { PoseLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

let poseLandmarker: PoseLandmarker | null = null;

export interface PoseData {
  landmarks: Array<{ x: number; y: number; z: number; visibility: number }>;
  worldLandmarks: Array<{ x: number; y: number; z: number; visibility: number }>;
}

export interface FlipAnalysis {
  isInverted: boolean;
  bodyAngle: number; // degrees from vertical
  rotationSpeed: number; // degrees per frame
  confidence: number;
  phase: "takeoff" | "rotation" | "landing" | "none";
}

export async function initializePoseDetection() {
  if (poseLandmarker) return poseLandmarker;

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm"
  );

  poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
      delegate: "GPU",
    },
    runningMode: "IMAGE",
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

  return poseLandmarker;
}

export async function detectPose(imageData: HTMLCanvasElement | HTMLImageElement): Promise<PoseData | null> {
  if (!poseLandmarker) {
    await initializePoseDetection();
  }

  if (!poseLandmarker) return null;

  const result = poseLandmarker.detect(imageData);

  if (!result.landmarks || result.landmarks.length === 0) {
    return null;
  }

  return {
    landmarks: result.landmarks[0].map((lm) => ({
      x: lm.x,
      y: lm.y,
      z: lm.z,
      visibility: lm.visibility ?? 0,
    })),
    worldLandmarks: result.worldLandmarks?.[0]?.map((lm) => ({
      x: lm.x,
      y: lm.y,
      z: lm.z,
      visibility: lm.visibility ?? 0,
    })) ?? [],
  };
}

// Analyze if a flip is occurring based on pose landmarks
export function analyzeFlip(
  currentPose: PoseData | null,
  previousPose: PoseData | null
): FlipAnalysis {
  if (!currentPose || !currentPose.landmarks || currentPose.landmarks.length < 33) {
    return {
      isInverted: false,
      bodyAngle: 0,
      rotationSpeed: 0,
      confidence: 0,
      phase: "none",
    };
  }

  const landmarks = currentPose.landmarks;

  // Key landmarks for flip detection
  const nose = landmarks[0];
  const leftShoulder = landmarks[11];
  const rightShoulder = landmarks[12];
  const leftHip = landmarks[23];
  const rightHip = landmarks[24];
  const leftAnkle = landmarks[27];
  const rightAnkle = landmarks[28];

  // Calculate center points
  const shoulderCenter = {
    x: (leftShoulder.x + rightShoulder.x) / 2,
    y: (leftShoulder.y + rightShoulder.y) / 2,
  };

  const hipCenter = {
    x: (leftHip.x + rightHip.x) / 2,
    y: (leftHip.y + rightHip.y) / 2,
  };

  const ankleCenter = {
    x: (leftAnkle.x + rightAnkle.x) / 2,
    y: (leftAnkle.y + rightAnkle.y) / 2,
  };

  // Calculate body angle (0 = vertical upright, 90 = horizontal, 180 = inverted)
  const torsoVector = {
    x: hipCenter.x - shoulderCenter.x,
    y: hipCenter.y - shoulderCenter.y,
  };

  const bodyAngle = Math.abs(Math.atan2(torsoVector.x, torsoVector.y) * (180 / Math.PI));

  // Check if inverted (head below hips or extreme angle)
  const isInverted = nose.y > hipCenter.y || bodyAngle > 135;

  // Check if feet are above shoulders (airborne with rotation)
  const feetAboveShoulders = ankleCenter.y < shoulderCenter.y;

  // Calculate rotation speed if we have previous frame
  let rotationSpeed = 0;
  if (previousPose && previousPose.landmarks && previousPose.landmarks.length >= 33) {
    const prevLandmarks = previousPose.landmarks;
    const prevLeftShoulder = prevLandmarks[11];
    const prevRightShoulder = prevLandmarks[12];
    const prevLeftHip = prevLandmarks[23];
    const prevRightHip = prevLandmarks[24];

    const prevShoulderCenter = {
      x: (prevLeftShoulder.x + prevRightShoulder.x) / 2,
      y: (prevLeftShoulder.y + prevRightShoulder.y) / 2,
    };

    const prevHipCenter = {
      x: (prevLeftHip.x + prevRightHip.x) / 2,
      y: (prevLeftHip.y + prevRightHip.y) / 2,
    };

    const prevTorsoVector = {
      x: prevHipCenter.x - prevShoulderCenter.x,
      y: prevHipCenter.y - prevShoulderCenter.y,
    };

    const prevBodyAngle = Math.abs(Math.atan2(prevTorsoVector.x, prevTorsoVector.y) * (180 / Math.PI));
    rotationSpeed = Math.abs(bodyAngle - prevBodyAngle);
  }

  // Determine flip phase
  let phase: "takeoff" | "rotation" | "landing" | "none" = "none";
  let confidence = 0;

  if (isInverted || feetAboveShoulders) {
    phase = "rotation";
    confidence = 0.9;
  } else if (bodyAngle > 45 && bodyAngle < 90 && rotationSpeed > 10) {
    phase = "takeoff";
    confidence = 0.7;
  } else if (bodyAngle > 30 && rotationSpeed > 5) {
    phase = "landing";
    confidence = 0.6;
  }

  return {
    isInverted,
    bodyAngle,
    rotationSpeed,
    confidence,
    phase,
  };
}

// Draw pose landmarks on canvas for visualization
export function drawPose(
  canvas: HTMLCanvasElement,
  poseData: PoseData | null,
  flipAnalysis: FlipAnalysis
): void {
  if (!poseData || !poseData.landmarks) return;

  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const landmarks = poseData.landmarks;
  const width = canvas.width;
  const height = canvas.height;

  // Choose color based on flip detection
  const color = flipAnalysis.phase === "rotation" ? "#ff0000" : 
                flipAnalysis.phase === "takeoff" ? "#ff6600" :
                flipAnalysis.phase === "landing" ? "#ffcc00" : "#00ff00";

  // Draw connections
  const connections = [
    [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], // arms
    [11, 23], [12, 24], [23, 24], // torso
    [23, 25], [25, 27], [24, 26], [26, 28], // legs
    [0, 11], [0, 12], // neck
  ];

  ctx.strokeStyle = color;
  ctx.lineWidth = 3;

  connections.forEach(([start, end]) => {
    const startLm = landmarks[start];
    const endLm = landmarks[end];
    if (startLm && endLm && startLm.visibility > 0.5 && endLm.visibility > 0.5) {
      ctx.beginPath();
      ctx.moveTo(startLm.x * width, startLm.y * height);
      ctx.lineTo(endLm.x * width, endLm.y * height);
      ctx.stroke();
    }
  });

  // Draw landmarks
  ctx.fillStyle = color;
  landmarks.forEach((lm, i) => {
    if (lm.visibility > 0.5) {
      ctx.beginPath();
      ctx.arc(lm.x * width, lm.y * height, 5, 0, 2 * Math.PI);
      ctx.fill();
    }
  });

  // Draw flip phase label
  if (flipAnalysis.phase !== "none") {
    ctx.fillStyle = color;
    ctx.font = "bold 20px Arial";
    ctx.fillText(
      `${flipAnalysis.phase.toUpperCase()} (${Math.round(flipAnalysis.bodyAngle)}°)`,
      10,
      30
    );
  }
}
