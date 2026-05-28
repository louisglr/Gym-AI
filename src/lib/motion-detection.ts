// Motion detection utilities for smart frame selection

export interface FrameInfo {
  timestamp: number;
  dataUrl: string;
  motionScore: number;
  isKeyFrame: boolean;
}

// Calculate motion between two frames
function calculateMotion(
  imageData1: ImageData,
  imageData2: ImageData
): number {
  const data1 = imageData1.data;
  const data2 = imageData2.data;
  let totalDiff = 0;
  let pixelCount = 0;

  // Sample every 4th pixel for performance
  for (let i = 0; i < data1.length; i += 16) {
    const r1 = data1[i];
    const g1 = data1[i + 1];
    const b1 = data1[i + 2];

    const r2 = data2[i];
    const g2 = data2[i + 1];
    const b2 = data2[i + 2];

    const diff = Math.abs(r1 - r2) + Math.abs(g1 - g2) + Math.abs(b1 - b2);
    totalDiff += diff;
    pixelCount++;
  }

  return totalDiff / pixelCount / 255; // Normalize to 0-3
}

// Extract frames with motion detection
export async function extractFramesWithMotion(
  source: File | string,
  targetFrameCount = 28
): Promise<FrameInfo[]> {
  return new Promise((resolve, reject) => {
    const video = document.createElement("video");
    video.crossOrigin = "anonymous";
    video.muted = true;
    video.playsInline = true;
    video.preload = "auto";

    const cleanup = () => {
      if (typeof source !== "string") URL.revokeObjectURL(video.src);
    };

    video.onerror = () => {
      cleanup();
      reject(
        new Error(
          "Could not load video. If using a URL, it must be a direct video link with CORS enabled."
        )
      );
    };

    video.onloadedmetadata = async () => {
      const duration = video.duration;
      if (!isFinite(duration) || duration <= 0) {
        cleanup();
        reject(new Error("Invalid video duration"));
        return;
      }

      const canvas = document.createElement("canvas");
      const w = (canvas.width = Math.min(768, video.videoWidth || 768));
      const h = (canvas.height = Math.round(
        w * ((video.videoHeight || 512) / (video.videoWidth || 512))
      ));
      const ctx = canvas.getContext("2d", { willReadFrequently: true })!;

      // First pass: sample more frames to detect motion
      const samplingCount = targetFrameCount * 2; // Sample 2x frames
      const allFrames: FrameInfo[] = [];
      let previousImageData: ImageData | null = null;

      for (let i = 1; i <= samplingCount; i++) {
        const t = (duration * i) / (samplingCount + 1);

        await new Promise<void>((res, rej) => {
          const onSeeked = () => {
            video.removeEventListener("seeked", onSeeked);
            try {
              ctx.drawImage(video, 0, 0, w, h);
              const dataUrl = canvas.toDataURL("image/jpeg", 0.92);
              const currentImageData = ctx.getImageData(0, 0, w, h);

              let motionScore = 0;
              if (previousImageData) {
                motionScore = calculateMotion(previousImageData, currentImageData);
              }

              allFrames.push({
                timestamp: t,
                dataUrl,
                motionScore,
                isKeyFrame: false,
              });

              previousImageData = currentImageData;
              res();
            } catch (e) {
              rej(e);
            }
          };
          video.addEventListener("seeked", onSeeked);
          video.currentTime = t;
        });
      }

      // Second pass: select key frames based on motion
      // Sort by motion score and select top frames + evenly distributed frames
      const sortedByMotion = [...allFrames].sort(
        (a, b) => b.motionScore - a.motionScore
      );

      const keyFrameCount = Math.floor(targetFrameCount * 0.6); // 60% high-motion frames
      const evenFrameCount = targetFrameCount - keyFrameCount; // 40% evenly distributed

      // Select top motion frames
      const highMotionFrames = sortedByMotion.slice(0, keyFrameCount);
      highMotionFrames.forEach((f) => (f.isKeyFrame = true));

      // Select evenly distributed frames from remaining
      const remainingFrames = allFrames.filter((f) => !f.isKeyFrame);
      const step = Math.max(1, Math.floor(remainingFrames.length / evenFrameCount));
      const evenFrames: FrameInfo[] = [];

      for (let i = 0; i < evenFrameCount && i * step < remainingFrames.length; i++) {
        evenFrames.push(remainingFrames[i * step]);
      }

      // Combine and sort by timestamp
      const selectedFrames = [...highMotionFrames, ...evenFrames].sort(
        (a, b) => a.timestamp - b.timestamp
      );

      cleanup();
      resolve(selectedFrames.slice(0, targetFrameCount));
    };

    video.src = typeof source === "string" ? source : URL.createObjectURL(source);
  });
}

// Extract regular frames (fallback method)
export async function extractFramesRegular(
  source: File | string,
  count = 28
): Promise<FrameInfo[]> {
  return new Promise((resolve, reject) => {
    const video = document.createElement("video");
    video.crossOrigin = "anonymous";
    video.muted = true;
    video.playsInline = true;
    video.preload = "auto";

    const cleanup = () => {
      if (typeof source !== "string") URL.revokeObjectURL(video.src);
    };

    video.onerror = () => {
      cleanup();
      reject(
        new Error(
          "Could not load video. If using a URL, it must be a direct video link with CORS enabled."
        )
      );
    };

    video.onloadedmetadata = async () => {
      const duration = video.duration;
      if (!isFinite(duration) || duration <= 0) {
        cleanup();
        reject(new Error("Invalid video duration"));
        return;
      }

      const canvas = document.createElement("canvas");
      const w = (canvas.width = Math.min(768, video.videoWidth || 768));
      const h = (canvas.height = Math.round(
        w * ((video.videoHeight || 512) / (video.videoWidth || 512))
      ));
      const ctx = canvas.getContext("2d")!;
      const frames: FrameInfo[] = [];

      for (let i = 1; i <= count; i++) {
        const t = (duration * i) / (count + 1);
        await new Promise<void>((res, rej) => {
          const onSeeked = () => {
            video.removeEventListener("seeked", onSeeked);
            try {
              ctx.drawImage(video, 0, 0, w, h);
              frames.push({
                timestamp: t,
                dataUrl: canvas.toDataURL("image/jpeg", 0.92),
                motionScore: 0,
                isKeyFrame: false,
              });
              res();
            } catch (e) {
              rej(e);
            }
          };
          video.addEventListener("seeked", onSeeked);
          video.currentTime = t;
        });
      }

      cleanup();
      resolve(frames);
    };

    video.src = typeof source === "string" ? source : URL.createObjectURL(source);
  });
}
