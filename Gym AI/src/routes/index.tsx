import { createFileRoute } from "@tanstack/react-router";
import { useRef, useState, useEffect } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Badge } from "@/components/ui/badge";
import { toast } from "sonner";
import {
  Loader2,
  Upload,
  Link2,
  CheckCircle2,
  XCircle,
  Activity,
  Eye,
  Zap,
  Trophy,
  Sparkles,
  RotateCcw,
} from "lucide-react";
import type { EnhancedVerdict } from "@/lib/detect-gymnastics-advanced.functions";
import {
  initializePoseDetection,
  detectPose,
  analyzeFlip,
  drawPose,
  type PoseData,
  type FlipAnalysis,
} from "@/lib/pose-detection";
import { extractFramesWithMotion, type FrameInfo } from "@/lib/motion-detection";
import { segmentSkills, type SkillSegment } from "@/lib/skill-segmentation";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      {
        title: "Gymnastics Skill Detector — AI-Powered Trick Analysis",
      },
      {
        name: "description",
        content:
          "Upload your gymnastics video and instantly see which skills you performed, with AI pose detection and GPT-4o vision analysis.",
      },
    ],
  }),
  component: Index,
});

interface FrameWithPose extends FrameInfo {
  poseData: PoseData | null;
  flipAnalysis: FlipAnalysis;
  canvas?: HTMLCanvasElement;
}

function Index() {
  const [url, setUrl] = useState("");
  const [loading, setLoading] = useState(false);
  const [stage, setStage] = useState<string>("");
  const [progress, setProgress] = useState(0);
  const [verdict, setVerdict] = useState<EnhancedVerdict | null>(null);
  const [processedFrames, setProcessedFrames] = useState<FrameWithPose[]>([]);
  const [selectedFrame, setSelectedFrame] = useState<number | null>(null);
  const [videoSrc, setVideoSrc] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // Initialize pose detection on mount
  useEffect(() => {
    initializePoseDetection().catch((err) => {
      console.error("Failed to initialize pose detection:", err);
    });
  }, []);

  const processFrameWithPose = async (
    frameInfo: FrameInfo,
    previousPose: PoseData | null
  ): Promise<FrameWithPose> => {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = async () => {
        const canvas = document.createElement("canvas");
        canvas.width = img.width;
        canvas.height = img.height;
        const ctx = canvas.getContext("2d");
        ctx?.drawImage(img, 0, 0);

        try {
          const poseData = await detectPose(canvas);
          const flipAnalysis = analyzeFlip(poseData, previousPose);

          if (poseData) {
            drawPose(canvas, poseData, flipAnalysis);
          }

          resolve({ ...frameInfo, poseData, flipAnalysis, canvas });
        } catch (err) {
          console.error("Pose detection error:", err);
          resolve({
            ...frameInfo,
            poseData: null,
            flipAnalysis: {
              isInverted: false,
              bodyAngle: 0,
              rotationSpeed: 0,
              confidence: 0,
              phase: "none",
            },
          });
        }
      };
      img.onerror = () => {
        resolve({
          ...frameInfo,
          poseData: null,
          flipAnalysis: {
            isInverted: false,
            bodyAngle: 0,
            rotationSpeed: 0,
            confidence: 0,
            phase: "none",
          },
        });
      };
      img.src = frameInfo.dataUrl;
    });
  };

  const run = async (source: File | string) => {
    setLoading(true);
    setVerdict(null);
    setProcessedFrames([]);
    setProgress(0);
    setSelectedFrame(null);

    // Set the video source for display
    if (typeof source === "string") {
      setVideoSrc(source);
    } else {
      setVideoSrc(URL.createObjectURL(source));
    }

    try {
      setStage("Extracting frames with motion detection...");
      setProgress(10);
      const frames = await extractFramesWithMotion(source, 32);

      setStage("Detecting body poses and analyzing flips...");
      setProgress(30);

      const framesWithPose: FrameWithPose[] = [];
      let previousPose: PoseData | null = null;

      for (let i = 0; i < frames.length; i++) {
        const frameWithPose = await processFrameWithPose(frames[i], previousPose);
        framesWithPose.push(frameWithPose);
        previousPose = frameWithPose.poseData;
        setProgress(30 + (i / frames.length) * 40);
      }

      setProcessedFrames(framesWithPose);

      setStage("Analyzing with GPT-4o Vision AI...");
      setProgress(75);

      const poseData = framesWithPose.map((f, i) => ({
        frameIndex: i + 1,
        hasPose: f.poseData !== null,
        flipAnalysis: f.poseData ? f.flipAnalysis : undefined,
        timestamp: f.timestamp,
      }));

      // Segment frames into individual skills (takeoff → landing).
      // Chains produce multiple segments.
      const skillSegments: SkillSegment[] = segmentSkills(
        framesWithPose.map((f, i) => ({
          frameIndex: i + 1,
          timestamp: f.timestamp,
          hasPose: f.poseData !== null,
          flip: f.flipAnalysis,
        }))
      );

      const response = await fetch("/api/detect-gymnastics", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          frames: framesWithPose.map((f) => f.dataUrl),
          poseData: poseData.map((p) => ({
            hasPose: p.hasPose,
            flipAnalysis: p.flipAnalysis,
            timestamp: p.timestamp,
          })),
          skillSegments,
        }),
      });

      if (!response.ok) {
        let errMsg = `Analysis failed (${response.status})`;
        try {
          const errData = await response.json();
          if (errData?.detail) errMsg = errData.detail;
        } catch {
          // ignore
        }
        throw new Error(errMsg);
      }

      const result: EnhancedVerdict = await response.json();

      setProgress(100);
      setVerdict(result);
    } catch (e) {
      const msg = e instanceof Error ? e.message : "Something went wrong";
      toast.error(msg);
      console.error(e);
    } finally {
      setLoading(false);
      setStage("");
      setProgress(0);
    }
  };

  const reset = () => {
    setVerdict(null);
    setProcessedFrames([]);
    setVideoSrc(null);
    setSelectedFrame(null);
    if (fileRef.current) fileRef.current.value = "";
  };

  // Seek video to frame timestamp when frame is selected
  useEffect(() => {
    if (selectedFrame !== null && processedFrames[selectedFrame] && videoRef.current) {
      videoRef.current.currentTime = processedFrames[selectedFrame].timestamp;
    }
  }, [selectedFrame, processedFrames]);

  // Draw selected frame with pose overlay
  useEffect(() => {
    if (selectedFrame !== null && canvasRef.current && processedFrames[selectedFrame]) {
      const frame = processedFrames[selectedFrame];
      const canvas = canvasRef.current;
      const ctx = canvas.getContext("2d");

      if (frame.canvas && ctx) {
        canvas.width = frame.canvas.width;
        canvas.height = frame.canvas.height;
        ctx.drawImage(frame.canvas, 0, 0);
      }
    }
  }, [selectedFrame, processedFrames]);

  const getDifficultyColor = (difficulty?: string) => {
    switch (difficulty) {
      case "elite":
        return "bg-purple-600 hover:bg-purple-700";
      case "advanced":
        return "bg-red-600 hover:bg-red-700";
      case "intermediate":
        return "bg-orange-500 hover:bg-orange-600";
      case "basic":
        return "bg-green-600 hover:bg-green-700";
      default:
        return "bg-gray-500";
    }
  };

  const getTrickIcon = (trickType: string) => {
    if (trickType.includes("flip") || trickType.includes("somersault")) return "🤸";
    if (trickType.includes("twist")) return "🌀";
    if (trickType.includes("aerial")) return "✈️";
    if (trickType.includes("handspring")) return "🙌";
    return "⭐";
  };

  return (
    <main className="min-h-screen bg-gradient-to-br from-slate-50 via-white to-blue-50 dark:from-slate-950 dark:via-slate-900 dark:to-blue-950">
      <div className="mx-auto max-w-4xl px-4 py-8 sm:px-6 sm:py-12">
        {/* Header */}
        <header className="mb-8 text-center" data-testid="page-header">
          <div className="mb-3 flex items-center justify-center gap-2">
            <Badge variant="secondary" className="gap-1" data-testid="badge-pose">
              <Activity className="h-3 w-3" />
              Pose AI
            </Badge>
            <Badge variant="secondary" className="gap-1" data-testid="badge-vision">
              <Eye className="h-3 w-3" />
              GPT-4o
            </Badge>
            <Badge variant="secondary" className="gap-1" data-testid="badge-motion">
              <Zap className="h-3 w-3" />
              Motion
            </Badge>
          </div>
          <h1
            className="text-3xl font-bold tracking-tight text-foreground sm:text-4xl lg:text-5xl"
            data-testid="page-title"
          >
            Gymnastics Skill Detector
          </h1>
          <p className="mt-3 text-base text-muted-foreground sm:text-lg">
            Upload your video and instantly see which skills you performed
          </p>
        </header>

        {/* Upload Card - shown when no video loaded */}
        {!videoSrc && !loading && (
          <Card className="p-6 shadow-lg" data-testid="upload-card">
            <Tabs defaultValue="upload">
              <TabsList className="grid w-full grid-cols-2">
                <TabsTrigger value="upload" data-testid="tab-upload">
                  <Upload className="mr-2 h-4 w-4" />
                  Upload Video
                </TabsTrigger>
                <TabsTrigger value="url" data-testid="tab-url">
                  <Link2 className="mr-2 h-4 w-4" />
                  Video URL
                </TabsTrigger>
              </TabsList>

              <TabsContent value="upload" className="mt-6 space-y-4">
                <label
                  htmlFor="video-upload"
                  className="flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed border-muted-foreground/30 bg-muted/20 p-12 text-center transition-colors hover:border-primary hover:bg-muted/40"
                  data-testid="upload-dropzone"
                >
                  <Upload className="mb-3 h-12 w-12 text-muted-foreground" />
                  <p className="mb-1 text-lg font-semibold">Drop your video here</p>
                  <p className="text-sm text-muted-foreground">
                    or click to browse (MP4, WebM, MOV)
                  </p>
                  <Input
                    id="video-upload"
                    ref={fileRef}
                    type="file"
                    accept="video/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) run(f);
                    }}
                    data-testid="input-video-file"
                  />
                </label>
                <p className="text-center text-xs text-muted-foreground">
                  Best results with clips under 30 seconds
                </p>
              </TabsContent>

              <TabsContent value="url" className="mt-6 space-y-4">
                <div className="flex gap-2">
                  <Input
                    placeholder="https://example.com/video.mp4"
                    value={url}
                    onChange={(e) => setUrl(e.target.value)}
                    data-testid="input-video-url"
                  />
                  <Button
                    onClick={() => url && run(url)}
                    disabled={!url}
                    data-testid="btn-analyze-url"
                  >
                    Analyze
                  </Button>
                </div>
                <p className="text-xs text-muted-foreground">
                  Must be a direct video link with CORS enabled (.mp4, .webm)
                </p>
              </TabsContent>
            </Tabs>
          </Card>
        )}

        {/* Loading State with Video Preview */}
        {loading && (
          <Card className="overflow-hidden p-0 shadow-lg" data-testid="loading-card">
            {videoSrc && (
              <div className="aspect-video w-full bg-black">
                <video
                  src={videoSrc}
                  className="h-full w-full object-contain"
                  autoPlay
                  loop
                  muted
                  playsInline
                  data-testid="video-preview-loading"
                />
              </div>
            )}
            <div className="p-6">
              <div className="mb-3 flex items-center gap-3">
                <Loader2 className="h-5 w-5 animate-spin text-primary" />
                <p className="font-medium" data-testid="loading-stage">
                  {stage}
                </p>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-muted">
                <div
                  className="h-full bg-gradient-to-r from-primary to-blue-500 transition-all duration-300"
                  style={{ width: `${progress}%` }}
                  data-testid="loading-progress-bar"
                />
              </div>
              <p className="mt-2 text-right text-xs text-muted-foreground">
                {Math.round(progress)}%
              </p>
            </div>
          </Card>
        )}

        {/* Main Results: Video + Detected Skills */}
        {verdict && !loading && videoSrc && (
          <div className="space-y-6" data-testid="results-container">
            {/* Video Player */}
            <Card className="overflow-hidden p-0 shadow-xl" data-testid="video-card">
              <div className="aspect-video w-full bg-black">
                <video
                  ref={videoRef}
                  src={videoSrc}
                  controls
                  className="h-full w-full object-contain"
                  playsInline
                  data-testid="video-player"
                />
              </div>

              {/* Detected Skills - directly under the video */}
              <div className="border-t bg-gradient-to-br from-background to-muted/30 p-6">
                <div className="mb-4 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Trophy className="h-5 w-5 text-primary" />
                    <h2
                      className="text-lg font-bold sm:text-xl"
                      data-testid="results-heading"
                    >
                      Detected Skills
                    </h2>
                    {verdict.tricks.length > 1 && (
                      <Badge variant="secondary" data-testid="chain-badge">
                        Chain of {verdict.tricks.length}
                      </Badge>
                    )}
                  </div>
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={reset}
                    data-testid="btn-new-video"
                  >
                    <RotateCcw className="mr-2 h-3 w-3" />
                    New Video
                  </Button>
                </div>

                {/* Skills Grid */}
                {verdict.hasTrick && verdict.tricks.length > 0 ? (
                  <div
                    className="grid gap-3 sm:grid-cols-2"
                    data-testid="skills-grid"
                  >
                    {verdict.tricks.map((trick, i) => (
                      <div
                        key={i}
                        className="group relative overflow-hidden rounded-lg border bg-card p-4 shadow-sm transition-all hover:shadow-md"
                        data-testid={`skill-card-${i}`}
                      >
                        <div className="mb-2 flex items-start justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className="text-2xl" aria-hidden="true">
                              {getTrickIcon(trick.trickType)}
                            </span>
                            <h3
                              className="font-bold text-foreground"
                              data-testid={`skill-name-${i}`}
                            >
                              {trick.name}
                            </h3>
                          </div>
                          {trick.difficulty && (
                            <Badge
                              className={`${getDifficultyColor(trick.difficulty)} text-white shrink-0`}
                              data-testid={`skill-difficulty-${i}`}
                            >
                              {trick.difficulty}
                            </Badge>
                          )}
                        </div>

                        <div className="mb-2 flex flex-wrap gap-1.5">
                          <Badge variant="outline" className="text-xs">
                            {trick.trickType}
                          </Badge>
                          {trick.rotationDegrees ? (
                            <Badge variant="outline" className="text-xs">
                              <RotateCcw className="mr-1 h-3 w-3" />
                              {trick.rotationDegrees}° flip
                            </Badge>
                          ) : null}
                          {trick.twistDegrees && trick.twistDegrees >= 180 ? (
                            <Badge variant="outline" className="text-xs">
                              <Sparkles className="mr-1 h-3 w-3" />
                              {trick.twistDegrees}° twist
                            </Badge>
                          ) : null}
                          <Badge variant="secondary" className="text-xs">
                            {(trick.confidence * 100).toFixed(0)}% confidence
                          </Badge>
                        </div>

                        <p className="text-sm text-muted-foreground line-clamp-2">
                          {trick.description}
                        </p>

                        {trick.frameIndices.length > 0 && (
                          <div className="mt-3 flex flex-wrap gap-1">
                            <span className="text-xs font-medium text-muted-foreground">
                              Frames:
                            </span>
                            {trick.frameIndices.slice(0, 5).map((frameIdx) => (
                              <button
                                key={frameIdx}
                                onClick={() => setSelectedFrame(frameIdx - 1)}
                                className="rounded bg-primary/10 px-1.5 py-0.5 text-xs font-medium text-primary hover:bg-primary/20"
                                data-testid={`btn-frame-${i}-${frameIdx}`}
                              >
                                #{frameIdx}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                ) : (
                  <div
                    className="rounded-lg border bg-muted/30 p-6 text-center"
                    data-testid="no-skills-message"
                  >
                    <XCircle className="mx-auto mb-2 h-10 w-10 text-muted-foreground" />
                    <p className="font-medium">No acrobatic skills detected</p>
                    <p className="text-sm text-muted-foreground">
                      We couldn't identify any flips, twists, or aerial tricks in this video.
                    </p>
                  </div>
                )}

                {/* Quick Verdict Strip */}
                <div
                  className="mt-4 flex flex-wrap items-center gap-3 rounded-lg border bg-muted/20 p-3"
                  data-testid="verdict-strip"
                >
                  {verdict.isGymnastics ? (
                    <CheckCircle2 className="h-5 w-5 shrink-0 text-green-600" />
                  ) : (
                    <XCircle className="h-5 w-5 shrink-0 text-orange-500" />
                  )}
                  <div className="flex-1">
                    <p className="text-sm font-medium" data-testid="verdict-text">
                      {verdict.isGymnastics ? "Gymnastics content" : "Not gymnastics"}
                      <span className="ml-2 text-xs text-muted-foreground">
                        ({(verdict.confidence * 100).toFixed(0)}% confidence)
                      </span>
                    </p>
                    {verdict.disciplines.length > 0 && (
                      <div className="mt-1 flex flex-wrap gap-1">
                        {verdict.disciplines.map((d) => (
                          <Badge key={d} variant="outline" className="text-xs">
                            {d}
                          </Badge>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </Card>

            {/* Selected Frame Pose Overlay */}
            {selectedFrame !== null && processedFrames[selectedFrame] && (
              <Card className="p-5" data-testid="frame-detail-card">
                <div className="mb-3 flex items-center justify-between">
                  <h3 className="flex items-center gap-2 text-sm font-semibold">
                    <Sparkles className="h-4 w-4 text-primary" />
                    Frame {selectedFrame + 1} Pose Analysis
                  </h3>
                  <Badge variant="outline" className="text-xs">
                    {processedFrames[selectedFrame].timestamp.toFixed(2)}s
                  </Badge>
                </div>
                <canvas
                  ref={canvasRef}
                  className="mx-auto max-w-full rounded border bg-black"
                  data-testid="pose-canvas"
                />
                <div className="mt-3 flex flex-wrap gap-2 text-xs">
                  <Badge variant="secondary">
                    Phase: {processedFrames[selectedFrame].flipAnalysis.phase}
                  </Badge>
                  <Badge variant="secondary">
                    Body Angle: {Math.round(processedFrames[selectedFrame].flipAnalysis.bodyAngle)}°
                  </Badge>
                  <Badge variant="secondary">
                    {processedFrames[selectedFrame].poseData ? "Pose detected" : "No pose"}
                  </Badge>
                </div>
              </Card>
            )}

            {/* AI Reasoning */}
            {verdict.reasoning && (
              <Card className="p-4" data-testid="ai-reasoning-card">
                <p className="text-sm text-foreground/80">
                  <span className="font-medium">AI Analysis: </span>
                  {verdict.reasoning}
                </p>
              </Card>
            )}

            {/* Frame Timeline */}
            {verdict.frameBreakdown.length > 0 && (
              <Card className="p-5" data-testid="frame-timeline-card">
                <h3 className="mb-3 text-sm font-semibold uppercase tracking-wide text-muted-foreground">
                  Frame Timeline
                </h3>
                <div className="grid grid-cols-7 gap-1.5 sm:grid-cols-10 md:grid-cols-14">
                  {verdict.frameBreakdown.map((frame) => {
                    const phaseColor =
                      frame.phase === "rotation"
                        ? "bg-red-500"
                        : frame.phase === "takeoff"
                          ? "bg-orange-500"
                          : frame.phase === "landing"
                            ? "bg-yellow-500"
                            : frame.hasPose
                              ? "bg-green-500/40"
                              : "bg-muted";
                    return (
                      <button
                        key={frame.frameIndex}
                        onClick={() => setSelectedFrame(frame.frameIndex - 1)}
                        className={`aspect-square rounded ${phaseColor} text-xs font-medium transition-all hover:scale-110 ${
                          selectedFrame === frame.frameIndex - 1
                            ? "ring-2 ring-primary ring-offset-2"
                            : ""
                        }`}
                        title={`Frame ${frame.frameIndex} - ${frame.phase} (${frame.timestamp.toFixed(2)}s)`}
                        data-testid={`timeline-frame-${frame.frameIndex}`}
                      >
                        {frame.frameIndex}
                      </button>
                    );
                  })}
                </div>
                <div className="mt-3 flex flex-wrap gap-3 text-xs text-muted-foreground">
                  <div className="flex items-center gap-1">
                    <div className="h-3 w-3 rounded bg-red-500" />
                    Rotation
                  </div>
                  <div className="flex items-center gap-1">
                    <div className="h-3 w-3 rounded bg-orange-500" />
                    Takeoff
                  </div>
                  <div className="flex items-center gap-1">
                    <div className="h-3 w-3 rounded bg-yellow-500" />
                    Landing
                  </div>
                  <div className="flex items-center gap-1">
                    <div className="h-3 w-3 rounded bg-green-500/40" />
                    Standing
                  </div>
                </div>
              </Card>
            )}
          </div>
        )}

        {/* Footer info when no video */}
        {!videoSrc && !loading && (
          <div className="mt-8 grid gap-4 sm:grid-cols-3" data-testid="feature-cards">
            <Card className="p-4">
              <Activity className="mb-2 h-7 w-7 text-primary" />
              <h3 className="mb-1 text-sm font-semibold">Pose Detection</h3>
              <p className="text-xs text-muted-foreground">
                MediaPipe tracks 33 body landmarks
              </p>
            </Card>
            <Card className="p-4">
              <Zap className="mb-2 h-7 w-7 text-primary" />
              <h3 className="mb-1 text-sm font-semibold">Motion Analysis</h3>
              <p className="text-xs text-muted-foreground">
                Smart frame selection for high-action moments
              </p>
            </Card>
            <Card className="p-4">
              <Eye className="mb-2 h-7 w-7 text-primary" />
              <h3 className="mb-1 text-sm font-semibold">GPT-4o Vision</h3>
              <p className="text-xs text-muted-foreground">
                AI classifies tricks and difficulty
              </p>
            </Card>
          </div>
        )}
      </div>
    </main>
  );
}
