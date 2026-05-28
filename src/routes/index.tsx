import { createFileRoute } from "@tanstack/react-router";
import { useServerFn } from "@tanstack/react-start";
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
} from "lucide-react";
import { detectGymnasticsAdvanced } from "@/lib/detect-gymnastics-advanced.functions";
import type { EnhancedVerdict, TrickDetection } from "@/lib/detect-gymnastics-advanced.functions";
import {
  initializePoseDetection,
  detectPose,
  analyzeFlip,
  drawPose,
  type PoseData,
  type FlipAnalysis,
} from "@/lib/pose-detection";
import { extractFramesWithMotion, type FrameInfo } from "@/lib/motion-detection";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      {
        title: "Advanced Gymnastics AI Detector — Pose + Vision Analysis",
      },
      {
        name: "description",
        content:
          "Upload a video and get advanced flip detection using AI pose estimation + GPT-4o vision analysis.",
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
  const detect = useServerFn(detectGymnasticsAdvanced);
  const [url, setUrl] = useState("");
  const [loading, setLoading] = useState(false);
  const [stage, setStage] = useState<string>("");
  const [progress, setProgress] = useState(0);
  const [verdict, setVerdict] = useState<EnhancedVerdict | null>(null);
  const [processedFrames, setProcessedFrames] = useState<FrameWithPose[]>([]);
  const [selectedFrame, setSelectedFrame] = useState<number | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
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

          // Draw pose overlay
          if (poseData) {
            drawPose(canvas, poseData, flipAnalysis);
          }

          resolve({
            ...frameInfo,
            poseData,
            flipAnalysis,
            canvas,
          });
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

    try {
      // Step 1: Extract frames with motion detection
      setStage("🎬 Extracting frames with motion detection...");
      setProgress(10);
      const frames = await extractFramesWithMotion(source, 28);

      // Step 2: Process each frame with pose detection
      setStage("🧍 Detecting body poses and analyzing flips...");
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

      // Step 3: Send to AI for analysis
      setStage("🤖 Analyzing with GPT-4o Vision AI...");
      setProgress(75);

      const poseData = framesWithPose.map((f) => ({
        hasPose: f.poseData !== null,
        flipAnalysis: f.poseData ? f.flipAnalysis : undefined,
        timestamp: f.timestamp,
      }));

      const result = await detect({
        data: {
          frames: framesWithPose.map((f) => f.dataUrl),
          poseData,
        },
      });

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
        return "bg-purple-500";
      case "advanced":
        return "bg-red-500";
      case "intermediate":
        return "bg-orange-500";
      case "basic":
        return "bg-green-500";
      default:
        return "bg-gray-500";
    }
  };

  return (
    <main className="min-h-screen bg-gradient-to-br from-background via-background to-muted">
      <div className="mx-auto max-w-5xl px-6 py-16">
        <header className="mb-10 text-center">
          <div className="mb-4 flex items-center justify-center gap-2">
            <Badge variant="secondary" className="gap-1">
              <Activity className="h-3 w-3" />
              Pose Detection
            </Badge>
            <Badge variant="secondary" className="gap-1">
              <Eye className="h-3 w-3" />
              GPT-4o Vision
            </Badge>
            <Badge variant="secondary" className="gap-1">
              <Zap className="h-3 w-3" />
              Motion Analysis
            </Badge>
          </div>
          <h1 className="text-4xl font-bold tracking-tight text-foreground sm:text-5xl lg:text-6xl">
            Advanced Gymnastics Flip Detector
          </h1>
          <p className="mt-4 text-lg text-muted-foreground">
            Upload a video for advanced analysis using pose estimation + AI vision to detect flips
            with high accuracy
          </p>
        </header>

        <Card className="p-6 shadow-lg">
          <Tabs defaultValue="upload">
            <TabsList className="grid w-full grid-cols-2">
              <TabsTrigger value="upload">
                <Upload className="mr-2 h-4 w-4" />
                Upload Video
              </TabsTrigger>
              <TabsTrigger value="url">
                <Link2 className="mr-2 h-4 w-4" />
                Video URL
              </TabsTrigger>
            </TabsList>

            <TabsContent value="upload" className="mt-6 space-y-4">
              <Input
                ref={fileRef}
                type="file"
                accept="video/*"
                disabled={loading}
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) run(f);
                }}
              />
              <p className="text-xs text-muted-foreground">
                Best results with clips under 30 seconds. Processing includes pose detection and AI
                analysis.
              </p>
            </TabsContent>

            <TabsContent value="url" className="mt-6 space-y-4">
              <div className="flex gap-2">
                <Input
                  placeholder="https://example.com/video.mp4"
                  value={url}
                  onChange={(e) => setUrl(e.target.value)}
                  disabled={loading}
                />
                <Button onClick={() => url && run(url)} disabled={loading || !url}>
                  Analyze
                </Button>
              </div>
              <p className="text-xs text-muted-foreground">
                Must be a direct video link (.mp4, .webm) with CORS enabled.
              </p>
            </TabsContent>
          </Tabs>

          {loading && (
            <div className="mt-6 space-y-3">
              <div className="flex items-center gap-2 text-sm text-muted-foreground">
                <Loader2 className="h-4 w-4 animate-spin" />
                {stage}
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-muted">
                <div
                  className="h-full bg-primary transition-all duration-300"
                  style={{ width: `${progress}%` }}
                />
              </div>
            </div>
          )}

          {verdict && !loading && (
            <div className="mt-8 space-y-6">
              {/* Main Result */}
              <div className="rounded-lg border bg-muted/30 p-5">
                <div className="flex items-center gap-3">
                  {verdict.isGymnastics ? (
                    <CheckCircle2 className="h-8 w-8 shrink-0 text-primary" />
                  ) : (
                    <XCircle className="h-8 w-8 shrink-0 text-destructive" />
                  )}
                  <div className="flex-1">
                    <p className="text-lg font-semibold">
                      {verdict.isGymnastics ? "Gymnastics Detected" : "Not Gymnastics"}
                    </p>
                    <p className="text-sm text-muted-foreground">
                      Confidence: {(verdict.confidence * 100).toFixed(0)}%
                    </p>
                  </div>
                </div>

                {verdict.disciplines.length > 0 && (
                  <div className="mt-4 flex flex-wrap gap-2">
                    {verdict.disciplines.map((d) => (
                      <Badge key={d} variant="outline">
                        {d}
                      </Badge>
                    ))}
                  </div>
                )}
              </div>

              {/* Tricks Detected */}
              <div className="rounded-lg border bg-background p-5">
                <h3 className="mb-4 flex items-center gap-2 text-sm font-medium uppercase tracking-wide text-muted-foreground">
                  <Activity className="h-4 w-4" />
                  Detected Tricks
                </h3>

                {verdict.hasTrick && verdict.tricks.length > 0 ? (
                  <div className="space-y-4">
                    {verdict.tricks.map((trick, i) => (
                      <div key={i} className="rounded-md border bg-muted/20 p-4">
                        <div className="mb-2 flex flex-wrap items-center gap-2">
                          <span className="text-lg font-semibold text-foreground">
                            {trick.name}
                          </span>
                          <Badge variant="secondary">
                            {(trick.confidence * 100).toFixed(0)}% confidence
                          </Badge>
                          {trick.difficulty && (
                            <Badge className={getDifficultyColor(trick.difficulty)}>
                              {trick.difficulty}
                            </Badge>
                          )}
                          {trick.trickType && (
                            <Badge variant="outline">{trick.trickType}</Badge>
                          )}
                        </div>

                        {trick.rotationDegrees && (
                          <p className="mb-2 text-sm text-muted-foreground">
                            Rotation: {trick.rotationDegrees}°
                          </p>
                        )}

                        <p className="text-sm text-foreground/90">{trick.description}</p>

                        {trick.frameIndices.length > 0 && (
                          <div className="mt-3 flex flex-wrap gap-1">
                            {trick.frameIndices.map((frameIdx) => (
                              <button
                                key={frameIdx}
                                onClick={() => setSelectedFrame(frameIdx - 1)}
                                className="rounded bg-primary/20 px-2 py-1 text-xs font-medium hover:bg-primary/30"
                              >
                                Frame {frameIdx}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-sm text-muted-foreground">
                    No flips or acrobatic tricks detected in this video.
                  </p>
                )}
              </div>

              {/* Pose Detection Summary */}
              <div className="rounded-lg border bg-background p-5">
                <h3 className="mb-3 text-sm font-medium uppercase tracking-wide text-muted-foreground">
                  Pose Detection Summary
                </h3>
                <p className="text-sm text-foreground/80">{verdict.poseDetectionSummary}</p>
              </div>

              {/* Frame Breakdown */}
              {verdict.frameBreakdown.length > 0 && (
                <div className="rounded-lg border bg-background p-5">
                  <h3 className="mb-4 text-sm font-medium uppercase tracking-wide text-muted-foreground">
                    Frame-by-Frame Analysis
                  </h3>
                  <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                    {verdict.frameBreakdown.map((frame) => (
                      <button
                        key={frame.frameIndex}
                        onClick={() => setSelectedFrame(frame.frameIndex - 1)}
                        className={`rounded border p-3 text-left text-xs transition-colors hover:bg-muted/50 ${
                          selectedFrame === frame.frameIndex - 1
                            ? "border-primary bg-primary/10"
                            : "border-border"
                        }`}
                      >
                        <div className="mb-1 flex items-center justify-between">
                          <span className="font-semibold">Frame {frame.frameIndex}</span>
                          {frame.phase !== "none" && (
                            <Badge
                              variant="outline"
                              className="text-xs"
                            >
                              {frame.phase}
                            </Badge>
                          )}
                        </div>
                        <p className="text-muted-foreground">
                          {frame.timestamp.toFixed(2)}s • {Math.round(frame.bodyAngle)}°
                        </p>
                        {!frame.hasPose && (
                          <p className="mt-1 text-yellow-600">No pose detected</p>
                        )}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Selected Frame Display */}
              {selectedFrame !== null && processedFrames[selectedFrame] && (
                <div className="rounded-lg border bg-background p-5">
                  <h3 className="mb-3 text-sm font-medium uppercase tracking-wide text-muted-foreground">
                    Frame {selectedFrame + 1} with Pose Overlay
                  </h3>
                  <canvas
                    ref={canvasRef}
                    className="mx-auto max-w-full rounded border"
                  />
                </div>
              )}

              {/* AI Reasoning */}
              {verdict.reasoning && (
                <div className="rounded-lg border bg-muted/30 p-4">
                  <p className="text-sm text-foreground/80">
                    <span className="font-medium">AI Analysis: </span>
                    {verdict.reasoning}
                  </p>
                </div>
              )}
            </div>
          )}
        </Card>

        {/* Features Info */}
        <div className="mt-8 grid gap-4 sm:grid-cols-3">
          <Card className="p-4">
            <Activity className="mb-2 h-8 w-8 text-primary" />
            <h3 className="mb-1 font-semibold">Pose Detection</h3>
            <p className="text-xs text-muted-foreground">
              MediaPipe tracks 33 body landmarks to detect flips mathematically
            </p>
          </Card>
          <Card className="p-4">
            <Zap className="mb-2 h-8 w-8 text-primary" />
            <h3 className="mb-1 font-semibold">Motion Analysis</h3>
            <p className="text-xs text-muted-foreground">
              Smart frame selection prioritizes high-motion moments
            </p>
          </Card>
          <Card className="p-4">
            <Eye className="mb-2 h-8 w-8 text-primary" />
            <h3 className="mb-1 font-semibold">GPT-4o Vision</h3>
            <p className="text-xs text-muted-foreground">
              Advanced AI classifies trick types and difficulty levels
            </p>
          </Card>
        </div>
      </div>
    </main>
  );
}
