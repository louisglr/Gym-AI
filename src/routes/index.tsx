import { createFileRoute } from "@tanstack/react-router";
import { useServerFn } from "@tanstack/react-start";
import { useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Badge } from "@/components/ui/badge";
import { toast } from "sonner";
import { Loader2, Upload, Link2, CheckCircle2, XCircle } from "lucide-react";
import { detectGymnastics } from "@/lib/detect-gymnastics.functions";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Gymnastics Video Detector — AI" },
      { name: "description", content: "Upload a video or paste a URL and let AI tell you if it contains gymnastics." },
    ],
  }),
  component: Index,
});

type Verdict = Awaited<ReturnType<typeof detectGymnastics>>;

async function extractFrames(source: File | string, count = 14): Promise<string[]> {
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
      reject(new Error("Could not load video. If using a URL, it must be a direct video link with CORS enabled."));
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
      const h = (canvas.height = Math.round(w * ((video.videoHeight || 512) / (video.videoWidth || 512))));
      const ctx = canvas.getContext("2d")!;
      const frames: string[] = [];

      for (let i = 1; i <= count; i++) {
        const t = (duration * i) / (count + 1);
        await new Promise<void>((res, rej) => {
          const onSeeked = () => {
            video.removeEventListener("seeked", onSeeked);
            try {
              ctx.drawImage(video, 0, 0, w, h);
              frames.push(canvas.toDataURL("image/jpeg", 0.85));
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

function Index() {
  const detect = useServerFn(detectGymnastics);
  const [url, setUrl] = useState("");
  const [loading, setLoading] = useState(false);
  const [stage, setStage] = useState<string>("");
  const [verdict, setVerdict] = useState<Verdict | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const run = async (source: File | string) => {
    setLoading(true);
    setVerdict(null);
    try {
      setStage("Extracting frames…");
      const frames = await extractFrames(source);
      setStage("Analyzing with AI…");
      const result = await detect({ data: { frames } });
      setVerdict(result);
    } catch (e) {
      const msg = e instanceof Error ? e.message : "Something went wrong";
      toast.error(msg);
    } finally {
      setLoading(false);
      setStage("");
    }
  };

  return (
    <main className="min-h-screen bg-background">
      <div className="mx-auto max-w-2xl px-6 py-16">
        <header className="mb-10 text-center">
          <Badge variant="secondary" className="mb-4">AI-powered</Badge>
          <h1 className="text-4xl font-bold tracking-tight text-foreground sm:text-5xl">
            Gymnastics Video Detector
          </h1>
          <p className="mt-3 text-muted-foreground">
            Upload a video or paste a direct link. AI samples key frames and tells you if it's gymnastics.
          </p>
        </header>

        <Card className="p-6">
          <Tabs defaultValue="upload">
            <TabsList className="grid w-full grid-cols-2">
              <TabsTrigger value="upload"><Upload className="mr-2 h-4 w-4" />Upload</TabsTrigger>
              <TabsTrigger value="url"><Link2 className="mr-2 h-4 w-4" />URL</TabsTrigger>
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
                Tip: short clips (under ~30s) work fastest. Processing happens in your browser before sending frames to AI.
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
                Must be a direct video link (e.g. .mp4) with CORS enabled. YouTube/Vimeo page URLs are not supported.
              </p>
            </TabsContent>
          </Tabs>

          {loading && (
            <div className="mt-6 flex items-center gap-2 text-sm text-muted-foreground">
              <Loader2 className="h-4 w-4 animate-spin" />
              {stage}
            </div>
          )}

          {verdict && !loading && (
            <div className="mt-8 space-y-4 rounded-lg border bg-muted/30 p-5">
              <div className="flex items-center gap-3">
                {verdict.isGymnastics ? (
                  <CheckCircle2 className="h-8 w-8 text-primary" />
                ) : (
                  <XCircle className="h-8 w-8 text-destructive" />
                )}
                <div>
                  <p className="text-lg font-semibold">
                    {verdict.isGymnastics ? "Gymnastics detected" : "Not gymnastics"}
                  </p>
                  <p className="text-sm text-muted-foreground">
                    Confidence: {(verdict.confidence * 100).toFixed(0)}%
                  </p>
                </div>
              </div>
              {verdict.disciplines.length > 0 && (
                <div className="flex flex-wrap gap-2">
                  {verdict.disciplines.map((d) => (
                    <Badge key={d} variant="outline">{d}</Badge>
                  ))}
                </div>
              )}

              <div className="rounded-md border bg-background/60 p-3">
                <p className="mb-2 text-xs font-medium uppercase tracking-wide text-muted-foreground">
                  Trick detection
                </p>
                {verdict.hasTrick && verdict.tricks.length > 0 ? (
                  <ul className="space-y-2">
                    {verdict.tricks.map((t, i) => (
                      <li key={i} className="text-sm">
                        <div className="flex items-center gap-2">
                          <span className="font-semibold text-foreground">{t.name}</span>
                          <Badge variant="secondary" className="text-xs">
                            {(t.confidence * 100).toFixed(0)}%
                          </Badge>
                        </div>
                        {t.description && (
                          <p className="text-muted-foreground">{t.description}</p>
                        )}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-sm text-muted-foreground">No somersault, flip, or rotation detected.</p>
                )}
              </div>

              {verdict.reasoning && (
                <p className="text-sm text-foreground/80">{verdict.reasoning}</p>
              )}
            </div>
          )}
        </Card>
      </div>
    </main>
  );
}
