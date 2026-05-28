import { createServerFn } from "@tanstack/react-start";
import { z } from "zod";

const InputSchema = z.object({
  frames: z.array(z.string().startsWith("data:image/")).min(1).max(40),
  poseData: z.array(z.object({
    hasPose: z.boolean(),
    flipAnalysis: z.object({
      isInverted: z.boolean(),
      bodyAngle: z.number(),
      rotationSpeed: z.number(),
      confidence: z.number(),
      phase: z.enum(["takeoff", "rotation", "landing", "none"]),
    }).optional(),
    timestamp: z.number(),
  })).optional(),
});

export type TrickDetection = {
  name: string;
  confidence: number;
  description: string;
  frameIndices: number[];
  trickType: string;
  rotationDegrees?: number;
  twistDegrees?: number;
  difficulty?: string;
};

export type EnhancedVerdict = {
  isGymnastics: boolean;
  confidence: number;
  disciplines: string[];
  tricks: TrickDetection[];
  hasTrick: boolean;
  reasoning: string;
  poseDetectionSummary: string;
  frameBreakdown: Array<{
    frameIndex: number;
    timestamp: number;
    hasPose: boolean;
    phase: string;
    bodyAngle: number;
    confidence: number;
  }>;
};

export const detectGymnasticsAdvanced = createServerFn({ method: "POST" })
  .inputValidator((input: unknown) => InputSchema.parse(input))
  .handler(async ({ data }): Promise<EnhancedVerdict> => {
    const apiKey = process.env.EMERGENT_LLM_KEY;
    if (!apiKey) throw new Error("EMERGENT_LLM_KEY is not configured");

    // Prepare pose detection summary
    const poseFrames = data.poseData || [];
    const framesWithFlips = poseFrames.filter(
      (p) => p.flipAnalysis && (p.flipAnalysis.phase === "rotation" || p.flipAnalysis.phase === "takeoff")
    );

    const poseDetectionSummary = poseFrames.length > 0
      ? `Pose detection analyzed ${poseFrames.length} frames. Found ${framesWithFlips.length} frames with potential flip motion. ` +
        `Detected phases: ${poseFrames
          .filter((p) => p.flipAnalysis?.phase !== "none")
          .map((p, i) => `Frame ${i + 1}: ${p.flipAnalysis?.phase} (${Math.round(p.flipAnalysis?.bodyAngle || 0)}°)`)
          .join(", ") || "none"}`
      : "No pose detection data available.";

    // Create enhanced system prompt with pose data
    const systemPrompt = `You are an elite gymnastics and acrobatics analyst with expertise in biomechanics. You will analyze video frames in strict chronological order along with pose detection data.

POSE DETECTION CONTEXT:
${poseDetectionSummary}

Frames with detected rotation phases: ${framesWithFlips.map((_, i) => i + 1).join(", ") || "none"}

CRITICAL ANALYSIS RULES:

1. **Flip/Trick Detection Priority:**
   - Tricks occur in ~0.4-1.2 seconds (1-4 frames out of 28)
   - A trick IS PRESENT if ANY frame shows:
     * Clear body inversion (head below hips)
     * Airborne tucked/piked position with both feet off ground
     * Body angle > 45° from vertical while airborne
     * Pose detection marked as "rotation" or "takeoff" phase
   - Use pose data as PRIMARY evidence - if pose detection found rotation, investigate those frames carefully

2. **Trick Classification Vocabulary:**
   - **Backflip/Back Somersault:** backward rotation, variants: back tuck, back pike, back layout
   - **Frontflip/Front Somersault:** forward rotation, variants: front tuck, front pike, front layout
   - **Aerial/Side Flip:** lateral rotation without hands
   - **Cartwheel/Round-off:** lateral with hand support
   - **Handspring:** forward/back with hand support (front handspring, back handspring)
   - **Twists:** Add "full twist", "half twist", "double twist" if spinning on vertical axis
   - **Double/Triple:** Multiple rotations (double back, triple front)
   - **Combinations:** e.g., "back full" (backflip with full twist)

3. **Frame-by-Frame Evidence:**
   - For EACH detected trick, cite specific frame numbers (1-based) showing the trick
   - Describe what you see: body position, orientation, airborne status
   - If pose data shows rotation at frame X, look at frame X in detail

4. **Difficulty Assessment:**
   - Rate each trick: basic, intermediate, advanced, elite
   - Consider: rotation count, twist count, body position (layout > pike > tuck)

5. **Gymnastics vs Other Sports:**
   - Gymnastics: artistic, rhythmic, trampoline, tumbling, acrobatic gymnastics, apparatus work
   - NOT gymnastics: parkour, freerunning, cheerleading stunts, diving, martial arts
   - Tricking/freestyle: NOT gymnastics but CAN contain gymnastics-like tricks

Return ONLY valid JSON matching this structure:
{
  "isGymnastics": boolean,
  "confidence": number (0-1),
  "disciplines": string[] (e.g., ["floor exercise", "tumbling"]),
  "hasTrick": boolean,
  "tricks": [
    {
      "name": "specific trick name",
      "confidence": number (0-1),
      "description": "cite frame numbers and what you see",
      "frameIndices": number[] (1-based frame numbers),
      "trickType": "flip|somersault|aerial|twist|handspring|combination",
      "rotationDegrees": number (optional, e.g. 360, 720),
      "difficulty": "basic|intermediate|advanced|elite"
    }
  ],
  "reasoning": "one sentence summary citing pose detection + visual evidence"
}`;

    const userContent: Array<
      { type: "text"; text: string } | { type: "image_url"; image_url: { url: string } }
    > = [
      {
        type: "text",
        text: `Analyze these ${data.frames.length} frames (chronological order) from a video. 
        
POSE DETECTION RESULTS:
${poseFrames
  .map(
    (p, i) =>
      `Frame ${i + 1} (${p.timestamp.toFixed(2)}s): ${p.hasPose ? `Pose detected, Phase: ${p.flipAnalysis?.phase || "none"}, Body angle: ${Math.round(p.flipAnalysis?.bodyAngle || 0)}°, Confidence: ${Math.round((p.flipAnalysis?.confidence || 0) * 100)}%` : "No pose detected"}`
  )
  .join("\n")}

Classify gymnastics content and identify ALL acrobatic tricks performed. Pay special attention to frames with rotation/takeoff phases.`,
      },
      ...data.frames.map((f) => ({ type: "image_url" as const, image_url: { url: f } })),
    ];

    const res = await fetch("https://api.openai.com/v1/chat/completions", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model: "gpt-4o",
        messages: [
          { role: "system", content: systemPrompt },
          { role: "user", content: userContent },
        ],
        response_format: { type: "json_object" },
        max_tokens: 2000,
      }),
    });

    if (!res.ok) {
      const text = await res.text();
      if (res.status === 429) throw new Error("Rate limit reached. Please try again shortly.");
      if (res.status === 401) throw new Error("API authentication failed. Please check your key.");
      throw new Error(`OpenAI API error (${res.status}): ${text}`);
    }

    const json = (await res.json()) as {
      choices: Array<{ message: { content: string } }>;
    };

    const raw = json.choices?.[0]?.message?.content ?? "{}";
    let parsed: Partial<EnhancedVerdict>;

    try {
      parsed = JSON.parse(raw) as Partial<EnhancedVerdict>;
    } catch {
      throw new Error("AI returned non-JSON response");
    }

    const tricks: TrickDetection[] = Array.isArray(parsed.tricks)
      ? parsed.tricks
          .filter((t): t is TrickDetection => Boolean(t && typeof t.name === "string"))
          .map((t) => ({
            name: t.name,
            confidence: typeof t.confidence === "number" ? t.confidence : 0,
            description: typeof t.description === "string" ? t.description : "",
            frameIndices: Array.isArray(t.frameIndices) ? t.frameIndices : [],
            trickType: typeof t.trickType === "string" ? t.trickType : "unknown",
            rotationDegrees: typeof t.rotationDegrees === "number" ? t.rotationDegrees : undefined,
            difficulty: typeof t.difficulty === "string" ? t.difficulty : undefined,
          }))
      : [];

    // Build frame breakdown
    const frameBreakdown = poseFrames.map((p, i) => ({
      frameIndex: i + 1,
      timestamp: p.timestamp,
      hasPose: p.hasPose,
      phase: p.flipAnalysis?.phase || "none",
      bodyAngle: p.flipAnalysis?.bodyAngle || 0,
      confidence: p.flipAnalysis?.confidence || 0,
    }));

    return {
      isGymnastics: Boolean(parsed.isGymnastics),
      confidence: typeof parsed.confidence === "number" ? parsed.confidence : 0,
      disciplines: Array.isArray(parsed.disciplines) ? parsed.disciplines : [],
      hasTrick: typeof parsed.hasTrick === "boolean" ? parsed.hasTrick : tricks.length > 0,
      tricks,
      reasoning: typeof parsed.reasoning === "string" ? parsed.reasoning : "",
      poseDetectionSummary,
      frameBreakdown,
    };
  });
