"""Gymnastics detection endpoint using emergentintegrations + GPT-4o."""
import base64
import json
import logging
import os
import uuid
from typing import List, Optional, Dict, Any

from emergentintegrations.llm.chat import ImageContent, LlmChat, UserMessage
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter()


class FlipAnalysis(BaseModel):
    isInverted: bool
    bodyAngle: float
    rotationSpeed: float
    confidence: float
    phase: str  # "takeoff" | "rotation" | "landing" | "none"
    signedBodyAngle: Optional[float] = None
    shoulderWidth: Optional[float] = None
    feetAboveHips: Optional[bool] = None
    feetAboveShoulders: Optional[bool] = None


class PoseFrameData(BaseModel):
    hasPose: bool
    flipAnalysis: Optional[FlipAnalysis] = None
    timestamp: float


class SkillSegmentInput(BaseModel):
    startFrame: int
    endFrame: int
    peakFrame: int
    startTime: float
    endTime: float
    durationSec: float
    totalRotationDeg: float
    signedRotationDeg: float
    somersaultCount: float
    direction: str  # "back" | "front" | "side" | "unknown"
    maxBodyAngle: float
    estimatedTwists: float
    hasInversion: bool
    shape: str  # "tuck" | "pike" | "layout" | "unknown"
    frameIndices: List[int]
    poseConfidence: float
    estimatedName: str


class DetectRequest(BaseModel):
    frames: List[str]  # data URLs (data:image/jpeg;base64,...)
    poseData: Optional[List[PoseFrameData]] = None
    skillSegments: Optional[List[SkillSegmentInput]] = None


class TrickDetection(BaseModel):
    name: str
    confidence: float
    description: str
    frameIndices: List[int] = []
    trickType: str = "unknown"
    rotationDegrees: Optional[float] = None
    twistDegrees: Optional[float] = None
    difficulty: Optional[str] = None


class FrameBreakdown(BaseModel):
    frameIndex: int
    timestamp: float
    hasPose: bool
    phase: str
    bodyAngle: float
    confidence: float


class EnhancedVerdict(BaseModel):
    isGymnastics: bool
    confidence: float
    disciplines: List[str] = []
    tricks: List[TrickDetection] = []
    hasTrick: bool
    reasoning: str = ""
    poseDetectionSummary: str = ""
    frameBreakdown: List[FrameBreakdown] = []


SYSTEM_PROMPT_TEMPLATE = """You are an elite gymnastics and acrobatics analyst. You will analyze video frames in strict chronological order along with PRE-COMPUTED pose-based skill segments.

POSE DETECTION CONTEXT:
{pose_summary}

PRE-SEGMENTED SKILLS (each segment = ONE skill, takeoff → landing):
{skill_segments_block}

==========
CRITICAL OUTPUT RULES — READ CAREFULLY
==========

1. **ONE SKILL PER SEGMENT.** Each segment above represents a single skill from takeoff to landing.
   - A "triple back" is ONE skill performed across multiple frames (e.g., frames 8–14), NOT three separate flips.
   - Output exactly ONE trick object per pose segment. Do NOT split a segment into multiple flips.
   - If the segments above show 1 segment with 3.0 somersaults, output ONE trick named "Triple Backflip" (or "Triple Back Tuck"), NOT three "Backflip" entries.

2. **CHAINED SKILLS.** Different segments separated by ground contact = separate skills in a chain.
   - Example: round-off (segment 1) → back handspring (segment 2) → triple back (segment 3) = THREE tricks in the output.
   - Always preserve chronological order. The first trick in the output array must be the first segment.

3. **NAMING CONVENTIONS** (use precise gymnastics terminology):
   - Rotation count prefix: Single (omit), Double, Triple, Quadruple
   - Direction: Back / Front / Side / Aerial (no-hands cartwheel)
   - Body shape: Tuck / Pike / Layout
   - Twists: append "with Half Twist", "with Full Twist" (Full = 360° twist), "with Double Full" (720°), "with 1½ Twist", etc.
   - Examples:
     • "Backflip" (single back somersault, shape unclear)
     • "Back Tuck" (single back somersault, tucked)
     • "Double Back Tuck" (2 back somersaults, tucked)
     • "Triple Back Tuck" (3 back somersaults, tucked)
     • "Back Full" (single back layout with full twist)
     • "Double Back Full-Full" (2 back somersaults, twist in each)
     • "Front Aerial" (no-hands front cartwheel)
     • "Round-off" / "Back Handspring" (hands touch the ground)

4. **USE SEGMENT DATA AS THE SOURCE OF TRUTH FOR ROTATION COUNT.**
   - somersaultCount is computed from cumulative pose rotation. Trust it within ±0.25.
   - direction tells you back vs front. If "unknown", infer from frames.
   - estimatedTwists is an approximation — refine using the visual frames.
   - shape (tuck/pike/layout) is a hint — refine visually.
   - If somersaultCount = 3.0, the skill IS a triple (not three singles).

5. **DIFFICULTY MAPPING** (use this scale):
   - basic: single somersault, no twists, with hand support (cartwheel, handspring, round-off)
   - intermediate: single somersault without hand support (backflip, frontflip, aerial), single half-twist
   - advanced: double somersault, single full twist, or layout/pike of single
   - elite: triple+ somersault, double+ twist, combinations of multi-rotation + twist

6. **GYMNASTICS CLASSIFICATION:**
   - isGymnastics = true for: artistic gymnastics, trampoline, tumbling, acrobatic gymnastics, floor/beam/bars/vault
   - false for: parkour, freerunning, cheerleading stunts, diving, martial arts, dance
   - Tricking/freestyle CAN contain gymnastics-like skills but is NOT gymnastics.

==========
RETURN STRICT JSON
==========

{{
  "isGymnastics": boolean,
  "confidence": number (0-1),
  "disciplines": ["floor exercise", "tumbling", ...],
  "hasTrick": boolean,
  "tricks": [
    {{
      "name": "precise gymnastics name (e.g. 'Triple Back Tuck')",
      "confidence": number (0-1),
      "description": "explain what's visible in the cited frames",
      "frameIndices": [list of 1-based frame numbers FROM THIS SEGMENT ONLY],
      "trickType": "flip|somersault|aerial|twist|handspring|combination|jump",
      "rotationDegrees": integer (somersault degrees, e.g. 360, 720, 1080),
      "twistDegrees": integer (twist degrees, e.g. 0, 180, 360, 720),
      "difficulty": "basic|intermediate|advanced|elite"
    }}
  ],
  "reasoning": "one sentence summary of what you saw"
}}

If the pose segments above show 0 segments AND no visible inversion in the frames, return hasTrick=false and tricks=[]."""


def _strip_data_url(data_url: str) -> str:
    """Strip the 'data:image/jpeg;base64,' prefix from a data URL."""
    if "," in data_url:
        return data_url.split(",", 1)[1]
    return data_url


def _build_pose_summary(pose_data: Optional[List[PoseFrameData]]) -> tuple[str, str]:
    """Build a textual summary of pose detection results."""
    if not pose_data:
        return "No pose detection data available.", "none"

    flip_frames_idx = [
        str(i + 1)
        for i, p in enumerate(pose_data)
        if p.flipAnalysis and p.flipAnalysis.phase in ("rotation", "takeoff")
    ]
    flip_frames_str = ", ".join(flip_frames_idx) if flip_frames_idx else "none"

    detected_phases = [
        f"Frame {i + 1}: {p.flipAnalysis.phase} ({int(p.flipAnalysis.bodyAngle)}deg)"
        for i, p in enumerate(pose_data)
        if p.flipAnalysis and p.flipAnalysis.phase != "none"
    ]

    summary = (
        f"Pose detection analyzed {len(pose_data)} frames. "
        f"Found {len(flip_frames_idx)} frames with potential flip motion. "
        f"Detected phases: {', '.join(detected_phases) if detected_phases else 'none'}"
    )
    return summary, flip_frames_str


def _build_skill_segments_block(segments: Optional[List[SkillSegmentInput]]) -> str:
    """Pretty-print pre-computed skill segments for the prompt."""
    if not segments:
        return "(no segments detected — frames show no clear airborne/rotation phase)"

    lines = []
    for i, s in enumerate(segments, start=1):
        lines.append(
            f"Segment {i}: frames {s.startFrame}–{s.endFrame} "
            f"(peak frame {s.peakFrame}, t={s.startTime:.2f}–{s.endTime:.2f}s, "
            f"duration {s.durationSec:.2f}s)"
        )
        lines.append(
            f"  → somersaultCount = {s.somersaultCount:.2f} "
            f"(signed rotation {s.signedRotationDeg:.0f}°, |total| {s.totalRotationDeg:.0f}°)"
        )
        lines.append(
            f"  → direction = {s.direction}, max body angle = {s.maxBodyAngle:.0f}°, "
            f"shape ≈ {s.shape}, estimated twists ≈ {s.estimatedTwists:.1f}"
        )
        lines.append(
            f"  → preliminary name: \"{s.estimatedName}\" "
            f"(pose confidence {s.poseConfidence:.2f})"
        )
    return "\n".join(lines)


def _build_user_text(
    pose_data: Optional[List[PoseFrameData]],
    segments: Optional[List[SkillSegmentInput]],
    n_frames: int,
) -> str:
    """Build the user message text including per-frame pose data and segment summary."""
    lines = [
        f"Analyze these {n_frames} frames (chronological order) from a video.",
        "",
        "PRE-COMPUTED SKILL SEGMENTS (use these as your source of truth):",
    ]
    if segments:
        for i, s in enumerate(segments, start=1):
            lines.append(
                f"  Segment {i}: frames {s.startFrame}-{s.endFrame}, "
                f"somersaults={s.somersaultCount:.2f}, direction={s.direction}, "
                f"twists≈{s.estimatedTwists:.1f}, shape={s.shape}, "
                f"preliminary='{s.estimatedName}'"
            )
    else:
        lines.append("  (none detected from pose)")

    lines.append("")
    lines.append("PER-FRAME POSE DATA:")
    if pose_data:
        for i, p in enumerate(pose_data):
            if p.hasPose and p.flipAnalysis:
                lines.append(
                    f"  Frame {i + 1} (t={p.timestamp:.2f}s): "
                    f"phase={p.flipAnalysis.phase}, "
                    f"bodyAngle={int(p.flipAnalysis.bodyAngle)}°, "
                    f"rotSpeed={int(p.flipAnalysis.rotationSpeed)}°/frame"
                )
            else:
                lines.append(f"  Frame {i + 1} (t={p.timestamp:.2f}s): no pose")

    lines.append("")
    lines.append(
        "TASK: Return one trick per pose segment. Use somersaultCount to determine rotation count "
        "(e.g., 3.0 → 'Triple Back', not three 'Backflip's). Refine direction/shape/twists from visuals."
    )
    return "\n".join(lines)


def _parse_llm_response(raw: str) -> Dict[str, Any]:
    """Parse the LLM JSON response, tolerating optional code fences."""
    text = raw.strip()
    if text.startswith("```"):
        # remove leading fence
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        # remove trailing fence
        if text.endswith("```"):
            text = text[: -3]
        # strip language hint
        if text.lstrip().startswith("json"):
            text = text.lstrip()[4:]
    return json.loads(text)


@router.post("/detect-gymnastics", response_model=EnhancedVerdict)
async def detect_gymnastics(req: DetectRequest) -> EnhancedVerdict:
    """Analyze video frames + pose data with GPT-4o to detect gymnastics skills."""
    api_key = os.environ.get("EMERGENT_LLM_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="EMERGENT_LLM_KEY is not configured")

    if not req.frames or len(req.frames) == 0:
        raise HTTPException(status_code=400, detail="No frames provided")
    if len(req.frames) > 48:
        raise HTTPException(status_code=400, detail="Too many frames (max 48)")

    pose_summary, _flip_frames_str = _build_pose_summary(req.poseData)
    skill_segments_block = _build_skill_segments_block(req.skillSegments)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        pose_summary=pose_summary,
        skill_segments_block=skill_segments_block,
    )
    user_text = _build_user_text(req.poseData, req.skillSegments, len(req.frames))

    # Build image attachments
    image_contents = [ImageContent(image_base64=_strip_data_url(f)) for f in req.frames]

    chat = (
        LlmChat(
            api_key=api_key,
            session_id=f"gymnastics-{uuid.uuid4()}",
            system_message=system_prompt,
        )
        .with_model("openai", "gpt-4o")
        .with_params(response_format={"type": "json_object"}, temperature=0.2)
    )

    user_message = UserMessage(text=user_text, file_contents=image_contents)

    try:
        raw_response = await chat.send_message(user_message)
    except Exception as e:
        logger.exception("LLM call failed")
        raise HTTPException(status_code=502, detail=f"AI analysis failed: {e}")

    try:
        parsed = _parse_llm_response(raw_response)
    except Exception as e:
        logger.exception("Failed to parse LLM JSON response: %s", raw_response[:500])
        raise HTTPException(status_code=502, detail=f"AI returned non-JSON response: {e}")

    # Normalize tricks
    tricks: List[TrickDetection] = []
    for t in parsed.get("tricks", []) or []:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        tricks.append(
            TrickDetection(
                name=str(t.get("name", "")),
                confidence=float(t.get("confidence", 0) or 0),
                description=str(t.get("description", "")),
                frameIndices=list(t.get("frameIndices", []) or []),
                trickType=str(t.get("trickType", "unknown")),
                rotationDegrees=t.get("rotationDegrees"),
                twistDegrees=t.get("twistDegrees"),
                difficulty=t.get("difficulty"),
            )
        )

    # Build frame breakdown from pose data
    frame_breakdown: List[FrameBreakdown] = []
    if req.poseData:
        for i, p in enumerate(req.poseData):
            frame_breakdown.append(
                FrameBreakdown(
                    frameIndex=i + 1,
                    timestamp=p.timestamp,
                    hasPose=p.hasPose,
                    phase=(p.flipAnalysis.phase if p.flipAnalysis else "none"),
                    bodyAngle=(p.flipAnalysis.bodyAngle if p.flipAnalysis else 0.0),
                    confidence=(p.flipAnalysis.confidence if p.flipAnalysis else 0.0),
                )
            )

    return EnhancedVerdict(
        isGymnastics=bool(parsed.get("isGymnastics", False)),
        confidence=float(parsed.get("confidence", 0) or 0),
        disciplines=list(parsed.get("disciplines", []) or []),
        tricks=tricks,
        hasTrick=bool(parsed.get("hasTrick", len(tricks) > 0)),
        reasoning=str(parsed.get("reasoning", "")),
        poseDetectionSummary=pose_summary,
        frameBreakdown=frame_breakdown,
    )
