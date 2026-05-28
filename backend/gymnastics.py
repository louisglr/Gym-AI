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


class PoseFrameData(BaseModel):
    hasPose: bool
    flipAnalysis: Optional[FlipAnalysis] = None
    timestamp: float


class DetectRequest(BaseModel):
    frames: List[str]  # data URLs (data:image/jpeg;base64,...)
    poseData: Optional[List[PoseFrameData]] = None


class TrickDetection(BaseModel):
    name: str
    confidence: float
    description: str
    frameIndices: List[int] = []
    trickType: str = "unknown"
    rotationDegrees: Optional[float] = None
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


SYSTEM_PROMPT_TEMPLATE = """You are an elite gymnastics and acrobatics analyst with expertise in biomechanics. You will analyze video frames in strict chronological order along with pose detection data.

POSE DETECTION CONTEXT:
{pose_summary}

Frames with detected rotation phases: {flip_frames}

CRITICAL ANALYSIS RULES:

1. Flip/Trick Detection Priority:
   - Tricks occur in ~0.4-1.2 seconds (1-4 frames out of 28)
   - A trick IS PRESENT if ANY frame shows:
     * Clear body inversion (head below hips)
     * Airborne tucked/piked position with both feet off ground
     * Body angle > 45 degrees from vertical while airborne
     * Pose detection marked as "rotation" or "takeoff" phase
   - Use pose data as PRIMARY evidence - if pose detection found rotation, investigate those frames carefully

2. Trick Classification Vocabulary:
   - Backflip/Back Somersault: backward rotation, variants: back tuck, back pike, back layout
   - Frontflip/Front Somersault: forward rotation, variants: front tuck, front pike, front layout
   - Aerial/Side Flip: lateral rotation without hands
   - Cartwheel/Round-off: lateral with hand support
   - Handspring: forward/back with hand support (front handspring, back handspring)
   - Twists: Add "full twist", "half twist", "double twist" if spinning on vertical axis
   - Double/Triple: Multiple rotations (double back, triple front)
   - Combinations: e.g., "back full" (backflip with full twist)

3. Frame-by-Frame Evidence:
   - For EACH detected trick, cite specific frame numbers (1-based) showing the trick
   - Describe what you see: body position, orientation, airborne status

4. Difficulty Assessment:
   - Rate each trick: basic, intermediate, advanced, elite
   - Consider: rotation count, twist count, body position (layout > pike > tuck)

5. Gymnastics vs Other Sports:
   - Gymnastics: artistic, rhythmic, trampoline, tumbling, acrobatic gymnastics, apparatus work
   - NOT gymnastics: parkour, freerunning, cheerleading stunts, diving, martial arts
   - Tricking/freestyle: NOT gymnastics but CAN contain gymnastics-like tricks

Return ONLY valid JSON matching this structure:
{{
  "isGymnastics": boolean,
  "confidence": number (0-1),
  "disciplines": ["floor exercise", "tumbling", ...],
  "hasTrick": boolean,
  "tricks": [
    {{
      "name": "specific trick name",
      "confidence": number (0-1),
      "description": "cite frame numbers and what you see",
      "frameIndices": [1-based frame numbers],
      "trickType": "flip|somersault|aerial|twist|handspring|combination",
      "rotationDegrees": number (optional, e.g. 360, 720),
      "difficulty": "basic|intermediate|advanced|elite"
    }}
  ],
  "reasoning": "one sentence summary citing pose detection + visual evidence"
}}"""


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


def _build_user_text(pose_data: Optional[List[PoseFrameData]], n_frames: int) -> str:
    """Build the user message text including per-frame pose data."""
    lines = [
        f"Analyze these {n_frames} frames (chronological order) from a video.",
        "",
        "POSE DETECTION RESULTS:",
    ]
    if pose_data:
        for i, p in enumerate(pose_data):
            if p.hasPose and p.flipAnalysis:
                lines.append(
                    f"Frame {i + 1} ({p.timestamp:.2f}s): Pose detected, "
                    f"Phase: {p.flipAnalysis.phase}, "
                    f"Body angle: {int(p.flipAnalysis.bodyAngle)}deg, "
                    f"Confidence: {int(p.flipAnalysis.confidence * 100)}%"
                )
            else:
                lines.append(f"Frame {i + 1} ({p.timestamp:.2f}s): No pose detected")
    lines.append("")
    lines.append(
        "Classify gymnastics content and identify ALL acrobatic tricks performed. "
        "Pay special attention to frames with rotation/takeoff phases."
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
    if len(req.frames) > 40:
        raise HTTPException(status_code=400, detail="Too many frames (max 40)")

    pose_summary, flip_frames_str = _build_pose_summary(req.poseData)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        pose_summary=pose_summary,
        flip_frames=flip_frames_str,
    )
    user_text = _build_user_text(req.poseData, len(req.frames))

    # Build image attachments
    image_contents = [ImageContent(image_base64=_strip_data_url(f)) for f in req.frames]

    chat = LlmChat(
        api_key=api_key,
        session_id=f"gymnastics-{uuid.uuid4()}",
        system_message=system_prompt,
    ).with_model("openai", "gpt-4o")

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
