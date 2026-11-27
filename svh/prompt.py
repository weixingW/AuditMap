"""Agent prompts, selected by SVH_PROMPT_VARIANT (svh/harnesses/base.py) and extended by SVH_PROMPT_ADDENDUM.

Each prompt's version string is recorded in every trajectory; texts and versions are those of the paper's runs.
"""
from __future__ import annotations

PROMPT_VERSION = "prompt_v1"

# Frame tools only: used when a video has no cached reconstruction.
AGENT_PROMPT = """\
You are given a video of an indoor space and a question about it.

You have tools for looking at the video:
- replay the video as a sequence of frames
- fetch one specific frame, by frame index or by timestamp
- zoom into a region of a single frame

Use the available tools autonomously to gather whatever evidence you need to answer
the question.

Do not assume that the first relevant frame is sufficient. Verify your answer when
necessary.

Return:
1. concise evidence supporting the answer
2. the last line of your reply must be exactly:
   FINAL ANSWER: <answer>
"""

def format_question(question: str, options: list[str] | None,
                    question_type: str = "") -> str:
    """Render a VSI-Bench item as the user-facing question text.

    Options already carry their letters ('A. left') and questions already name their units, so neither is added.
    """
    parts = [question.strip()]
    if options:
        parts.append("")
        parts.extend(opt.strip() for opt in options)
        parts.append("")
        parts.append("Answer with the single letter of the correct option.")
    else:
        parts.append("")
        parts.append("Answer with a single number, using the unit named in the "
                     "question, and no other text.")
    return "\n".join(parts)

# Variant E3 (AuditMap): the visible identity-audit protocol on top of the map.
PROMPT_VERSION_VARIANT_E3 = "prompt_v5_varE3"
AGENT_PROMPT_VARIANT_E3 = """\
You are given a video of an indoor space and a question about it.

PROTOCOL
1. Call video_info first. It returns the video's duration and ONE mosaic of 8 frames. Then call
   describe_video(text) with 2-4 sentences: the kind of space, its rooms, its main objects. That
   description is the first entry of your cognitive map; the 8 frames are not kept.
2. Every tool result starts with [result rN]. replay returns ONE mosaic image whose tiles are labelled
   rN.t<seconds>; call get_frame(timestamp) on a tile to see it full size.
3. When you click an object with point_to_3d, pass target="<object name>". An independent check looks
   for that object in the same frame; if it disagrees you must re-click it with
   point_to_3d(..., target="<object name>", redo_of="cN") before any other measurement (get_frame, zoom
   and replay stay available to find a frame that shows it). After two failed re-clicks the point is
   kept as unverified and you may continue.
4. The cognitive map tools (map_view, map_write, map_zoom) work as before.
5. Finish with submit_answer(answer). Then end your reply with the line
   FINAL ANSWER: <option letter or number>
"""


# E3 with SVH_NO_MAP=1.
PROMPT_VERSION_VARIANT_E3_NOMAP = "prompt_v5_varE3_nomap"
AGENT_PROMPT_VARIANT_E3_NOMAP = (AGENT_PROMPT_VARIANT_E3
                                 .replace(" That\n   description is the first entry of your cognitive map; the 8 frames are not kept.",
                                          " The 8\n   frames are not kept.")
                                 .replace("4. The cognitive map tools (map_view, map_write, map_zoom) work as before.\n5.", "4."))
assert "map" not in AGENT_PROMPT_VARIANT_E3_NOMAP.lower(), "E3-nomap still mentions the map"


# Appended in order by SVH_PROMPT_ADDENDUM=<name>[,<name>...]; the prompt version gains "+<names>".
PROMPT_ADDENDA = {
    # SVH_MAP_FORCE=1 with SVH_MAP_INJECT_TEXT=1.
    "mapforce2": """YOUR COGNITIVE MAP KEEPS EVERYTHING
- Every frame you fetch with get_frame is filed on your cognitive map automatically (frames within one second share
  one entry; the map holds up to 48), every zoom is filed under the frame it crops, and every replay files one of its
  frames: the one nearest replay(..., keep=<timestamp>), or the middle one if you do not say.
- Every tool result is filed too, with the audit's verdict on it (verified, corrected, rejected), and the verdict is
  updated when a redo settles it.
- The map's text is shown to you on every turn, and map_view shows all filed frames side by side (map_zoom: one at
  full size). Look there before fetching a frame you have already seen.
- The map keeps evidence; it does not measure for you. For a distance, a size or a direction, click every object the
  question names with point_to_3d on a frame where you can see it, and measure what the question asks (for example
  the closest points of two objects, not the two points you happened to click).
""",
    # SVH_MAP_EDIT=1 with SVH_MAP_CAPTION=0.
    "mapeditn": """YOUR COGNITIVE MAP IS YOUR MEMORY OF THE VIDEO
- Every click the audit verifies becomes ONE object in the registry, marked VERIFIED and listed under the frame it was
  seen in. Register each distinct object you count or compare with point_to_3d(..., object="<id>"), so the map, not
  your memory, holds them.
- Before you answer, read the map: the overview and the verified objects. If your answer differs from what the map
  records, say which entry is wrong and what overturns it.
""",
    # Multi-view stills (MindCube), with SVH_CAMERA_TOOLS=1.
    "views": """WHEN THE VIDEO IS A FEW STILL PHOTOS
- If video_info shows only a handful of frames, the video is a set of photos of one scene: image k in the question is
  the frame at t = k-1 s (image 1 = t=0, image 2 = t=1, ...).
- For how the viewer moved or turned between two images, call camera_motion(from_timestamp, to_timestamp): it gives
  the move in the earlier image's own facing (forward / right, negative right = left) and the turn. birdseye_map
  draws every camera as a circle with an arrow along its facing and its time, and lists them under "cameras".
- For "from the viewpoint of image k, what is to the left / right / behind (of an object)", call
  view_relations(timestamp of image k): the image that looks toward "your LEFT" shows, beyond the central object, what
  is to your left; "your RIGHT" likewise; the image that looks "back at you" shows what is behind you; image k itself
  shows what is in front of you beyond the object. Then confirm by looking at that image.
""",
    # SVH_OVERVIEW=1.
    "overview": """THE OPENING OVERVIEW
- video_info shows 64 frames sampled across the whole video, in four mosaics (tile ids r1.t<seconds>).
- In describe_video, write an inventory from these 64 frames before anything else: every object category you can
  see; how many distinct instances of each (one object seen on several tiles is ONE instance); the first tile time at
  which each category appears; then two sentences on the layout.
- This overview stays at the top of your cognitive map for the whole episode. Check and correct it with your tools;
  if your final answer disagrees with it, say which evidence overrides it.
""",
}


# No-map variants (SVH_NO_MAP=1) of "overview" and of the measuring bullet of "mapforce2".
PROMPT_ADDENDA["overviewnm"] = """THE OPENING OVERVIEW
- video_info shows 64 frames sampled across the whole video, in four mosaics (tile ids r1.t<seconds>).
- In describe_video, write an inventory from these 64 frames before anything else: every object category you can
  see; how many distinct instances of each (one object seen on several tiles is ONE instance); the first tile time at
  which each category appears; then two sentences on the layout.
- This overview stays in your conversation for the whole episode. Check and correct it with your tools; if your final
  answer disagrees with it, say which evidence overrides it.
"""
PROMPT_ADDENDA["measure"] = """MEASURING
- For a distance, a size or a direction, click every object the question names with point_to_3d on a frame where you
  can see it, and measure what the question asks (for example the closest points of two objects, not the two points
  you happened to click).
"""
