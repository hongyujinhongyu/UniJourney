"""
NuScenes-to-UniUGP data converter (placeholder).

Conversion logic (not yet implemented)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The goal of this module is to convert raw **nuScenes** dataset records into the
unified JSONL format consumed by :class:`~data.unified_dataset.UniUGPDataset`.

High-level steps:

1. **Load nuScenes**: Use the official ``nuscenes-devkit`` to iterate over
   scenes and samples.  Each scene contains multiple camera views and a set of
   annotated objects.

2. **Extract front-camera images**: For each sample, extract the front-camera
   (``CAM_FRONT``) image and save it to the ``data/raw/images/`` directory.

3. **Extract past / future waypoints**:
   - *Past waypoints*: The ego-vehicle's past trajectory (typically the last
     2 seconds at 2 Hz = 4 past timestamps).  Compute the (x, y) position of
     the ego vehicle in the global frame at each past timestamp and convert to
     the ego-centric coordinate frame (origin = current position, x = forward).
   - *Future waypoints*: Similarly, extract the ego-vehicle's future trajectory
     for the next 5 seconds at 2 Hz = 10 future timestamps (or the available
     ground truth up to the end of the scene).

4. **Derive navigation commands**: Based on the nuScenes route annotation or
   a simple heuristic (e.g. heading change over the next 3 seconds), assign
   one of the canonical navigation commands: ``go_straight``, ``turn_left``,
   ``turn_right``, ``stop``, ``change_lane_left``, ``change_lane_right``,
   ``yield``, ``merge``.

5. **Generate questions and answers per task**:

   - *Understanding (stage 1)*:
     - ``small_object``: Query whether small, long-tailed objects are present.
       Answer derived from nuScenes object annotations (filter by category
       rarity and bounding-box area).
     - ``accident_prediction``: Query whether a traffic accident could occur.
       Answer derived from pre-crash annotations or proximity-based heuristics.
     - ``accident_relationship``: Multi-choice question about causal
       relationships between scene elements.

   - *Trajectory planning (stage 2)*:
     - Question: ``"Based on the current driving scene and historical
       trajectory, predict the future 5-second trajectory of the ego vehicle."``
     - Answer: JSON array of future waypoints.

   - *Chain-of-thought (stage 3)*:
     - Question: ``"Provide a chain-of-thought reasoning for the driving
       decision."``
     - Answer: JSON object with ``scene_analysis``, ``key_object``,
       ``intention_inference``, and ``action_decision`` fields.  These can be
       populated using rule-based templates or an off-the-shelf VLM.

   - *Instruction following (stage 4)*:
     - Instruction: sampled from a template set (e.g. ``"Please turn right at
       the next intersection."``).
     - Question: ``"Given the instruction to {action}, predict the future
       trajectory."``
     - Answer: JSON array of future waypoints (same trajectory as stage 2).

6. **Write unified JSONL**: For each processed sample, write a JSON line with
   all fields expected by :class:`~data.unified_dataset.UniUGPDataset` and
   assign the appropriate ``stage`` value (1--4).

Dependencies (when implemented):
    - ``nuscenes-devkit``
    - ``pillow``
    - ``numpy``
    - Standard library (``json``, ``os``, ``pathlib``)
"""

from __future__ import annotations


def convert_nuscenes_to_jsonl(
    nuscenes_root: str,
    output_jsonl: str,
    version: str = "v1.0",
    split: str = "train",
) -> None:
    """Convert nuScenes data to the unified UniUGP JSONL format.

    .. note::
        This function is a **placeholder**.  The actual conversion logic has
        not been implemented yet.

    Parameters
    ----------
    nuscenes_root : str
        Root directory of the nuScenes dataset.
    output_jsonl : str
        Path where the output JSONL file will be written.
    version : str
        nuScenes dataset version (e.g. ``"v1.0"``, ``"v1.0-mini"``).
    split : str
        Data split to convert (``"train"``, ``"val"``, or ``"train_val"``).
    """
    raise NotImplementedError(
        "nuScenes-to-JSONL conversion is not yet implemented. "
        "See the module docstring for the planned conversion logic."
    )
