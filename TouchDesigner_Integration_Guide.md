# Liquid Stillness - TouchDesigner Integration Guide

## What's Happening

A Mac built-in webcam tracks a single person sitting at a table (front-facing view). YOLO11n-pose detects body keypoints, a stillness detector measures jitter, and the data streams over WebSocket at ~30 Hz.

## How to Receive the Data

```
ws://82.112.226.90:3000
```

No login, no VPN, no setup. Data flows as long as the tracking system is running.


## TouchDesigner Setup

### 1. Create a Web Client DAT
- **Protocol**: WebSocket
- **Address**: `82.112.226.90`
- **Port**: `3000`
- Toggle **Active** on

### 2. Parse the Data

```python
import json

def onReceiveText(dat, rowIndex, message, bytes, peer):
    data = json.loads(message)

    # --- Group level (3 values) ---
    person_count  = data['person_count']      # int: 0 or 1
    group_jitter  = data['group_jitter']      # float: 0.0 - 1.0
    active_layers = data['active_layers']     # int: 0 - 5

    # --- Per person (3 values each) ---
    for p in data['persons']:
        pid        = p['id']           # int: stable ID (1+)
        jitter     = p['jitter']       # float: 0.0 - 1.0
        stillness  = p['stillness']    # float: seconds (0.0+)

    # --- Route to CHOPs ---
    op('group_jitter').par.value0 = group_jitter
    op('active_layers').par.value0 = active_layers
    op('person_count').par.value0 = person_count
```

### 3. Quick Test (Browser Console)

```javascript
ws = new WebSocket("ws://82.112.226.90:3000");
ws.onmessage = e => console.log(JSON.parse(e.data));
```


## Data Reference

### Message format

```json
{
  "person_count": 1,
  "group_jitter": 0.35,
  "active_layers": 3,
  "persons": [
    { "id": 1, "jitter": 0.35, "stillness": 12.5 }
  ]
}
```

**3 group-level values + 3 values per person.**


### Group level fields

| Field | Type | Range | What it means |
|-------|------|-------|---------------|
| `person_count` | int | **0 - 1** | Number of people the camera can see. 0 = nobody in frame, 1 = person detected. |
| `group_jitter` | float | **0.0 - 1.0** | Overall motion level. **0.0** = perfectly still. **1.0** = chaotic movement. Smoothed with EMA (alpha=0.7). |
| `active_layers` | int | **0 - 5** | How many audio layers are playing right now. Maps directly to audio intensity: 1 = base drone, 5 = all layers. |

### Per-person fields (inside `persons` array)

| Field | Type | Range | What it means |
|-------|------|-------|---------------|
| `id` | int | **1+** | Stable person ID. Stays the same across frames. Resets if the person leaves and comes back. |
| `jitter` | float | **0.0 - 1.0** | This person's motion level. Computed from YOLO skeleton keypoint displacement, normalized by bounding box size. **0.0** = no movement. **0.2** = slight fidgeting. **0.5** = moderate movement. **1.0** = chaotic (waving arms, shifting around). |
| `stillness` | float | **0.0 - 600+** (seconds) | How many seconds this person has been continuously still. Counts up while not moving. **Resets to 0 instantly** on any movement. Reaches 30+ for deep meditation. |


### How `jitter` is computed

```
YOLO keypoints (pixel coords)
  → Shift to bounding-box-relative coords
  → Normalize by bbox dimensions (0-1 range)
  → One-Euro adaptive low-pass filter (removes sensor noise)
  → Frame-to-frame displacement per keypoint
  → Regional weighting (arms x1.5, legs x1.2, torso x1.0, head x0.5)
  → Temporal EMA smoothing
  → Piecewise mapping → jitter 0.0 - 1.0
```

### How `active_layers` maps to audio

| Jitter Threshold | Layer | Sound |
|-----------------|-------|-------|
| **0.0** (always on) | Layer 0 | Base theta drone (144 Hz) |
| **≥ 0.2** | Layer 1 | Theta waves (5 Hz) |
| **≥ 0.4** | Layer 2 | Sub-theta bass |
| **≥ 0.6** | Layer 3 | Melodic layer |
| **≥ 0.8** | Layer 4 | Full harmonic mix |


## Mapping Guide

### `active_layers` → Visual intensity

| Active Layers | Audio State | Suggested Visual |
|--------------|-------------|-----------------|
| **1** | Base theta drone only | Calm, minimal, ambient glow |
| **2** | +Theta layer | Gentle movement, soft ripples |
| **3** | +Bass layer | Medium energy, visible currents |
| **4** | +Melody layer | High energy, active turbulence |
| **5** | All layers playing | Full chaos, maximum turbulence |

### `group_jitter` → Fluid turbulence

| Jitter Range | Body State | Suggested Visual |
|-------------|------------|-----------------|
| **0.0 - 0.1** | Completely still | Smooth, glass-like, honey viscosity |
| **0.1 - 0.3** | Slight movement | Gentle ripples, slow waves |
| **0.3 - 0.6** | Active, fidgeting | Medium turbulence, visible currents |
| **0.6 - 1.0** | Restless / chaotic | Full turbulence, high energy |

### `stillness` → Color transitions

| Stillness (seconds) | State | Suggested Color |
|---------------------|-------|----------------|
| **0 - 5** | Settling in | Dark Purple, Deep Indigo |
| **5 - 15** | Focused | Cyan, Teal |
| **15 - 30** | Deep focus | Blue, Soft White |
| **30+** | Transcendent ("Golden State") | Gold, Amber, Warm White |

Stillness resets to 0 instantly when the person moves — they have to earn it again.

### `person_count` → Scene mode

| Count | Suggested Use |
|-------|---------------|
| **0** | Idle / screensaver state |
| **1** | Solo experience — all visuals respond to this person |


## Troubleshooting

**No data?** — Make sure the tracking system is running (`python src/tracking/webcam_main.py`). Connect to `ws://82.112.226.90:3000` (not https).

**person_count is 0?** — No one in camera view. Sit in front of the webcam within frame.

**Jitter stuck at 0?** — Person might still be in calibration phase (~0.3s on first detection). Wait a moment.

**Connection drops?** — Just reconnect. Both sides auto-reconnect.
