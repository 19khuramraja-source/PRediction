# Deployment

## Local
pip install -r requirements.txt
python run.py --config configs/traffic_junction.yaml --video test_clip.mp4
python -m ff.api --config configs/rail_crossing.yaml --video rail_clip.mp4

## Docker
docker build -f docker/Dockerfile -t futureframe .
docker run -e FF_VIDEO=/data/cam1.mp4 -e FF_CONFIG=/data/site.yaml \
  -v $PWD:/data -p 8000:8000 futureframe

## Edge vs cloud
- Edge (per-camera box): detector=yolo with GPU/NPU, or detector=motion for
  static scenes on CPU; publish events upstream, keep video local.
- Cloud: one container per stream; MJPEG for review, events to your bus.
- `detect_stride: N` runs the detector every Nth frame (tracker coasts) —
  near-linear speedup for slow scenes.

## Per-site configuration
Copy a YAML from configs/, redraw the polygons/lines for the camera view
(one-off), set px_per_m (or fit a homography for metric accuracy), enable
the module list you need. Signal state: replace light_roi pixel sampling
with a controller feed where available.

## New site checklist
1. 72h recorded footage -> run offline (run.py), review events.jsonl
2. Tune per-plugin thresholds in YAML
3. Shadow mode via API (advisory only)
4. Integrate events into control-room systems
