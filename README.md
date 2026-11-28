# drum-detector

object & color detection on a raspberry pi, specified on sorting the blue and
pink PVC drums by colour at the GCER 2026 world championship. pulled out of
the code from our world-championship botball robot: it watches a pi camera,
runs a yolov8n onnx detector on its own thread and tells you which colour drum
just showed up on the field. end to end (capture → infer → confirm) landed
around 400 ms on our competition pi.

this is the detector only — no team libraries, no game clock, nothing else that
smells like the competition repo. MIT licensed, use it however.

## how it's threaded

- **capture thread** pulls frames off the camera and keeps only the latest one —
  an old frame is worthless so the "queue" is depth 1 on purpose
- **inference thread** sleeps on a condition variable until a fresh frame
  arrives (no busy-spin stealing cpu from the capture), then does preprocess →
  onnx run → nms and publishes the best detection
- **debug writer thread** saving a labelled jpg to the sd card costs 100–500 ms,
  so it happens on its own thread and never stalls inference. pass no debug dir
  and the thread doesn't even start
- pre-allocated buffers everywhere — the input blob is 1.2 MB, mallocing that
  per frame on a pi is a great way to lose a match
- manual exposure + camera warmup, because arena lighting makes auto-exposure
  bounce the colours around and the classifier chokes on it

## build

needs opencv4 and onnxruntime (headers + libonnxruntime):

```bash
sudo apt install libopencv-dev cmake g++     # debian/ubuntu/pi os
```

onnxruntime usually isn't in apt. either grab a prebuilt release from
<https://github.com/microsoft/onnxruntime> (they do arm builds too — this thing
ran on armv7/arm64 pi hardware) or build from source, their docs are fine, just
budget an hour on a pi:

```bash
tar xzf onnxruntime-linux-aarch64-1.xx.x.tgz
export ONNXRUNTIME_DIR=$PWD/onnxruntime-linux-aarch64-1.xx.x
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

without `ONNXRUNTIME_DIR` set it falls back to searching the usual system paths
for `onnxruntime_cxx_api.h` / `libonnxruntime`.

the example looks for the model at `model/best.onnx` unless you hand it one:

```bash
./build/example path/to/best.onnx
```

note the example opens `/dev/video0` for real and throws if no camera is
attached — same as on the robot, sorry.

## api

| method | what it does |
|---|---|
| `detect_drum()` | non-blocking: latest detection (color, conf, bbox) or `nullopt` |
| `wait_for_drum(timeout = 10s)` | blocks until one colour is seen `CONFIRM_FRAMES` times in a row; `nullopt` on per-call timeout or when the session cap (`max_session_seconds`, default 67, counted from construction like a match clock) runs out |
| `wait_until_clear()` | returns after 5 straight detection-free seconds — use between drums |
| `mark_ready_for_next()` | re-arms the gate after the drum is physically removed |
| `start_inference()` | starts the inference thread (the session clock keeps counting from construction) |
| `stop_inference()` | joins it; capture keeps running |

constructor: `DrumDetector(model_path = "model/best.onnx", debug_dir = "",
max_session_seconds = 67.0)` — empty `debug_dir` disables the jpg writer.

## notes

- the model has 2 classes, 0 = blue, 1 = pink. your own yolov8 export works if
  it keeps the `1 x (4+nc) x 8400` output layout (the 320×320 one).
- conf 0.8 is deliberately high — we'd rather miss a drum than steer at air.
- `wait_for_drum` used to read the team's match clock and bail at 67 s of game
  time; out here there's no match clock so it's just wall-clock seconds since
  the object was constructed. tune it in the ctor.
- first ML project of mine; it taught me fast what embedded latency means.

## license

MIT — see [LICENSE](LICENSE).
