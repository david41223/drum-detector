#include "DrumDetector.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <numeric>
#include <stdexcept>

// ─── Constants ────────────────────────────────────────────────────────────────
static constexpr int   CAMERA_INDEX  = 0;
static constexpr int   INPUT_W       = 320;
static constexpr int   INPUT_H       = 320;
static constexpr float CONF_THRESH   = 0.8;
static constexpr float NMS_THRESH    = 0.55f;
static constexpr float ROI_FRACTION  = 0.65f;
static constexpr int   CAM_W         = 640;
static constexpr int   CAM_H         = 480; // TODO TRY 360
static constexpr int   CAM_FPS       = 30;
static constexpr int   CAM_WARMUP    = 60;

// model + debug paths live in the ctor now — baking absolute paths in made the
// lib usable on exactly one robot

// ─── NMS (unchanged) ──────────────────────────────────────────────────────────
static std::vector<int> nms(
    const std::vector<std::array<int,4>>& boxes,
    const std::vector<float>&             confs,
    float                                 iou_thresh)
{
    const int n = static_cast<int>(boxes.size());
    if (n == 0) return {};

    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int a, int b){ return confs[a] > confs[b]; });

    std::vector<bool> suppressed(n, false);
    std::vector<int>  keep;

    for (int i = 0; i < n; ++i) {
        const int ii = order[i];
        if (suppressed[ii]) continue;
        keep.push_back(ii);

        const float x1i = boxes[ii][0], y1i = boxes[ii][1];
        const float x2i = x1i + boxes[ii][2], y2i = y1i + boxes[ii][3];
        const float ai  = boxes[ii][2] * boxes[ii][3];

        for (int j = i + 1; j < n; ++j) {
            const int jj = order[j];
            if (suppressed[jj]) continue;

            const float x1j = boxes[jj][0], y1j = boxes[jj][1];
            const float x2j = x1j + boxes[jj][2], y2j = y1j + boxes[jj][3];
            const float aj  = boxes[jj][2] * boxes[jj][3];

            const float ix    = std::max(0.f, std::min(x2i, x2j) - std::max(x1i, x1j));
            const float iy    = std::max(0.f, std::min(y2i, y2j) - std::max(y1i, y1j));
            const float inter = ix * iy;
            const float iou   = inter / (ai + aj - inter + 1e-6f);

            if (iou > iou_thresh) suppressed[jj] = true;
        }
    }
    return keep;
}

// ─── Session factory ──────────────────────────────────────────────────────────
// Separated so we can build with full options before the member initializer list
// runs. Enables all 4 Pi4 cores for intra-op parallelism and all graph opts.
static Ort::Session buildSession(Ort::Env& env, const std::string& model_path) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(4);  // Pi4 has 4 cores — use them for conv/matmul
    opts.SetInterOpNumThreads(1);  // single graph, no benefit from inter-op threads
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.EnableMemPattern();       // reuse tensor memory across calls
    opts.EnableCpuMemArena();      // arena allocator avoids per-tensor malloc
    return Ort::Session(env, model_path.c_str(), opts);
}

// ─── Constructor ──────────────────────────────────────────────────────────────
DrumDetector::DrumDetector(std::string model_path,
                           std::string debug_dir,
                           double      max_session_seconds)
    : model_path_(std::move(model_path))
    , debug_dir_(std::move(debug_dir))
    , max_session_seconds_(max_session_seconds)
    , env_(ORT_LOGGING_LEVEL_WARNING, "DrumDetector")
    , mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
    , session_(buildSession(env_, model_path_))
    , blob_(3 * INPUT_H * INPUT_W, 0.f)  // pre-allocate once, reuse every frame
{
    session_start_ = std::chrono::steady_clock::now();

    // writer wants a dir with a trailing slash, otherwise imwrite makes weird kids
    if (!debug_dir_.empty() && debug_dir_.back() != '/')
        debug_dir_.push_back('/');

    cap_.open(CAMERA_INDEX, cv::CAP_V4L2);
    cap_.set(cv::CAP_PROP_FOURCC,        cv::VideoWriter::fourcc('M','J','P','G'));
    cap_.set(cv::CAP_PROP_FRAME_WIDTH,   CAM_W);
    cap_.set(cv::CAP_PROP_FRAME_HEIGHT,  CAM_H);
    cap_.set(cv::CAP_PROP_BUFFERSIZE,    1);
    cap_.set(cv::CAP_PROP_FPS,           CAM_FPS);
    cap_.set(cv::CAP_PROP_AUTO_EXPOSURE, 1);
    cap_.set(cv::CAP_PROP_EXPOSURE,      10); // USE 10 FOR GAMETABLES or use smth like 1500 at dark environment

    if (!cap_.isOpened())
        throw std::runtime_error("DrumDetector: failed to open camera");

    std::this_thread::sleep_for(std::chrono::seconds(2));
    cv::Mat dummy;
    for (int i = 0; i < CAM_WARMUP; ++i)
        cap_.read(dummy);

    // Cache both names — avoids an ORT heap allocation inside the hot path
    Ort::AllocatorWithDefaultOptions alloc;
    input_name_  = std::string(session_.GetInputNameAllocated(0, alloc).get());
    output_name_ = std::string(session_.GetOutputNameAllocated(0, alloc).get());

    running_ = true;
    capture_thread_ = std::thread(&DrumDetector::capture_loop, this);
    if (!debug_dir_.empty())
        debug_thread_ = std::thread(&DrumDetector::debug_loop, this);
    else
        DRUMDET_LOG("debug writer disabled (no debug_dir given)");

    DRUMDET_LOG("Camera negotiated: {}x{} @ {}fps",
           cap_.get(cv::CAP_PROP_FRAME_WIDTH),
           cap_.get(cv::CAP_PROP_FRAME_HEIGHT),
           cap_.get(cv::CAP_PROP_FPS));
    DRUMDET_LOG("ready (native C++ ONNX)");
}

// ─── Destructor ───────────────────────────────────────────────────────────────
DrumDetector::~DrumDetector() {
    running_ = false;
    inference_enabled_ = false;
    frame_cv_.notify_all();
    debug_cv_.notify_all();
    result_cv_.notify_all();
    if (capture_thread_.joinable()) capture_thread_.join();
    if (infer_thread_.joinable())   infer_thread_.join();
    if (debug_thread_.joinable())   debug_thread_.join();
    cap_.release();
}

// ─── Async debug writer ───────────────────────────────────────────────────────
void DrumDetector::debug_loop() {
    while (true) {
        std::unique_lock<std::mutex> lock(debug_mutex_);
        debug_cv_.wait(lock, [this]{ return !debug_queue_.empty() || !running_; });

        while (!debug_queue_.empty()) {
            DebugFrame df = std::move(debug_queue_.front());
            debug_queue_.pop();
            lock.unlock();
            cv::imwrite(debug_dir_ + "debug_" +
                        std::to_string(df.index) + ".jpg", df.img);
            lock.lock();
        }
        if (!running_) break;
    }
}

// ─── Preprocessing + inference ────────────────────────────────────────────────
std::optional<DrumDetector::Detection> DrumDetector::infer(const cv::Mat& frame) {
    const int roi_w   = static_cast<int>(frame.cols * ROI_FRACTION);
    const cv::Mat roi = frame(cv::Rect(0, 0, roi_w, frame.rows));

    const float x_scale = static_cast<float>(roi_w)      / INPUT_W;
    const float y_scale = static_cast<float>(frame.rows) / INPUT_H;

    // BGR → RGB → resize → normalize (reuses pre-allocated Mats)
    cv::cvtColor(roi, roi_rgb_, cv::COLOR_BGR2RGB);
    cv::resize(roi_rgb_, resized_, {INPUT_W, INPUT_H});
    resized_.convertTo(resized_, CV_32F, 1.0 / 255.0);

    // Build NCHW blob via cv::split + memcpy — ~10× faster than the nested loop
    // because split is SIMD-optimised and memcpy is a single contiguous copy
    cv::split(resized_, channels_);
    for (int c = 0; c < 3; ++c)
        std::memcpy(blob_.data() + c * INPUT_H * INPUT_W,
                    channels_[c].data,
                    INPUT_H * INPUT_W * sizeof(float));

    // Tensor wraps blob_ in-place — zero extra copy, uses cached mem_info_
    const std::array<int64_t,4> shape{1, 3, INPUT_H, INPUT_W};
    auto tensor = Ort::Value::CreateTensor<float>(
        mem_info_, blob_.data(), blob_.size(), shape.data(), shape.size());

    const char* in_names[]  = { input_name_.c_str() };
    const char* out_names[] = { output_name_.c_str() }; // cached, not re-queried

    auto outputs = session_.Run(Ort::RunOptions{}, in_names, &tensor, 1, out_names, 1);

    const float* raw  = outputs[0].GetTensorData<float>();
    const auto   dims = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    const int    rows = static_cast<int>(dims[2]);
    const int    cols = static_cast<int>(dims[1]);

    std::vector<std::array<int,4>> boxes;
    std::vector<float>             confs;
    std::vector<int>               class_ids;
    boxes.reserve(32); confs.reserve(32); class_ids.reserve(32);

    for (int i = 0; i < rows; ++i) {
        const float cx = raw[0 * rows + i], cy = raw[1 * rows + i];
        const float bw = raw[2 * rows + i], bh = raw[3 * rows + i];

        int best_cls = 0; float best_conf = 0.f;
        for (int c = 0; c < cols - 4; ++c) {
            const float s = raw[(4 + c) * rows + i];
            if (s > best_conf) { best_conf = s; best_cls = c; }
        }
        if (best_conf < CONF_THRESH) continue;

        boxes.push_back({
            static_cast<int>((cx - bw / 2.f) * x_scale),
            static_cast<int>((cy - bh / 2.f) * y_scale),
            static_cast<int>(bw * x_scale),
            static_cast<int>(bh * y_scale)
        });
        confs.push_back(best_conf);
        class_ids.push_back(best_cls);
    }

    auto keep = nms(boxes, confs, NMS_THRESH);
    if (keep.empty()) return std::nullopt;

    const int best = *std::max_element(keep.begin(), keep.end(),
        [&](int a, int b){ return confs[a] < confs[b]; });

    const DrumColor color = (class_ids[best] == 0) ? DrumColor::BLUE : DrumColor::PINK;
    return Detection{ color, confs[best],
                      cv::Rect(boxes[best][0], boxes[best][1],
                               boxes[best][2], boxes[best][3]) };
}

// ─── Inference loop ───────────────────────────────────────────────────────────
void DrumDetector::inference_loop() {
    uint64_t last_seq = 0;
    while (running_ && inference_enabled_) {
        cv::Mat frame;
        {
            std::unique_lock<std::mutex> lk(frame_mutex_);
            frame_cv_.wait(lk, [&]{
                return frame_seq_ != last_seq || !running_ || !inference_enabled_;
            });
            if (!running_ || !inference_enabled_) break;
            frame    = latest_frame_;
            last_seq = frame_seq_;
        } // lk released here — capture_loop is free to grab the next frame immediately

        auto t1     = std::chrono::steady_clock::now();
        auto result = infer(frame);
        auto t2     = std::chrono::steady_clock::now();
        DRUMDET_LOG("infer took {}ms",
               std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count());

        // the annotated jpg is the only thing that ever reads `vis`, so skip the
        // clone entirely when the writer is off — saves a full-frame copy per hit
        if (result.has_value() && !debug_dir_.empty()) {
            cv::Mat vis = frame.clone();
            const auto& det = *result;
            const cv::Scalar colour = (det.color == DrumColor::BLUE)
                ? cv::Scalar(255, 0, 0) : cv::Scalar(203, 192, 255);
            cv::rectangle(vis, det.bbox, colour, 2);
            const std::string label =
                std::string(det.color == DrumColor::BLUE ? "Blue" : "Pink")
                + " " + std::to_string(det.conf).substr(0, 4);
            cv::putText(vis, label, {det.bbox.x, std::max(det.bbox.y - 5, 0)},
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, colour, 2);

            {
                std::lock_guard<std::mutex> lk(debug_mutex_);
                if (debug_queue_.size() < 4)
                    debug_queue_.push({std::move(vis), debug_index_++});
            }
            debug_cv_.notify_one();
        }

        {
            std::lock_guard<std::mutex> lock(result_mutex_);
            latest_result_ = result;
        }
        result_cv_.notify_all();
    }
}

// ─── detect_drum ─────────────────────────────────────────────────────────────
std::optional<DrumDetector::Detection> DrumDetector::detect_drum() {
    std::lock_guard<std::mutex> lock(result_mutex_);
    return latest_result_;
}

// ─── wait_until_clear ────────────────────────────────────────────────────────
void DrumDetector::wait_until_clear() {
    int clear_frames = 0;
    while (clear_frames < 5) {
        if (detect_drum()) clear_frames = 0;
        else               ++clear_frames;
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
}

void DrumDetector::mark_ready_for_next() {
    waiting_for_new_drum_ = false;
}

// ─── wait_for_drum ────────────────────────────────────────────────────────────
std::optional<DrumColor> DrumDetector::wait_for_drum(std::chrono::seconds timeout) {
    DRUMDET_LOG("wait_for_drum entered");
    const auto start  = std::chrono::steady_clock::now();
    int confirm_count = 0;
    std::optional<DrumColor> last_color;

    while (true) {
        // this used to ask the team stack for the match clock (bail at 67s of
        // game time). out in the wild there is no match clock, so it's just wall
        // seconds since start_inference() now — set max_session_seconds in the
        // ctor if your rounds run longer/shorter than ours did.
        const double session_age = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - session_start_).count();
        if (session_age >= max_session_seconds_) {
            DRUMDET_WARN("GLOBAL TIMEOUT: session older than {}s. Terminating detection.",
                    max_session_seconds_);
            return std::nullopt;
        }
        if (std::chrono::steady_clock::now() - start >= timeout) {
            DRUMDET_ERR("DrumDetector: timeout, no drum found");
            return std::nullopt;
        }

        // Block until the inference thread writes a fresh result (or 50 ms elapses).
        // Previously this was a tight busy-spin — now the inference thread gets
        // full CPU time between results.
        std::optional<Detection> det;
        {
            std::unique_lock<std::mutex> lock(result_mutex_);
            result_cv_.wait_for(lock, std::chrono::milliseconds(50));
            det = latest_result_;
        }

        if (waiting_for_new_drum_) {
            if (!det) waiting_for_new_drum_ = false;
            else DRUMDET_LOG("gate closed — ignoring {} detection while waiting for clear",
                        det->color == DrumColor::BLUE ? "BLUE" : "PINK");
            continue;
        }

        if (det.has_value()) {
            if (last_color != det->color) {
                confirm_count = 0;
                last_color    = det->color;
            }
            if (++confirm_count >= CONFIRM_FRAMES) {
                DRUMDET_LOG("Drum confirmed: {}",
                       det->color == DrumColor::BLUE ? "BLUE" : "PINK");
                waiting_for_new_drum_ = true;
                return det->color;
            }
        } else {
            confirm_count = 0;
            last_color    = std::nullopt;
        }
    }
}

void DrumDetector::capture_loop() {
    while (running_) {
        cv::Mat frame;
        if (!cap_.read(frame) || frame.empty()) continue;
        {
            std::lock_guard<std::mutex> lk(frame_mutex_);
            latest_frame_ = frame;   // shallow, ref-counted assignment — cheap
            ++frame_seq_;
        }
        frame_cv_.notify_one();
    }
}

void DrumDetector::start_inference() {
    // session cap counts from construction, like a match clock — start/stop
    // cycles deliberately do NOT reset it
    inference_enabled_ = true;
    infer_thread_ = std::thread(&DrumDetector::inference_loop, this);
}

void DrumDetector::stop_inference() {
    inference_enabled_ = false;
    frame_cv_.notify_all();   // wake it so it notices the flag and exits promptly
    if (infer_thread_.joinable()) infer_thread_.join();
}
