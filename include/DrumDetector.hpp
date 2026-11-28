#pragma once
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <optional>
#include <ostream>
#include <queue>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

// ─── Logging ──────────────────────────────────────────────────────────────────
// this used to go through the team's spdlog wrapper for like eight one-liners.
// not doing that in a standalone lib — fills {} slots left to right, one line
// to stderr, no timestamps because whatever runs this should timestamp itself.
namespace ddlog {
inline void fill(std::ostream& os, std::string_view fmt) { os << fmt; }
template <class T, class... Rest>
void fill(std::ostream& os, std::string_view fmt, T&& first, Rest&&... rest) {
    const auto p = fmt.find("{}");
    if (p == std::string_view::npos) { os << fmt; return; } // extra args just dropped, who cares
    os << fmt.substr(0, p) << first;
    fill(os, fmt.substr(p + 2), std::forward<Rest>(rest)...);
}
template <class... Args>
void line(const char* level, std::string_view fmt, Args&&... args) {
    std::ostringstream os;
    fill(os, fmt, std::forward<Args>(args)...);
    const std::string out = std::string(level) + " [drum-detector] " + os.str() + "\n";
    std::fputs(out.c_str(), stderr);
}
}  // namespace ddlog

#define DRUMDET_LOG(...)  ::ddlog::line("info",  __VA_ARGS__)
#define DRUMDET_WARN(...) ::ddlog::line("warn",  __VA_ARGS__)
#define DRUMDET_ERR(...)  ::ddlog::line("error", __VA_ARGS__)

enum class DrumColor { BLUE, PINK };

class DrumDetector {
public:
    struct Detection {
        DrumColor color;
        float     conf;
        cv::Rect  bbox;
    };

    // model_path           — the trained yolov8 onnx, no more baked-in absolute path
    // debug_dir            — labelled jpgs land here; empty = writer thread never starts
    // max_session_seconds  — wall-clock cap that wait_for_drum obeys. it used to read
    //   the team's game clock and bail at 67s; a match just does end around there, so
    //   the default stays — counted from construction, like a match clock.
    explicit DrumDetector(std::string model_path          = "model/best.onnx",
                          std::string debug_dir           = "",
                          double      max_session_seconds = 67.0);
    ~DrumDetector();

    std::optional<Detection>  detect_drum();
    std::optional<DrumColor>  wait_for_drum(std::chrono::seconds timeout = std::chrono::seconds(10));
    void                      wait_until_clear();
    void mark_ready_for_next();   // call when previous drum is physically removed, otherwise we just detect air
    void start_inference();
    void stop_inference();

private:
    static constexpr int CONFIRM_FRAMES = 2;

    // ─── Config (set in ctor, read-only after) ────────────────────────────
    std::string model_path_;
    std::string debug_dir_;
    double      max_session_seconds_;
    // set once in the ctor (so a wait before start_inference doesn't insta-timeout)
    // and never written again — no sync needed, same monotonic match-clock idea
    std::chrono::steady_clock::time_point session_start_;

    // ── ONNX ──────────────────────────────────────────────────────────────
    Ort::Env        env_;
    Ort::MemoryInfo mem_info_;    // cached — was rebuilt on every infer() call
    Ort::Session    session_;
    std::string     input_name_;
    std::string     output_name_; // cached — was re-queried on every infer() call

    // ── Camera ────────────────────────────────────────────────────────────
    cv::VideoCapture cap_;

    // ── Pre-allocated inference buffers ───────────────────────────────────
    // Avoids a 1.2 MB heap alloc (307 200 floats) on every inference call
    std::vector<float>   blob_;
    cv::Mat              roi_rgb_;     // BGR→RGB scratch
    cv::Mat              resized_;     // resize scratch
    std::vector<cv::Mat> channels_{3}; // cv::split output

    // ── Inference thread ──────────────────────────────────────────────────
    std::thread       infer_thread_;
    std::atomic<bool> running_{false};
    void              inference_loop();
    std::optional<Detection> infer(const cv::Mat& frame);
    std::atomic<bool> inference_enabled_{false};

    // ── Result sharing ────────────────────────────────────────────────────
    // condition_variable lets wait_for_drum sleep between results instead of
    // busy-spinning and starving the inference thread
    std::mutex               result_mutex_;
    std::condition_variable  result_cv_;
    std::optional<Detection> latest_result_;
    bool                     waiting_for_new_drum_ = false;

    // ── Async debug writer ────────────────────────────────────────────────
    // cv::imwrite to SD card = 100–500 ms; running it on its own thread means
    // the inference loop never waits for disk I/O
    struct DebugFrame { cv::Mat img; int index; };
    std::thread             debug_thread_;
    std::mutex              debug_mutex_;
    std::condition_variable debug_cv_;
    std::queue<DebugFrame>  debug_queue_;
    std::atomic<int>        debug_index_{0};
    void                    debug_loop();

    std::thread             capture_thread_;
    std::mutex              frame_mutex_;
    std::condition_variable frame_cv_;
    cv::Mat                 latest_frame_;
    uint64_t                frame_seq_ = 0;
    void                    capture_loop();
};
