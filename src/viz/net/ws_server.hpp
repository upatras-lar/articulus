#pragma once

// A minimal RFC 6455 WebSocket server plus a tiny static-file HTTP server on
// the same listening socket. Hand-rolled rather than a vendored dependency:
// the protocol subset the viewer actually needs is small (server pushes
// JSON text frames and compact binary pose frames; the browser sends pings,
// close frames, and HTTP POST capture uploads for screenshots/videos), so a
// full WebSocket library would be a lot of surface area for very little use.
// POSIX sockets only (Linux and macOS); not intended to be portable to Windows.
//
// It listens on the loopback interface only, and answers only requests whose
// Host (and Origin, when sent) name that interface and port, so that a web
// page of another origin (DNS rebinding included) cannot read the scene or
// the served meshes.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace articulus::viz::net
{

    // Resolves an HTTP GET request path (percent-decoded, query kept) to a
    // response body and content type. Returns false to produce a 404. Called
    // from connection-handling threads; must be safe to call concurrently
    // from multiple threads.
    using StaticFileResolver = std::function<bool(
        const std::string& path, std::string& body, std::string& content_type)>;

    // Result of a browser-side capture upload (`POST /capture?token=...&id=...`).
    struct CaptureResult
    {
        bool ok { false };
        std::vector<std::uint8_t> data;
        std::string content_type;
        std::string error;
    };

    class HttpWsServer
    {
    public:
        // `scene_message`: static scene data sent once to every connection. The
        // latest frame (and optional binary batch frame), when set, follow it
        // so a tab connecting after updates starts from the current dynamic
        // state. `files` serves ordinary HTTP GET requests.
        HttpWsServer(int port, std::string scene_message, std::string frame_message,
            StaticFileResolver files, std::string batch_frame_message = { });
        ~HttpWsServer();

        HttpWsServer(const HttpWsServer&) = delete;
        HttpWsServer& operator=(const HttpWsServer&) = delete;

        // Sets the pending text frame for every currently open WebSocket
        // connection, overwriting whatever text frame that connection had not
        // yet sent. Never blocks on a slow client.
        void broadcast(const std::string& message);

        // Sets the pending binary frame for every currently open WebSocket
        // connection, overwriting whatever binary frame that connection had not
        // yet sent. Used for compact instanced batch pose updates.
        void broadcast_binary(const std::string& message);

        // Enqueues a reliable JSON text command for every currently connected
        // client. Queued commands are delivered in order and never overwritten
        // by pose frames.
        void broadcast_command(const std::string& message);

        // Enqueues a reliable JSON text command for one client. If
        // `target_token` is non-empty, targets that exact client; otherwise
        // selects a connected client (preferring/requiring `loaded` when
        // `require_loaded` is true). Returns the chosen client's token, or an
        // empty string if no matching client exists.
        std::string send_command(const std::string& message, const std::string& target_token = { },
            bool require_loaded = true);

        // Replaces the scene sent to tabs that connect after this call.
        void set_scene_message(std::string message);

        // Replaces the latest dynamic JSON frame sent to tabs that connect after this call.
        void set_frame_message(std::string message);

        // Replaces the latest dynamic binary batch frame sent to tabs that connect after this call.
        void set_batch_frame_message(std::string message);

        // Replaces the camera configuration message sent to tabs that connect after this call.
        void set_camera_message(std::string message);

        // Generates a fresh 16-character random lowercase hex token.
        std::string generate_token() const;

        // Registers an expected capture upload for `request_id` from client `token`.
        void register_capture(const std::string& request_id, const std::string& token);

        // Atomically selects a client, registers `request_id` for that client's
        // token, and enqueues `message` so the capture entry is guaranteed to
        // exist before the client can upload to `/capture`. Returns the chosen
        // client's token, or empty string if no suitable client exists.
        std::string dispatch_capture_command(const std::string& request_id,
            const std::string& message, const std::string& target_token = { },
            bool require_loaded = true);

        // Waits up to `timeout_seconds` for a registered capture upload to arrive
        // (or fail on client disconnect / server shutdown). Always unregisters `request_id`.
        CaptureResult wait_capture(const std::string& request_id, double timeout_seconds);

        // Cancels and unregisters a pending capture.
        void cancel_capture(const std::string& request_id);

        // Returns true if a WebSocket client with `token` is currently connected.
        bool has_client(const std::string& token) const;

        int port() const { return port_; }
        int connected_clients() const;
        int loaded_clients() const;

    private:
        struct Connection
        {
            int socket { -1 };
            std::string token;
            std::mutex mutex;
            std::condition_variable cv;
            std::string pending_text;
            bool has_pending_text { false };
            std::string pending_binary;
            bool has_pending_binary { false };
            std::deque<std::string> pending_commands;
            bool stop { false };
            bool loaded { false };
        };

        struct PendingCapture
        {
            std::string token;
            std::mutex mutex;
            std::condition_variable cv;
            bool done { false };
            CaptureResult result;
        };

        // A connection's thread; `done` is set when it has finished, so the accept loop can
        // join it.
        struct Worker
        {
            std::thread thread;
            std::shared_ptr<std::atomic<bool>> done;
        };

        void accept_loop();
        void reap_workers();
        void handle_connection(int client_socket);
        void serve_connection(int client_socket);
        void run_websocket_connection(
            int client_socket, const std::string& accept_key, std::string& leftover);
        void serve_static(int client_socket, const std::string& path);
        void serve_capture_upload(int client_socket, const std::string& path,
            const std::unordered_map<std::string, std::string>& headers, std::string& leftover);
        void fail_captures_for_token(const std::string& token, const std::string& reason);
        bool mark_loaded(const std::string& token);
        bool valid_host(const std::string& host) const;
        bool valid_origin(const std::string& origin) const;
        void release_socket(int client_socket);

        int port_;
        int listen_socket_ { -1 };
        int wake_pipe_[2] { -1, -1 };
        mutable std::mutex scene_mutex_;
        std::string scene_message_;
        mutable std::mutex frame_mutex_;
        std::string frame_message_;
        std::string batch_frame_message_;
        std::string camera_message_;
        StaticFileResolver files_;

        std::thread accept_thread_;
        // Only the accept loop touches the workers until it has been joined.
        std::list<Worker> workers_;
        std::atomic<bool> stopping_ { false };

        mutable std::mutex connections_mutex_;
        std::vector<std::shared_ptr<Connection>> connections_;
        // Every open client socket (HTTP and WebSocket), under connections_mutex_: the
        // destructor shuts them down; a socket leaves the set before it is closed.
        std::unordered_set<int> client_sockets_;

        mutable std::mutex captures_mutex_;
        std::unordered_map<std::string, std::shared_ptr<PendingCapture>> pending_captures_;
    };

} // namespace articulus::viz::net
