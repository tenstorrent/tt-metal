// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "rpc_server_controller.hpp"
#include <kj/async-io.h>
#include <capnp/rpc-twoparty.h>
#include <tt-logger/tt-logger.hpp>
#include <chrono>
#include <thread>

namespace tt::tt_metal::inspector {

namespace {

// Like capnp::TwoPartyServer, but without a limit for the size of messages. Cap'n Proto doesn't send messages over the
// limit for received ones, which is 64 MiB in a TwoPartyServer, but the list of programs can be larger. The client has
// a limit of its own; tt-triage raises it until the reply fits.
class UnlimitedTwoPartyServer final : private kj::TaskSet::ErrorHandler {
public:
    explicit UnlimitedTwoPartyServer(capnp::Capability::Client inspector) :
        inspector(kj::mv(inspector)), connections(*this) {}

    kj::Promise<void> listen(kj::ConnectionReceiver& listener) {
        return listener.accept().then([this, &listener](kj::Own<kj::AsyncIoStream>&& stream) {
            auto connection = kj::heap<Connection>(kj::mv(stream), inspector);
            auto disconnected = connection->network.onDisconnect();
            connections.add(disconnected.attach(kj::mv(connection)));
            return listen(listener);
        });
    }

private:
    struct Connection {
        kj::Own<kj::AsyncIoStream> stream;
        capnp::TwoPartyVatNetwork network;
        capnp::RpcSystem<capnp::rpc::twoparty::VatId> rpc_system;

        Connection(kj::Own<kj::AsyncIoStream>&& client_stream, capnp::Capability::Client inspector) :
            stream(kj::mv(client_stream)),
            network(
                *stream,
                capnp::rpc::twoparty::Side::SERVER,
                capnp::ReaderOptions{.traversalLimitInWords = kj::maxValue}),
            rpc_system(capnp::makeRpcServer(network, kj::mv(inspector))) {}
    };

    void taskFailed(kj::Exception&& exception) override {
        log_warning(tt::LogInspector, "Inspector RPC connection failed: {}", exception.getDescription().cStr());
    }

    capnp::Capability::Client inspector;
    kj::TaskSet connections;
};

}  // namespace

RpcServerController::~RpcServerController() {
    stop();
}

void RpcServerController::start(std::string address) {
    if (is_running) {
        log_warning(tt::LogInspector, "Inspector RPC server already running");
        return;
    }

    std::lock_guard<std::mutex> lock(start_stop_mutex);

    if (is_running) {
        log_warning(tt::LogInspector, "Inspector RPC server already running");
        return;
    }

    // Create the RPC implementation and set up callbacks
    this->address = std::move(address);

    should_stop = false;
    is_running = true;
    server_start_finished = false;
    server_thread = std::thread(&RpcServerController::run_server, this);

    // Wait for server to start or fail
    std::unique_lock start_lock(server_start_mutex);
    server_start_cv.wait(start_lock, [this] { return this->server_start_finished.load(); });
    if (!is_running) {
        if (server_thread.joinable()) {
            server_thread.join();
        }
        throw std::runtime_error(server_start_error_message);
    }
}

void RpcServerController::stop() {
    if (!is_running) {
        return;
    }

    std::lock_guard<std::mutex> lock(start_stop_mutex);

    if (!is_running) {
        return;
    }

    should_stop = true;

    if (server_thread.joinable()) {
        server_thread.join();
    }

    log_trace(tt::LogInspector, "Inspector RPC server stopped");
    is_running = false;
}

void RpcServerController::run_server() {
    try {
        // First we need to set up the KJ async event loop. This should happen one
        // per thread that needs to perform RPC.
        auto io = ::kj::setupAsyncIo();

        // Keep an eye on `waitScope`.  Whenever you see it used is a place where we
        // stop and wait for the server to respond.  If a line of code does not use
        // `waitScope`, then it does not block!
        auto& waitScope = io.waitScope;

        // Using KJ APIs, let's parse our network address and connect to it.
        kj::Network& network = io.provider->getNetwork();
        kj::Own<kj::NetworkAddress> address = network.parseAddress(this->address).wait(waitScope);
        kj::Own<kj::ConnectionReceiver> listener = address->listen();

        // Start the RPC server.
        UnlimitedTwoPartyServer server(::kj::Own<RpcServer>(&rpc_server_implementation, ::kj::NullDisposer::instance));
        uint port = listener->getPort();

        // Signal back to RpcServerController::start that the server is ready to accept connections
        {
            std::lock_guard lock(server_start_mutex);
            server_start_finished = true;
        }
        server_start_cv.notify_one();
        if (port == 0) {
            // The address format "unix:/path/to/socket" opens a unix domain socket,
            // in which case the port will be zero.
            log_info(tt::LogInspector, "Inspector RPC server listening on Unix socket: {}", this->address);
        } else {
            log_debug(tt::LogInspector, "Inspector RPC server listening on {}", port);
        }

        auto listenPromise = server.listen(*listener);

        // Keep server running until stopped
        auto last_events = std::chrono::high_resolution_clock::now();

        while (!should_stop) {
            auto count = waitScope.poll();
            listenPromise.poll(waitScope);

            // If external client is querying, avoid sleeping too much
            if (count > 0) {
                last_events = std::chrono::high_resolution_clock::now();
            }
            // If no events for a while, sleep a bit to reduce CPU usage
            else if (std::chrono::high_resolution_clock::now() - last_events > std::chrono::milliseconds(10)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    } catch (const kj::Exception& e) {
        server_start_error_message = e.getDescription().cStr();
    } catch (const std::exception& e) {
        server_start_error_message = e.what();
    }
    is_running = false;

    // In case of failure, signal back to RpcServerController::start that the server start failed
    {
        std::lock_guard lock(server_start_mutex);
        server_start_finished = true;
    }
    server_start_cv.notify_one();
}

RpcServer& RpcServerController::get_rpc_server() {
    return rpc_server_implementation;
}

} // namespace tt::tt_metal::inspector
